"""Hypothesis-guided evolution with explicitly updated, empirical memory.

This is a new method, not an in-place change to published PartEvo or EoH.
The supplied evaluator must return per-instance scores and a protocol ID to
support paired evidence. Scalar-only evaluators still work without that claim.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import random
import re
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from ...base import SecureEvaluator
from .constraints import BestKnown, failure_report, failures, mark_stuck, merge, profile, verdict
from .memory import ExperimentMemory, Hypothesis
from .explore import FORMS, ExploreTrigger, explore_parents
from .population import Candidate, NichePopulation
from .prompt import (context, counterexample_text, diagnosis_prompt, generation_prompt, reflection_prompt,
                     repair_prompt, summary_prompt)
from .runtime import BudgetedLLM, BudgetExhausted


def extract_tag(text, tag):
    m = re.search(rf'<{tag}>(.*?)</{tag}>', text, flags=re.S)
    if m is None or not m.group(1).strip():
        raise ValueError(f'missing {tag}')
    return m.group(1).strip()


def parse_hypothesis(text):
    """Accept tagged, JSON-fenced or bare JSON without changing its contents.

Providers often omit XML wrappers around an otherwise valid JSON response.
Schema and prediction checks remain identical for all transport formats.
"""
    tagged = re.search(r'<hypothesis>(.*?)</hypothesis>', text, flags=re.S)
    fenced = re.search(r'```json\s*\n(.*?)```', text, flags=re.S)
    raw = tagged.group(1) if tagged else fenced.group(1) if fenced else text
    start = raw.find('{')
    if start < 0:
        raise ValueError('missing hypothesis JSON object')
    value, _ = json.JSONDecoder().raw_decode(raw[start:])
    return Hypothesis.from_dict(value)


NO_CONCEPT = 'Generated candidate (description omitted)'


def single_code_block(response):
    blocks = re.findall(r'```(?:python)?\s*\n(.*?)```', response, flags=re.S)
    if len(blocks) != 1:
        raise ValueError('expected one Python code block')
    return blocks[0]


# Importable modules for candidates; the routing harness also states them in the task description.
ALLOWED_MODULES = ('numpy', 'math', 'random', 'statistics', 'collections', 'itertools', 'functools')
# Modules for annotations only, always accepted and not advertised: models add `from typing import List` when a
# template's signature uses List (knapsack's does without importing it); EoH's trimmer drops that line silently.
ANNOTATION_MODULES = ('typing', '__future__')


def template_modules(template):
    """Top-level modules the template imports: a task may need more than ALLOWED_MODULES (e.g. typing)."""
    names = set()
    for n in ast.parse(template).body:
        if isinstance(n, ast.Import):
            names |= {a.name.split('.')[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
            names.add(n.module.split('.')[0])
    return names


def allowed_modules(template):
    return tuple(ALLOWED_MODULES) + tuple(sorted(template_modules(template) - set(ALLOWED_MODULES)))


def bare_args(args):
    """Arguments without annotations: names, kinds and defaults."""
    args = copy.deepcopy(args)
    for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if a is not None:
            a.annotation = None
    return ast.dump(args, include_attributes=False)


def complete_preface(tree, reference):
    """Put back the template's top-level statements (type aliases, constants) a candidate left out, with the
    template's imports they may need, before the entry function: EoH and PartEvo rebuild every program on the
    template's preface (SampleTrimmer), HypoEvo takes the model's whole code block. A template without such
    statements (routing, MEC) leaves the candidate unchanged."""
    preface = [n for n in reference.body if not isinstance(n, (ast.FunctionDef, ast.Expr))]
    have = {ast.dump(n) for n in tree.body}
    if all(isinstance(n, (ast.Import, ast.ImportFrom)) or ast.dump(n) in have for n in preface):
        return tree
    at = next((i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)), len(tree.body))
    tree.body[at:at] = [copy.deepcopy(n) for n in preface if ast.dump(n) not in have]
    return tree


def validate_program(code, template, modules=None):
    """Strict interface/AST gate; deliberately not advertised as a security sandbox.
    Besides imports and the entry function, a top-level statement is allowed only if the template has it verbatim
    (type aliases and constants a task's template defines), and the template's own imports extend the allowlist.
    modules: the task's own importable modules, in place of ALLOWED_MODULES and the template's (FrontierOR tasks
    allow the challenge image's packages)."""
    reference = ast.parse(template)
    tree = complete_preface(ast.parse(code), reference)
    expected = next(n for n in reference.body if isinstance(n, ast.FunctionDef))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != expected.name:
        raise ValueError('expected exactly the template entry function')
    entry = functions[0]
    if bare_args(entry.args) != bare_args(expected.args):
        raise ValueError('function signature changed')
    # Annotations are the template's, as EoH and PartEvo splice every body into the template's signature.
    entry.args, entry.returns = copy.deepcopy(expected.args), copy.deepcopy(expected.returns)
    if entry.decorator_list:
        raise ValueError('entry decorators not allowed')
    allowed = set(allowed_modules(template) if modules is None else modules) | set(ANNOTATION_MODULES)
    blocked_calls = {'open', 'exec', 'eval', 'compile', '__import__', 'getattr', 'setattr',
                     'globals', 'locals', 'vars', 'input', 'breakpoint'}
    preface = {ast.dump(n) for n in reference.body
               if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Expr))}
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) and ast.dump(n) not in preface:
            raise ValueError('only imports, the entry function and the template\'s own top-level statements '
                             'may appear at top level')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split('.')[0] not in allowed for a in n.names):
            raise ValueError('unsupported import')
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or '').split('.')[0] not in allowed):
            raise ValueError('unsupported import')
        if isinstance(n, ast.Attribute) and n.attr.startswith('__'):
            raise ValueError('dunder access not allowed')
        if isinstance(n, ast.Name) and n.id in blocked_calls:
            raise ValueError('unsupported builtin')
    compile(tree, '<candidate>', 'exec')
    return ast.unparse(tree) + '\n'


def gate(evaluation, code):
    """validate_program with the evaluation's own module list when it has one (allowed_modules)."""
    return validate_program(code, evaluation.template_program, getattr(evaluation, 'allowed_modules', None))


def confirm_failure_count(result, names):
    """Failures of one confirmation measurement; an evaluation that did not finish counts every instance."""
    return len(names) if result.get('score') is None else len(failures(result))


def normalized_result(value):
    if isinstance(value, (int, float)):
        value = {'score': float(value)}
    if not isinstance(value, dict):
        return {'score': None, 'error': 'evaluation_failed_or_timed_out'}
    result = dict(value)
    score = result.get('score')
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        return {'score': None, 'error': result.get('error', 'nonfinite_or_missing_score')}
    result['score'] = float(score)
    return result


class HypoEvo:
    def __init__(self, llm, evaluation, log_dir, *, max_calls=30, pop_size=16,
                 partitions=4, seed=2024, operators=('reflection', 'summary', 'cross'),
                 hypothesis_enabled=True, memory_enabled=True, include_failures=True,
                 summary_interval=6, memory_capacity=128, experience_alpha=0.05,
                 min_rel_improvement=0.005, initial_candidate=None, initial_programs=(),
                 summary_trigger='interval', dedup='code', explore=None, constraints=None):
        if not operators or set(operators) - {'reflection', 'summary', 'cross'}:
            raise ValueError('unknown or empty operator set')
        # dedup='behaviour': a child with a member's per-instance search scores does not enter the population
        # (docs/hypoevo-exploration/README.md §1.4 step 2). explore: None, or 'diverse' / 'single' explore forms
        # chosen by the T2 trigger in place of the scheduled operator (explore.py).
        if explore is not None and explore not in FORMS:
            raise ValueError(f'explore must be None or one of {sorted(FORMS)}')
        # 'interval': rewrite the summary every summary_interval new records (the original rule).
        # 'validated': only when a record that passed the experience gate arrived since the last summary;
        # on a plateau (bin packing pilot) interval summaries spent 14-16 of 100 calls restating no news.
        if summary_trigger not in ('interval', 'validated'):
            raise ValueError("summary_trigger must be 'interval' or 'validated'")
        self.summary_trigger = summary_trigger
        if summary_interval < 1:
            raise ValueError('summary_interval must be positive')
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if any((self.log_dir / f).exists() for f in ('trials.jsonl', 'candidates.jsonl', 'gates.jsonl')):
            raise ValueError('use a fresh run directory; in-run resume is not supported')
        self.llm = llm if isinstance(llm, BudgetedLLM) else BudgetedLLM(llm, max_calls, self.log_dir / 'llm_trace.jsonl')
        self.evaluation = evaluation
        self.evaluator = SecureEvaluator(evaluation)
        self.population = NichePopulation(pop_size, partitions, seed, dedup)
        # A task may define the unit of the experience margin; otherwise it is relative to the parent's score.
        self.memory = ExperimentMemory(self.log_dir / 'trials.jsonl', memory_capacity, experience_alpha,
                                       min_rel_improvement, getattr(evaluation, 'relative_gain', None),
                                       recall_unvalidated=constraints is not None)
        self.rng = random.Random(seed)
        self.operators = operators
        self.hypothesis_enabled = hypothesis_enabled
        self.memory_enabled = memory_enabled
        self.include_failures = include_failures
        self.summary_interval = summary_interval
        self.initial_candidate = initial_candidate
        # (concept, code) seeds evaluated and logged before search, without LLM calls; they take ids 1..n
        # and count as attempts, like EoH's and PartEvo's seed programs.
        self.initial_programs = list(initial_programs)
        self.attempts = self.valid = 0
        self.explore = explore
        self.trigger = ExploreTrigger() if explore else None
        self.explore_rng = random.Random(seed + 1)  # separate stream: form draws do not shift parent selection
        self.neutral_edits = deque(maxlen=5)  # concepts of recent children that behaved exactly like their parent
        self.improved_at_call = 0  # LLM calls when the best last improved; seeds count as call 0
        # Hard constraints (constraints.py; a Constraints object, None = off): the champion replaces population.best as
        # the run's result, and gates.jsonl records every decision.
        self.constraints = constraints
        self.known = BestKnown(constraints.known if constraints else None)
        self.champion = None
        self.champion_evaluations = {}  # confirmation results of the champion, by block
        self.failed_seeds = []
        # G2 counts only blocking failures: those on instances some program of the run solved, or that fewer than
        # constraints.unsolved_after programs have failed. solved: instances with an accepted run; failed_by: {instance:
        # ids of programs that failed it}; repeat_failures: {id: failures a repeat showed beyond the member's result}.
        self.solved, self.failed_by, self.repeat_failures = set(), {}, {}
        # While no champion exists, failures seen outside a member's own result (a repeat, the confirmation set), by
        # id, and the ids measured on the whole confirmation set: what the run returns then is the member with the
        # fewest failures over the same instances (_fallback), not the last stand-in (README §19.3).
        self.extra_failures, self.confirm_measured = {}, set()
        self.challenges = 0
        self.gaps, self.gap_cache, self.last_was_counterexample = [], {}, False
        if constraints:
            evaluation.keep_solutions = True
            self.confirm_names = list(constraints.confirm.instance_names) if constraints.confirm else []
            self.confirm_evaluator = SecureEvaluator(constraints.confirm) if constraints.confirm else None

    def _summary(self, parents):
        if not self.memory_enabled:
            return ''
        mem = self.memory
        if self.summary_trigger == 'validated':
            due = mem.has_new_validated()
        else:
            due = not mem.summary or mem.version - mem.summary_version >= self.summary_interval
        if mem.records and self.llm.remaining >= 2 and due:
            records = mem.retrieve([p.id for p in parents], 'summary', 8, self.include_failures)
            if records:
                source_version = mem.version
                reply = self.llm.draw_sample(messages=summary_prompt(
                    self.evaluation.task_description, mem.summary, records))
                try:
                    mem.update_summary(extract_tag(reply, 'summary'), source_version)
                except ValueError:
                    pass  # Keep previous summary; malformed output still consumes a call.
        return mem.summary

    def _next_operator(self):
        """The scheduled operator, or 'explore' with the trigger's reason (which then replaces it)."""
        scheduled = self.operators[self.attempts % len(self.operators)]
        if self.constraints and not self.last_was_counterexample and self._next_gap():
            return 'counterexample', None
        if self.trigger is None or not self.population.members:
            return scheduled, None
        reason = self.trigger.decide(self.llm.calls - self.improved_at_call)
        return ('explore', reason) if reason else (scheduled, None)

    def _step(self, operator, explore_reason=None):
        calls_before, tokens_before = self.llm.calls, self.llm.usage.get('total_tokens', 0)
        form, extra, gap = None, [], None
        self.last_was_counterexample = operator == 'counterexample'
        if operator == 'counterexample':
            gap = self._next_gap()
            gap['attempts'] += 1
            parents, extra = [self.champion], [('COUNTEREXAMPLE', self._counterexample(gap))]
        elif operator == 'explore':
            members = self.population.members
            best = max(members, key=lambda x: x.score)
            form, parents, extra = explore_parents(self.explore_rng.choice(FORMS[self.explore]), members, best,
                                                   list(self.neutral_edits))
        else:
            parents = self.population.select(self.rng, cross=operator == 'cross')
        if not parents:
            operator = 'initialization'
        # Before feature niches exist, expand via random-parent reflection.
        elif (operator not in ('explore', 'counterexample') and self.population.partitions > 1 and not self.population.anchors
              and 'reflection' in self.operators):
            operator = 'reflection'
        summary = self._summary(parents) if operator == 'summary' else ''
        evidence = self.memory.retrieve([p.id for p in parents], operator, 6, self.include_failures) if self.memory_enabled else []
        if self.constraints and parents:
            extra = [('PARENT 0, RESULT PER INSTANCE', profile(parents[0].result, self.known)), *extra]
        ctx = context(self.evaluation.task_description, self.evaluation.template_program,
                      parents, evidence, summary, extra)
        self.attempts += 1
        child_id = self.attempts
        hypothesis, proposal, code, raw = None, '', '', ''
        use_hypothesis = self.hypothesis_enabled and operator != 'counterexample'
        concept, eval_seconds = '', None
        metadata_errors = []
        result = {'score': None}
        try:
            if operator == 'counterexample' and self.llm.remaining >= 2:
                reply = self.llm.draw_sample(messages=diagnosis_prompt(ctx))
                found = re.search(r'<diagnosis>(.*?)(?:</diagnosis>|$)', reply, flags=re.S)
                proposal = 'DIAGNOSIS\n' + (found.group(1) if found else reply).strip()[:6000]
            if operator == 'reflection' and self.llm.remaining >= 2:
                proposal = self.llm.draw_sample(messages=reflection_prompt(ctx, self.hypothesis_enabled))
                if self.hypothesis_enabled:
                    try:
                        hypothesis = parse_hypothesis(proposal)
                    except (ValueError, TypeError) as exc:
                        metadata_errors.append('reflection_hypothesis: ' + str(exc))
                        proposal = 'No valid hypothesis was registered. Propose one before implementation.'
                    else:
                        proposal = '<hypothesis>' + json.dumps(asdict(hypothesis), ensure_ascii=False) + '</hypothesis>'
            response = self.llm.draw_sample(messages=generation_prompt(
                ctx, form or operator, proposal, use_hypothesis, getattr(self.evaluation, 'allowed_modules', None)))
            if use_hypothesis and hypothesis is None:
                try:
                    hypothesis = parse_hypothesis(response)
                except (ValueError, TypeError) as exc:
                    metadata_errors.append('generation_hypothesis: ' + str(exc))
            # In a two-call reflection, the first call's stored hypothesis is
            # authoritative. Implementation replies need only concept + code;
            # any repeated/paraphrased hypothesis cannot overwrite registration.
            try:
                concept = extract_tag(response, 'concept')
            except ValueError as exc:
                metadata_errors.append('concept: ' + str(exc))
                concept = NO_CONCEPT
            raw = single_code_block(response)
            code = gate(self.evaluation, raw)
            started = time.monotonic()
            result = self._evaluate(code, child_id)
            eval_seconds = time.monotonic() - started
            if result['score'] is not None:
                self.valid += 1
        except BudgetExhausted:
            self.memory.add(child_id=child_id, parents=parents, operator=operator,
                            hypothesis=hypothesis, child_code=code,
                            result={'score': None}, error='generation_interrupted')
            raise
        except (ValueError, SyntaxError, TypeError) as exc:
            result = {'score': None, 'error': f'{type(exc).__name__}: {exc}'}
        result['metadata'] = {
            'hypothesis_status': ('registered' if hypothesis else 'missing_or_invalid')
                                  if use_hypothesis else 'disabled',
            'errors': metadata_errors,
        }
        self.memory.add(child_id=child_id, parents=parents, operator=operator,
                        hypothesis=hypothesis, child_code=code, result=result)
        retained, niche, neutral, duplicate, child, closed = False, None, None, None, None, None
        if result['score'] is not None:
            child = Candidate(child_id, code, concept, result)
            neutral = bool(parents) and child.behaviour == parents[0].behaviour
            if neutral and concept != NO_CONCEPT:
                self.neutral_edits.append(f'child {child_id} of parent {parents[0].id}: {concept[:300]}')
            existing = self.population.find_duplicate(child)
            duplicate = existing.id if existing else None
            before = self.population.best.score if self.population.best else None
            if gap is not None:
                closed = self._closes(gap, result)
            retained = self._admit(child, protect=bool(closed)) if self.constraints else self.population.register(child)
            niche = child.niche
            if before is None or (self.population.best and self.population.best.score > before):
                self.improved_at_call = self.llm.calls
        if self.trigger is not None:
            self.trigger.record(operator == 'explore', neutral)
        self._log(child_id, operator, parents, code, concept, result, retained, niche, evidence,
                  self.memory.summary_version if summary else None, calls_before, tokens_before, eval_seconds,
                  explore_form=form, explore_reason=explore_reason, neutral=neutral, duplicate_of=duplicate,
                  **({'gap': gap['instance'] if gap else None, 'gap_closed': closed} if self.constraints else {}))
        if self.constraints:
            self._enforce(child_id, code or raw, result, parents, child)

    # --- Hard constraints (constraints.py) ---

    def _evaluate(self, code, source, **kwargs):
        result = normalized_result(self.evaluator.evaluate_program(code, **kwargs))
        if self.constraints:
            for name, run in (result.get('instances') or {}).items():
                if run['status'] == 'ok':
                    self.solved.add(name)
                else:
                    self.failed_by.setdefault(name, set()).add(source)
            self.known.update(source, result)
        return result

    def _unsolved(self):
        """Instances no program of the run has solved, though at least unsolved_after distinct programs tried."""
        after = self.constraints.unsolved_after
        return {n for n, ids in self.failed_by.items() if after and n not in self.solved and len(ids) >= after}

    def _blocking(self, result):
        """G2's failures: all of them but those on unsolved instances."""
        unsolved = self._unsolved()
        return {n for n in failures(result) if n not in unsolved}

    def _rejects(self, result):
        return result['score'] is None or bool(self._blocking(result))

    def _report(self, result):
        return failure_report(result, unsolved=self._unsolved())

    def _level(self, x):
        """How far a member is from failure-free: blocking failures in its result plus those its repeat showed."""
        return len(self._blocking(x.result)) + self.repeat_failures.get(x.id, 0)

    def _gate_log(self, gate_name, candidate_id, decision, **details):
        with (self.log_dir / 'gates.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'gate': gate_name, 'id': candidate_id, 'decision': decision, 'calls': self.llm.calls,
                                **details}, ensure_ascii=False, allow_nan=False) + '\n')

    def _admit(self, child, protect=False):
        """G2: only a program without blocking failures enters. While none exists, the programs with the fewest stand
        in as parents: one, or several that fail exactly the same instances. They leave when a program with fewer
        arrives. Members whose failures became blocking (another program solved the instance) leave the same way."""
        blocked, failed = self._blocking(child.result), failures(child.result)
        levels = {x.id: self._level(x) for x in self.population.members}
        level = min(levels.values(), default=None)
        same = level is not None and len(blocked) == level and any(
            self._blocking(x.result) == blocked for x in self.population.members if levels[x.id] == level)
        if blocked and not (level is None or len(blocked) < level or same):
            self._gate_log('G2', child.id, 'rejected', failed=sorted(blocked))
            return False
        decision = 'stand_in' if blocked else 'passed_unsolved' if failed else 'passed'
        self._gate_log('G2', child.id, decision, instances=len(child.result.get('instances') or {}),
                       **({'failed': sorted(failed)} if failed else {}))
        stale = [x for x in self.population.members if levels[x.id] > len(blocked) or
                 (blocked and self._blocking(x.result) != blocked)]
        for x in stale:
            self._gate_log('G2', x.id, 'left', failed=sorted(self._blocking(x.result)), replaced_by=child.id)
            self._evict(x)
        return self.population.register(child, protect=protect)

    def _evict(self, child):
        self.population.members = [x for x in self.population.members if x is not child]
        if self.population.best is child:
            self.population.best = max(self.population.members, key=lambda x: x.score, default=None)

    def _enforce(self, child_id, code, result, parents, child):
        """After a child: send it back while it fails (G2, or a failure G4 finds), then let it challenge (G4)."""
        for repair in range(self.constraints.repairs + 1):
            problem = ''
            if self._rejects(result):
                problem = self._report(result)
            elif child is not None:
                problem = self._challenge(child)
            if not problem or not code or repair == self.constraints.repairs or self.llm.remaining <= 0:
                return
            child_id, code, result, child = self._repair(child_id, code, problem, parents)

    def _repair(self, failed_id, code, problem, parents):
        calls_before, tokens_before = self.llm.calls, self.llm.usage.get('total_tokens', 0)
        response = self.llm.draw_sample(messages=repair_prompt(
            self.evaluation.task_description, self.evaluation.template_program, code, problem,
            getattr(self.evaluation, 'allowed_modules', None)))
        self.attempts += 1
        child_id, fixed, raw, eval_seconds, child = self.attempts, '', '', None, None
        try:
            concept = extract_tag(response, 'concept')
        except ValueError:
            concept = NO_CONCEPT
        try:
            raw = single_code_block(response)
            fixed = gate(self.evaluation, raw)
            started = time.monotonic()
            result = self._evaluate(fixed, child_id)
            eval_seconds = time.monotonic() - started
        except (ValueError, SyntaxError, TypeError) as exc:
            result = {'score': None, 'error': f'{type(exc).__name__}: {exc}'}
        result['metadata'] = {'hypothesis_status': 'disabled', 'errors': []}
        self.memory.add(child_id=child_id, parents=parents, operator='repair', hypothesis=None, child_code=fixed,
                        result=result)
        retained, niche = False, None
        if result['score'] is not None:
            self.valid += 1
            child = Candidate(child_id, fixed, concept, result)
            retained, niche = self._admit(child), child.niche
        self._log(child_id, 'repair', parents, fixed, concept, result, retained, niche, [], None, calls_before,
                  tokens_before, eval_seconds, repair_of=failed_id)
        return child_id, fixed or raw or code, result, child

    def _challenge(self, child):
        """G4. Returns '' or, when a repeat or the confirmation instances make the child fail, the failure report."""
        champion = self.champion
        if not any(x is child for x in self.population.members):
            return ''
        # A champion admitted while an instance was unsolved may fail it after another program solved it: a challenger
        # without that failure challenges whatever its score, and replaces it if it passes the repeat and confirmation.
        outranks = champion is not None and self._level(champion) > self._level(child)
        if champion is not None and child.score <= champion.score and not outranks:
            return ''
        again = self._evaluate(child.code, child.id)
        if self._rejects(again):
            if champion is None and all(x is child for x in self.population.members):
                # The only member stays, as a stand-in with the failures the repeat showed: evicting it would let in
                # any program, however many instances it fails.
                count = len(self._blocking(again)) if again['score'] is not None else \
                    len(child.result.get('instances') or {})
                self.extra_failures[child.id] = self.extra_failures.get(child.id, 0) + count
                self.repeat_failures[child.id] = max(1, count)
                self._gate_log('G4', child.id, 'failed_on_repeat', failed=sorted(failures(again)), kept=True)
            else:
                self._gate_log('G4', child.id, 'failed_on_repeat', failed=sorted(failures(again)))
                self._evict(child)
            return self._report(again)
        first = child.score
        child.result = merge(child.result, again)
        if champion is not None and child.score <= champion.score and not outranks:
            self._gate_log('G4', child.id, 'not_better_on_average', first=first, mean=child.score, champion=champion.id,
                           champion_score=champion.score)
            return ''
        evaluations, decision = {}, {'replace': True, 'reason': 'first' if champion is None else
                                     'champion_fails_search' if outranks else 'mean_search_score'}
        if self.confirm_evaluator is not None:
            size = min(self.constraints.confirm_block, len(self.confirm_names))
            start = self.challenges * size % len(self.confirm_names)
            self.challenges += 1
            block = tuple((self.confirm_names * 2)[start:start + size])
            measure = lambda code, names: normalized_result(self.confirm_evaluator.evaluate_program(code, instances=list(names)))
            result = evaluations[block] = measure(child.code, block)
            if champion is None:
                clean = result['score'] is not None and not failures(result)
                decision = {'replace': clean, 'reason': 'first' if clean else 'challenger_failed'}
            else:
                if block not in self.champion_evaluations:
                    self.champion_evaluations[block] = measure(champion.code, block)
                decision = verdict(self.champion_evaluations[block], result, self.constraints.alpha)
                if outranks and decision['reason'] != 'challenger_failed':
                    decision = {**decision, 'replace': True, 'reason': 'champion_fails_search'}
            # A champion is failure-free on every confirmation instance, not only on the block it was compared on.
            # Without a champion the rest is measured after a failure too, so failing programs have comparable counts.
            rest = [n for n in self.confirm_names if n not in block]
            failed_count = confirm_failure_count(result, block)
            if rest and (decision['replace'] or champion is None):
                others = measure(child.code, rest)
                failed_count += confirm_failure_count(others, rest)
                if others['score'] is None or failures(others):
                    if decision['replace']:
                        result = others
                    decision = {'replace': False, 'reason': 'challenger_failed'}
            if decision['reason'] == 'challenger_failed':
                if champion is None:
                    # Kept: it fails no search instance, so it is a better parent than any stand-in, and it may be the
                    # run's result (_fallback). Evicting it once emptied the population for a worse program (§19.3).
                    self.extra_failures[child.id] = self.extra_failures.get(child.id, 0) + failed_count
                    self.confirm_measured.add(child.id)
                    self._gate_log('G4', child.id, 'failed_on_confirmation', failed=sorted(failures(result)),
                                   confirm_failures=failed_count, kept=True)
                else:
                    self._gate_log('G4', child.id, 'failed_on_confirmation', failed=sorted(failures(result)))
                    self._evict(child)
                return failure_report(result)
        self._gate_log('G4', child.id, 'new_champion' if decision['replace'] else 'kept_champion', first=first,
                       mean=child.score, champion=champion.id if champion else None, **decision)
        if decision['replace']:
            self.champion, self.champion_evaluations = child, evaluations
            self.improved_at_call = self.llm.calls
            # Members kept without a champion leave once one exists, as they would have when they failed.
            for x in [x for x in self.population.members if self.extra_failures.get(x.id)]:
                self._evict(x)
        return ''

    def _fallback(self):
        """The run's result when no champion exists: the member with the fewest failures over the search instances and
        the whole confirmation set, then the higher search score. Members not yet measured there are measured now, without
        LLM calls. A single member, or no confirmation set, leaves the population's best."""
        members = self.population.members
        if len(members) < 2 or self.confirm_evaluator is None:
            return self.population.best
        for x in members:
            if x.id not in self.confirm_measured:
                r = normalized_result(self.confirm_evaluator.evaluate_program(x.code, instances=list(self.confirm_names)))
                self.extra_failures[x.id] = self.extra_failures.get(x.id, 0) + \
                    confirm_failure_count(r, self.confirm_names)
                self.confirm_measured.add(x.id)
        total = {x.id: len(failures(x.result)) + self.extra_failures.get(x.id, 0) for x in members}
        pick = min(members, key=lambda x: (total[x.id], -x.score))
        self._gate_log('G4', pick.id, 'fallback', failures=total)
        return pick

    def _next_gap(self):
        """G3: the champion's next structural gap, looked for again when a better solution became known."""
        c = self.constraints
        if self.champion is None:
            return None
        found = self.known.gaps(self.champion.result, c.gap)
        key = lambda g: (self.champion.id, g['instance'], round(g['best_score'], 6))
        new = [g for g in found if key(g) not in self.gap_cache]
        if new:
            probe = normalized_result(self.evaluator.evaluate_program(
                self.champion.code, instances=[g['instance'] for g in new], limit_scale=c.probe_scale))
            for g in mark_stuck(new, probe):
                # A solution the program found itself, in another run, is not one its rules exclude.
                g['own'] = self._own(self.known.best[g['instance']])
                g['stuck'] = g['stuck'] and not g['own']
                self.gap_cache[key(g)] = {**g, 'attempts': 0}
                self._gate_log('G3', self.champion.id, 'structural_gap' if g['stuck'] else 'search_limited',
                               **{k: v for k, v in g.items() if k != 'own_solution'})
        self.gaps = [self.gap_cache[key(g)] for g in found]
        usable = [g for g in self.gaps if g['stuck'] and g['attempts'] < c.gap_attempts]
        # A gap with a better solution to show first, then the fewest attempts, then the largest gap.
        return min(usable, key=lambda g: (not self._shows_solution(g), g['attempts'], g['score'] - g['best_score']),
                   default=None)

    def _own(self, best):
        return best['source'] == self.champion.id or \
            best.get('program') == hashlib.sha256(self.champion.code.encode()).hexdigest()

    def _text(self, value):
        text = None if value is None else value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))
        return text if text and len(text) <= self.constraints.max_example_chars else None

    def _shows_solution(self, gap):
        return bool(self._text(self.known.best[gap['instance']].get('solution')) and
                    self._text(self.evaluation.instance_text(gap['instance'])))

    def _counterexample(self, gap):
        shown = self._shows_solution(gap)
        return counterexample_text(gap, self._text(self.evaluation.instance_text(gap['instance'])),
                                   self._text(self.known.best[gap['instance']].get('solution')) if shown else None,
                                   self._text(gap['own_solution']) if shown else None)

    def _closes(self, gap, result):
        """The counterexample's acceptance test: the instance now reaches the better solution's score."""
        run = (result.get('instances') or {}).get(gap['instance'])
        closed = bool(run and run['status'] == 'ok' and not self._blocking(result)
                      and run['score'] >= gap['best_score'] - self.constraints.gap)
        self._gate_log('G3', self.attempts, 'gap_closed' if closed else 'gap_open', instance=gap['instance'],
                       score=run['score'] if run else None, best_score=gap['best_score'], attempt=gap['attempts'])
        return closed

    def _first_champion(self):
        """The best seed that also passes G4's repeat and confirmation; one that fails there is sent back for repair."""
        for seed in sorted(self.population.members, key=lambda x: x.score, reverse=True):
            if self.champion is None and self.llm.remaining > 0:
                self._enforce(seed.id, seed.code, seed.result, [], seed)
        # Seeds that failed are worth a repair only while the population is too small to split into niches.
        for seed in self.failed_seeds:
            if len(self.population.members) < self.population.partitions and self.llm.remaining > 0:
                self._enforce(seed.id, seed.code, seed.result, [], seed)

    def _register_initial_programs(self):
        for concept, code in self.initial_programs:
            self.attempts += 1
            code = gate(self.evaluation, code)
            started = time.monotonic()
            result = self._evaluate(code, self.attempts)
            eval_seconds = time.monotonic() - started
            retained, niche = False, None
            if result['score'] is not None:
                self.valid += 1
                seed = Candidate(self.attempts, code, concept, result)
                retained = self._admit(seed) if self.constraints else self.population.register(seed)
                if self.constraints and self._rejects(result) and not any(x is seed for x in self.population.members):
                    self.failed_seeds.append(seed)
                niche = seed.niche
            self._log(self.attempts, 'seed', [], code, concept, result, retained, niche, [], None,
                      self.llm.calls, self.llm.usage.get('total_tokens', 0), eval_seconds)

    def _log(self, child_id, operator, parents, code, concept, result, retained, niche, evidence,
             summary_version_used, calls_before, tokens_before, eval_seconds, **diagnostics):
        # Diagnostic fields are observational only; they never feed back into search.
        with (self.log_dir / 'candidates.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'id': child_id, 'operator': operator, 'parent_ids': [p.id for p in parents],
                                'parent_scores': [p.score for p in parents],
                                'parent_niches': [p.niche for p in parents],
                                'code': code, 'concept': concept, 'result': result,
                                'retained': retained, 'niche': niche,
                                'evidence_ids': [r['id'] for r in evidence],
                                'summary_version_used': summary_version_used,
                                'calls_before': calls_before, 'calls': self.llm.calls,
                                'step_tokens': self.llm.usage.get('total_tokens', 0) - tokens_before,
                                'total_tokens': self.llm.usage.get('total_tokens', 0),
                                'eval_seconds': eval_seconds,
                                'best_score': self.population.best.score if self.population.best else None,
                                **diagnostics},
                               ensure_ascii=False, allow_nan=False) + '\n')
        with (self.log_dir / 'population.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'after_id': child_id, 'calls': self.llm.calls,
                                'active_partitions': self.population.active_partitions,
                                'best_id': self.population.best.id if self.population.best else None,
                                'members': [[x.id, x.niche, x.score] for x in self.population.members]},
                               allow_nan=False) + '\n')

    def run(self):
        register = self._admit if self.constraints else self.population.register
        if self.initial_candidate is not None:
            register(self.initial_candidate)
        self._register_initial_programs()
        if not self.population.members:
            code = gate(self.evaluation, self.evaluation.template_program)
            result = self._evaluate(code, 0)
            if result['score'] is not None:
                register(Candidate(0, code, 'Task template', result))
        try:
            if self.constraints:
                self._first_champion()
            while self.llm.remaining > 0:
                self._step(*self._next_operator())
        except BudgetExhausted:
            pass
        best = self.champion or (self._fallback() if self.constraints else self.population.best)
        state = {'attempts': self.attempts, 'valid': self.valid, 'llm_calls': self.llm.calls,
                 'stop_reason': self.llm.stop_reason or 'budget_exhausted',
                 'active_partitions': self.population.active_partitions,
                 'population': [asdict(x) for x in self.population.members],
                 'best': asdict(best) if best else None,
                 'summary': self.memory.summary, 'summary_version': self.memory.summary_version,
                 'dedup': self.population.dedup, 'explore': self.explore,
                 'explore_steps': self.trigger.explores if self.trigger else 0}
        if self.constraints:
            state.update(champion=self.champion.id if self.champion else None, challenges=self.challenges,
                         known={n: {k: v for k, v in b.items() if k != 'solution'} for n, b in self.known.best.items()})
        (self.log_dir / 'state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False))
        return best
