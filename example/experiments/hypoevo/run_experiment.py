"""Portable, serial, resumable-at-run-boundaries HypoEvo experiment matrix.

Default is a dry run. --smoke never reads credentials or invokes a remote LLM.
--run explicitly enables real calls using local environment configuration.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

import numpy as np
from llm4ad.base import LLM, SampleTrimmer, SecureEvaluator
from llm4ad.method.hypoevo import HypoEvo
from llm4ad.method.hypoevo.constraints import Constraints
from llm4ad.method.hypoevo.hypoevo import normalized_result
from llm4ad.method.hypoevo.population import Candidate
from llm4ad.method.hypoevo.runtime import BudgetedLLM
from evaluation import RoutingEvaluation, TSPSetEvaluation
from mec import REFERENCE_FILE, MECEvaluation
from tasks import TaskAdapter, module_files
from frontieror_task import FrontierORTask

VARIANTS = {
    'hypoevo': {},
    'no_memory': {'memory_enabled': False},
    'no_hypothesis': {'hypothesis_enabled': False},
    'no_failures': {'include_failures': False},
    'no_partition': {'partitions': 1},
    'no_reflection': {'operators': ('summary', 'cross')},
    'no_summary': {'operators': ('reflection', 'cross')},
    'no_cross': {'operators': ('reflection', 'summary')},
    # Summary rewritten only after a newly validated record (docs/hypoevo-exploration/CHANGES.md, C1).
    'hypoevo_vsum': {'summary_trigger': 'validated'},
    # Behaviour dedup and explore steps (docs/hypoevo-exploration/CHANGES.md, C6-C7; README §8, E2).
    'hypoevo_dedup': {'dedup': 'behaviour'},
    'hypoevo_x': {'explore': 'diverse'},
    'hypoevo_dedup_x': {'dedup': 'behaviour', 'explore': 'diverse'},
    'hypoevo_dedup_x0': {'dedup': 'behaviour', 'explore': 'single'},
    # Hard constraints: gates, repair and counterexample steps (constraints.py; docs/frontieror/README.md §15-16).
    # FrontierOR tasks only; the spec's "generated" instances are what makes them bite.
    'hypoevo_hard': {'constraints': True},
}
# Tasks with their own evaluator in this directory; any other task is a config['task_specs'] entry (tasks.py).
BUILTIN_TASKS = ('tsp', 'cvrp', 'mec', 'tsp_eohs')
# Upstream LLM4AD methods, run with their own defaults under the same call budget.
BASELINES = ('eoh', 'partevo')


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def load_env(path, provider=None):
    """Read only LLM configuration assignments; never execute shell content.

    .env may hold several groups of LLM_MODEL, LLM_API_KEY and LLM_BASE_URL; a blank line or a repeated name starts the
    next group. The first one is the default. A provider (config["provider"], e.g. "deepseek") uses the group whose
    LLM_MODEL starts with it, whatever the environment already holds."""
    path = Path(path)
    groups = [{}]
    for line in path.read_text().splitlines() if path.exists() else ():
        line = line.strip().removeprefix('export ')
        key, sep, raw = line.partition('=')
        key = key.strip()
        if not line or key in groups[-1]:
            groups.append({})
        if sep and key.startswith(('LLM_', 'LLM4AD_')):
            values = shlex.split(raw, comments=True)
            if len(values) == 1:
                groups[-1][key] = values[0]
    names = {'LLM_API_KEY': 'LLM4AD_API_KEY', 'LLM_MODEL': 'LLM4AD_API_MODEL', 'LLM_BASE_URL': 'LLM4AD_API_BASE_URL'}
    if provider:
        matches = [g for g in groups if g.get('LLM_MODEL', '').startswith(provider)]
        if len(matches) != 1 or not all(matches[0].get(n) for n in names):
            raise ValueError(f'config["provider"] is {provider!r}: {path} needs exactly one group with LLM_MODEL="{provider}...", '
                             'LLM_API_KEY and LLM_BASE_URL, with no blank line inside it')
        # Assigned, not setdefault: a key must never be sent to another group's endpoint.
        os.environ.update({dest: matches[0][source] for source, dest in names.items()})
        return
    for group in groups:
        for key, value in group.items():
            os.environ.setdefault(key, value)
    for source, dest in names.items():
        if source in os.environ:
            os.environ.setdefault(dest, os.environ[source])


class FakeLLM(LLM):
    """Deterministic varied code for plumbing checks, never research evidence.
    Reports ~4 characters per token so token budgets can be exercised offline."""
    def __init__(self, task):
        super().__init__(do_auto_trim=False)
        self.task, self.count = task, 0
        self.last_usage = {}

    def draw_sample(self, prompt='', *args, **kwargs):
        messages = kwargs.get('messages')
        text = json.dumps(messages) if messages else prompt
        response = self._respond(prompt, messages, text)
        self.last_usage = {'prompt_tokens': len(text) // 4, 'completion_tokens': len(response) // 4,
                           'total_tokens': len(text) // 4 + len(response) // 4}
        return response

    def _respond(self, prompt, messages, text):
        self.count += 1
        if messages and 'Summarize empirical' in messages[0]['content']:
            return '<summary>Offline fixture only: paired improvements do not prove a mechanism.</summary>'
        hypothesis = {'observation': 'Code-based conjecture, not a measured failure.',
                      'mechanism': 'Distance lookahead may change route order.',
                      'intervention': 'Modify one distance score term.',
                      'prediction': 'mean_score_increases', 'risk': 'May increase route length.'}
        h = '<hypothesis>' + json.dumps(hypothesis) + '</hypothesis>'
        if messages and 'You propose' in messages[0]['content']:
            return h if 'mean_score_increases' in text else '<reflection>Try a distance lookahead term.</reflection>'
        tree = ast.parse(self.task.template_program)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        if fn.name == 'algo':
            # MEC: short perturbation searches, distinct in code and score.
            fn.body = ast.parse(
                'best = initial_population[0]\nfb = objective_function(best)\n'
                f'for _ in range({50 + 10 * (self.count % 7)}):\n'
                f'    x = np.clip(best + np.random.normal(0, {0.02 * (1 + self.count % 5)}, best.shape), '
                'individual_lower, individual_upper)\n'
                '    f = objective_function(x)\n    if f < fb:\n        best, fb = x, f\nreturn best').body
            code = ast.unparse(tree)
            tags = '<reflection>Offline fixture.</reflection>\n<summary>Offline fixture.</summary>\n'
            if messages:
                return tags + h + '\n<concept>Offline test search.</concept>\n```python\n' + code + '\n```'
            return '{Offline test search.}\n```python\n' + code + '\n```'
        bodies = [
            'return int(unvisited_nodes[np.argmin(distance_matrix[current_node, unvisited_nodes])])',
            'scores = []\nfor n in unvisited_nodes:\n    scores.append(distance_matrix[current_node, n] - 0.2 * distance_matrix[n, 0])\nreturn int(unvisited_nodes[np.argmin(scores)])',
            'scores = distance_matrix[current_node, unvisited_nodes] + 0.15 * np.mean(distance_matrix[unvisited_nodes], axis=1)\nreturn int(unvisited_nodes[np.argmin(scores)])',
            'n = min(unvisited_nodes, key=lambda n: distance_matrix[current_node, n] + 0.1 * distance_matrix[n, 0])\nreturn int(n)',
            'scores = np.square(distance_matrix[current_node, unvisited_nodes]) - 0.05 * distance_matrix[unvisited_nodes, 0]\nreturn int(unvisited_nodes[np.argmin(scores)])',
        ]
        if {'current_node', 'unvisited_nodes', 'distance_matrix'} <= {a.arg for a in fn.args.args}:
            fn.body = ast.parse(bodies[self.count % len(bodies)]).body
        else:
            fn.body = generic_variant(self.task.baseline_program(), self.count)
        code = ast.unparse(tree)
        if messages:
            return h + '\n<concept>Offline test heuristic.</concept>\n```python\n' + code + '\n```'
        return '{Offline test heuristic.}\n```python\n' + code + '\n```'

    def close(self):
        pass


def generic_variant(program, k):
    """Body of a fake candidate for any task: the baseline, with float outputs perturbed by an amount set by k
    so that candidates differ in score (EoH drops candidates whose score repeats one in its population)."""
    fn = next(n for n in ast.parse(program).body if isinstance(n, ast.FunctionDef))
    base = copy.deepcopy(fn)
    base.name, base.returns = '_base', None
    for a in base.args.args:
        a.annotation = None
    call = ', '.join(a.arg for a in fn.args.args)
    tail = ast.parse(f'import numpy as np\nr = _base({call})\n'
                     "if isinstance(r, np.ndarray) and r.dtype.kind == 'f':\n"
                     f'    r = r + {0.01 * k} * np.cos(np.arange(r.size) * {k}).reshape(r.shape)\n'
                     'elif isinstance(r, float):\n'
                     f'    r = r * (1 + {0.001 * k})\n'
                     'return r').body
    return [base] + tail


class BaselineRecorder:
    def __init__(self, baseline, path, llm):
        self.best, self.path, self.llm = baseline, path, llm
        self.attempts = self.valid = 0
        self.ids = {}  # method sample number -> candidate id, for parent links

    def record_parameters(self, *args):
        pass

    def register_function(self, func, program='', **kwargs):
        self.attempts += 1
        if getattr(func, 'sample_num', None) is not None:
            self.ids[func.sample_num] = self.attempts
        score = func.score
        if score is not None and np.isfinite(score):
            self.valid += 1
            if score > self.best.score:
                self.best = Candidate(self.attempts, program, func.algorithm, {'score': float(score)})
        else:
            score = None
        niche = getattr(func, 'niche', None)
        with self.path.open('a') as f:
            f.write(json.dumps({'id': self.attempts, 'sample_num': getattr(func, 'sample_num', None),
                                'score': score, 'code': program,
                                'concept': func.algorithm, 'operator': func.operator,
                                'parent_ids': [self.ids[p] for p in getattr(func, 'parents', []) if p in self.ids],
                                'niche': None if niche is None else int(niche),
                                'reflection': getattr(func, 'reflction', None),
                                'eval_seconds': getattr(func, 'evaluate_time', None),
                                'calls': self.llm.calls,
                                'total_tokens': self.llm.usage.get('total_tokens', 0),
                                'best_score': self.best.score}) + '\n')

    def finish(self):
        pass


def task_for(config, name, split):
    """The task's evaluation on a split; None for a task spec without a test split ("test": false)."""
    if name in config.get('task_specs', {}):
        spec = config['task_specs'][name]
        if spec.get('kind') == 'frontieror':
            # A FrontierOR Challenge problem (frontieror_task.py); no held-out split unless one is named.
            if split == 'test' and not spec.get('test'):
                return None
            return FrontierORTask(name, spec, split, smoke=config.get('smoke', False))
        if split == 'test' and spec.get('test') is False:
            return None
        return TaskAdapter(name, spec, split, smoke=config.get('smoke', False))
    t = config['task']
    if name == 'tsp_eohs':
        # probe_every records search routes for behaviour niching; it changes no score.
        return TSPSetEvaluation(split, timeout=t['timeout' if split == 'search' else 'test_timeout'],
                                probe_every=t.get('probe_every') if split == 'search' else None)
    if name == 'mec':
        seed = t['train_seed' if split == 'search' else 'test_seed']
        # Scores are -log(q / q_base) against the strongest human baseline from mec_offline.py.
        reference = json.loads(REFERENCE_FILE.read_text())[split][str(seed)]['q_base']
        return MECEvaluation(split, seed=seed, runs=t['runs_search' if split == 'search' else 'runs_test'],
                             reference=reference, run_seconds=t['run_seconds'])
    return RoutingEvaluation(task=name, size=t['size'],
                             instances=t['train_instances' if split == 'search' else 'test_instances'],
                             seed=t['train_seed' if split == 'search' else 'test_seed'],
                             capacity=t['capacity'], timeout=t['timeout'], split=split)


def run_worker(config, task_name, method, seed, out):
    started = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    train = task_for(config, task_name, 'search')
    evaluator = SecureEvaluator(train)
    base_code = train.baseline_program()
    base_result = normalized_result(evaluator.evaluate_program(base_code))
    if base_result['score'] is None:
        raise RuntimeError(f'baseline program failed evaluation: {base_result.get("error")}')
    spec_task = isinstance(train, (TaskAdapter, FrontierORTask))
    if getattr(train, 'allowed_modules', None):
        # EoH and PartEvo hoist a reply's top-level imports into the body only from the task's own module list.
        SampleTrimmer.hoistable_modules = frozenset(train.allowed_modules)
    baseline = Candidate(0, base_code, 'Task template' if spec_task else 'Nearest feasible neighbor', base_result)
    if spec_task:
        print(f'{task_name}: {train.decomposition}; protocol {train.protocol_id[:12]}', flush=True)
    if config['backend'] == 'fake':
        delegate = FakeLLM(train)
    else:
        from llm4ad.tools.llm.llm_api_https import HttpsApi
        load_env(config['dotenv'], config.get('provider'))
        delegate = HttpsApi(host=config['endpoint'], model=config['model'],
                            key=os.environ['LLM4AD_API_KEY'], max_retries=config.get('llm_retries', 1),
                            do_auto_trim=False, **config['llm'])
    llm = BudgetedLLM(delegate, config['max_calls'], out / 'llm_trace.jsonl',
                      max_total_tokens=config.get('max_total_tokens'))
    # Seed algorithms every method starts from; scored like any candidate, without LLM calls. They go through
    # the trimming LLM samples get, so top-level imports are moved into the body (methods rebuild the program
    # from the template's imports) and imports outside the allowlist are dropped.
    seeds = []
    # A task spec's own seed_population (shared initial programs for that task) overrides the global one.
    seed_population = config.get('task_specs', {}).get(task_name, {}).get('seed_population',
                                                                        config.get('seed_population'))
    if seed_population:
        for s in json.loads((HERE / seed_population.format(seed=seed)).read_text()):
            body = SampleTrimmer.trim_preface_of_function(s['code'])
            seeds.append((s['algorithm'].strip(), str(SampleTrimmer.sample_to_program(body, train.template_program))))
        seeds = seeds[:config.get('seed_population_limit', len(seeds))]
    if method in BASELINES:
        scalar_task = copy.copy(train)
        # PartEvo's 'tour' feature reads probe_tours from the detailed result; PartEvo accepts either form.
        partevo_options = config.get('partevo', {})
        if 'tour' in partevo_options.get('features', ()) and not getattr(train, 'probe_every', None):
            raise ValueError(f"PartEvo's 'tour' feature needs probe tours, which {task_name} does not record")
        scalar_task.detailed = method == 'partevo' and 'tour' in partevo_options.get('features', ())
        recorder = BaselineRecorder(baseline, out / 'candidates.jsonl', llm)
        # Seeds count as samples in both methods; add them so the LLM-call cap is what ends the run.
        common = dict(llm=llm, evaluation=scalar_task, profiler=recorder,
                      max_generations=None, max_sample_nums=config['max_calls'] + len(seeds),
                      pop_size=config['population_size'], num_samplers=1, num_evaluators=1)
        if method == 'eoh':
            from llm4ad.method.eoh import EoH
            search = EoH(initial_programs=seeds, **common)
        else:
            from llm4ad.method.partevo import PartEvo
            seed_file = out / 'seed_population.json'
            dump(seed_file, [{'algorithm': a, 'function': c} for a, c in seeds])
            # PartEvo counts parsed programs only (re/se add LLM calls); BudgetedLLM caps the calls.
            search = PartEvo(partition_number=config['partitions'], local_algo_base=str(seed_file) if seeds else '',
                             niche_log_path=str(out / 'niches.jsonl') if config.get('niche_log') else None,
                             feature_used=tuple(partevo_options.get('features', ('ast',))),
                             recluster_every=partevo_options.get('recluster_every'),
                             operators=tuple(partevo_options.get('operators', ('re', 'se', 'cn', 'lge'))), **common)
        search.run()
        best, attempts, valid = recorder.best, recorder.attempts, recorder.valid
    else:
        options = {'pop_size': config['population_size'], 'partitions': config['partitions'],
                   'seed': seed, 'summary_interval': config['summary_interval'],
                   'operators': tuple(config['operators']), **VARIANTS[method],
                   **{k: config[k] for k in ('experience_alpha', 'min_rel_improvement') if k in config}}
        if options.get('constraints'):
            if not isinstance(train, FrontierORTask):
                raise ValueError(f'{method} needs a FrontierOR task: per-instance statuses, solutions and time limits')
            generated = config['task_specs'][task_name].get('generated')
            options['constraints'] = Constraints(confirm=task_for(config, task_name, 'confirm') if generated else None,
                                                 known=train.known_solutions(), **config.get('constraints', {}))
        # With a seed population HypoEvo starts from the seeds alone, as EoH and PartEvo do; nearest neighbour
        # stays the fallback winner for all three methods (BaselineRecorder starts from it).
        search = HypoEvo(llm, train, out, initial_candidate=None if seeds else baseline,
                         initial_programs=seeds, **options)
        best = max(search.run(), baseline, key=lambda c: c.score)
        attempts, valid = search.attempts, search.valid
    # Test data is constructed only after search; it never enters prompts or memory.
    test = task_for(config, task_name, 'test')
    if test is not None:
        test_evaluator = SecureEvaluator(test)
        tested = normalized_result(test_evaluator.evaluate_program(best.code))
        base_test = normalized_result(test_evaluator.evaluate_program(base_code))
    else:  # no held-out split: report the search scores, as EoH does
        tested, base_test = best.result, base_result
    (out / 'best.py').write_text(best.code)
    success = llm.stop_reason != 'api_error' and tested['score'] is not None and base_test['score'] is not None
    tokens, token_limit = llm.usage.get('total_tokens', 0), config.get('max_total_tokens')
    # With a token budget, a run is complete once the tokens ran out; max_calls is only a runaway guard.
    exhausted = tokens >= token_limit if token_limit else llm.calls == config['max_calls']
    status = 'completed' if success and exhausted else 'incomplete'
    result = {'status': status, 'protocol_fingerprint': config['fingerprint'],
              'backend': config['backend'], 'task': task_name, 'method': method, 'seed': seed,
              'llm_calls': llm.calls, 'failed_calls': llm.failures, 'usage': llm.usage,
              'max_total_tokens': token_limit,
              'token_overrun': max(0, tokens - token_limit) if token_limit else None,
              'stop_reason': llm.stop_reason or 'budget_exhausted', 'attempts': attempts, 'valid': valid,
              'search_score': best.score, 'test': tested, 'baseline_test': base_test,
              'elapsed_seconds': time.monotonic() - started}
    if spec_task:
        result.update(held_out=test is not None, score_decomposition=train.decomposition,
                      search_protocol_id=train.protocol_id,
                      test_protocol_id=test.protocol_id if test is not None else None)
    if success and spec_task:
        # Cost = minus the score (LLM4AD scores are higher-better), so that every task's table reads lower-better.
        result['test_cost'] = -tested['score']
        result['baseline_test_cost'] = -base_test['score']
        result['improvement_over_baseline_percent'] = (
            100 * (tested['score'] - base_test['score']) / abs(base_test['score']) if base_test['score'] else None)
    elif success and task_name == 'tsp_eohs':
        # score is minus the mean gap to LKH over the instances.
        result['test_gap'] = -tested['score']
        result['test_gap_by_size'] = tested['gap_by_size']
        result['baseline_test_gap'] = -base_test['score']
    elif success and task_name == 'mec':
        # score = -mean_i log(q_i / q_base,i), so exp(-score) - 1 is the geometric-mean gap to the strongest human baseline.
        result['test_task_gap'] = math.exp(-tested['score']) - 1
        result['test_feasible_rate'] = float(np.mean([r['feasible'] for r in tested['runs']]))
        result['baseline_test_task_gap'] = math.exp(-base_test['score']) - 1
    elif success:
        result['test_mean_cost'] = -tested['score']
        result['improvement_over_nn_percent'] = 100 * (tested['score'] - base_test['score']) / abs(base_test['score'])
    dump(out / 'result.json', result)
    return 0 if status == 'completed' else 1


def source_hash(config=None):
    paths = list((ROOT / 'llm4ad/method/hypoevo').glob('*.py')) + list(HERE.glob('*.py'))
    paths += list((ROOT / 'llm4ad/method/eoh').glob('*.py'))
    paths += list((ROOT / 'llm4ad/method/partevo').glob('*.py'))
    paths += list((ROOT / 'llm4ad/base').glob('*.py'))
    paths += [ROOT / 'llm4ad/tools/llm/llm_api_https.py']
    paths += [ROOT / p for p in ('llm4ad/__init__.py', 'llm4ad/method/__init__.py', 'llm4ad/task/__init__.py')]
    paths += [ROOT / f'llm4ad/task/optimization/{t}_construct/template.py' for t in ('tsp', 'cvrp')]
    paths += list((HERE / 'seeds').glob('*.json'))
    for spec in (config or {}).get('task_specs', {}).values():
        if spec.get('kind') == 'frontieror':
            # The problem's data is in the task's protocol_id; its code and inputs here.
            paths += [HERE / f for f in (spec.get('reference'), spec.get('baseline'),
                                         spec.get('smoke', {}).get('baseline'),
                                         spec.get('smoke', {}).get('reference')) if f]
            # Its confirm instances are in no search protocol_id.
            if spec.get('generated'):
                paths += list((HERE / spec['generated']).resolve().glob('*.json'))
            continue
        paths += module_files(spec['evaluation'])
        if spec.get('baseline'):
            paths.append(HERE / spec['baseline'])
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'outputs/pilot')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--suite', choices=['pilot', 'ablations'], default='pilot')
    parser.add_argument('--methods', nargs='+', choices=[*VARIANTS, *BASELINES])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--tasks', nargs='+', help=f'built-in {BUILTIN_TASKS} or keys of config["task_specs"]')
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--max-tokens', type=int, dest='max_total_tokens',
                        help='token budget per run (prompt + completion); max_calls stays as a runaway guard')
    parser.add_argument('--jobs', type=int, default=1,
                        help='concurrent run workers (API rate limits permitting)')
    parser.add_argument('--dotenv', type=Path, default=ROOT / '.env')
    parser.add_argument('--worker', nargs=3, metavar=('TASK', 'METHOD', 'SEED'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.worker:
        task_name, method, seed = args.worker
        args.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            return run_worker(config, task_name, method, int(seed), args.output_dir)
        except Exception as exc:
            dump(args.output_dir / 'result.json', {'status': 'failed', 'task': task_name,
                 'method': method, 'seed': int(seed), 'error_type': type(exc).__name__,
                 'protocol_fingerprint': config['fingerprint']})
            raise
    if args.suite == 'ablations':
        config['methods'] = [*VARIANTS, 'eoh']
    for attr in ('methods', 'seeds', 'tasks', 'max_calls', 'max_total_tokens'):
        if getattr(args, attr) is not None:
            config[attr] = getattr(args, attr)
    config['backend'] = 'fake' if args.smoke else 'https'
    if args.smoke:
        config['smoke'] = True  # task specs merge in their 'smoke' arguments
        config['seeds'] = [2024]
        config['max_calls'] = args.max_calls or 12
        config['population_size'], config['partitions'] = 4, 2
        if 'mec' in config['tasks']:
            config['task'].update(runs_search=1, runs_test=1)
        elif {'tsp', 'cvrp'} & set(config['tasks']) and 'task' in config:
            config['task'].update(size=8, train_instances=3, test_instances=4)
        if config.get('seed_population') or any(t.get('seed_population') for t in config.get('task_specs', {}).values()):
            config['seed_population_limit'] = 4
    if (config['max_calls'] < 1 or not 1 <= config['partitions'] <= config['population_size'] or
            config.get('task', {}).get('train_seed', 0) == config.get('task', {}).get('test_seed', 1)):
        raise ValueError('invalid budget, population, or non-disjoint data seeds')
    unknown = set(config['tasks']) - set(BUILTIN_TASKS) - set(config.get('task_specs', {}))
    if unknown:
        raise ValueError(f'unknown tasks {sorted(unknown)}: add them to config["task_specs"]')
    if set(BUILTIN_TASKS) & set(config['tasks']) and 'task' not in config:
        raise ValueError('built-in tasks need config["task"]')
    if any(m not in VARIANTS and m not in BASELINES for m in config['methods']):
        raise ValueError('unknown method')
    config['source_hash'] = source_hash(config)
    config['python_version'] = sys.version.split()[0]
    config['package_versions'] = {name: importlib.metadata.version(name) for name in
                                  ('numpy', 'scipy', 'scikit-learn', 'codebleu', 'tree-sitter', 'tree-sitter-python')}
    if args.run:
        load_env(args.dotenv, config.get('provider'))
        if not os.environ.get('LLM4AD_API_KEY'):
            raise ValueError('Set LLM_API_KEY or LLM4AD_API_KEY; do not put keys in config files')
        config['endpoint'] = os.environ.get('LLM4AD_API_BASE_URL') or os.environ.get('LLM4AD_API_HOST')
        config['model'] = os.environ.get('LLM4AD_API_MODEL')
        if not config['endpoint'] or not config['model']:
            raise ValueError('Set LLM_BASE_URL and LLM_MODEL')
    config['dotenv'] = str(args.dotenv.resolve())
    fingerprinted = {k: v for k, v in config.items() if k != 'dotenv'}
    config['fingerprint'] = hashlib.sha256(json.dumps(fingerprinted, sort_keys=True).encode()).hexdigest()
    runs = [(t, m, s) for t in config['tasks'] for m in config['methods'] for s in config['seeds']]
    print(json.dumps({'runs': len(runs), 'maximum_calls': len(runs) * config['max_calls'],
                      'backend': config['backend'], 'methods': config['methods'],
                      'task': config.get('task'), 'task_specs': config.get('task_specs')}, indent=2), flush=True)
    if not (args.smoke or args.run):
        print('Dry run only. Use --smoke for offline verification or --run for real LLM calls.')
        return 0
    out = args.output_dir.resolve()
    resolved = out / 'resolved_config.json'
    if resolved.exists() and json.loads(resolved.read_text())['fingerprint'] != config['fingerprint']:
        raise ValueError('output directory belongs to a different protocol/source; choose a new one')
    dump(resolved, config)
    pending = []
    for task_name, method, seed in runs:
        run_dir = out / task_name / method / str(seed)
        result_path = run_dir / 'result.json'
        if result_path.exists() and json.loads(result_path.read_text()).get('status') == 'completed':
            continue
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError(f'Incomplete run at {run_dir}; preserve it and choose a new output directory')
        pending.append((task_name, method, seed, run_dir))
    stopped = threading.Event()

    def launch(task_name, method, seed, run_dir):
        # After any incomplete run, do not start new paid work; running workers finish.
        if stopped.is_set():
            return None
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--config', str(resolved),
                   '--output-dir', str(run_dir), '--worker', task_name, method, str(seed)]
        print(f'Running {task_name}/{method}/{seed}', flush=True)
        with (run_dir / 'console.log').open('w') as log:
            try:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=(os.name == 'posix'))
                returncode = process.wait(timeout=config['worker_timeout'])
            except subprocess.TimeoutExpired:
                if os.name == 'posix':
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                dump(run_dir / 'result.json', {'status': 'timeout', 'task': task_name, 'method': method,
                                               'seed': seed, 'protocol_fingerprint': config['fingerprint']})
                returncode = 1
        if returncode:
            stopped.set()
            print(f'Incomplete run; no new runs will start. Inspect {run_dir / "console.log"}', flush=True)
        else:
            print(f'Finished {task_name}/{method}/{seed}', flush=True)
        return returncode

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        codes = list(pool.map(lambda job: launch(*job), pending))
    if stopped.is_set():
        print(f'Stopped: {sum(c == 1 for c in codes)} incomplete, {sum(c is None for c in codes)} not started.',
              flush=True)
        return 1
    from analyze_results import analyze
    analyze(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
