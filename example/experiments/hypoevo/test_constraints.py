"""Offline checks of HypoEvo's hard constraints (llm4ad/method/hypoevo/constraints.py): a scripted LLM and a fake
evaluation, so every gate is exercised without solvers. The same gates on real programs: pilot_analysis/
frontieror_gate_test.py."""
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from frontieror_prepare import split
from frontieror_seeds import EXACT, make_seeds
from llm4ad.base import Evaluation
from llm4ad.method.hypoevo import HypoEvo
from llm4ad.method.hypoevo.constraints import BestKnown, Constraints, failures, mark_stuck, merge, verdict
from llm4ad.method.hypoevo.hypoevo import gate
from llm4ad.method.hypoevo.memory import ExperimentMemory
from llm4ad.method.hypoevo.population import Candidate
from llm4ad.method.hypoevo.prompt import DEFAULT_MODULES, generation_prompt

TEMPLATE = 'def solve(instance: dict, time_limit_s: int) -> dict:\n    return {}\n'


def program(tag):
    return TEMPLATE.replace('return {}', f'return {{"tag": "{tag}"}}')


def outcome(scores, prefix='p'):
    """scores: {instance: score or None for a failed run}"""
    runs = {n: {'status': 'infeasible' if s is None else 'ok', 'score': s or 0.0, 'objective': None if s is None else 100 * s,
                'message': 'Constraint (9): ride time 31 > 30' if s is None else 'feasible', 'wall_s': 1.0,
                'solution': {'value': s}} for n, s in scores.items()}
    return {'score': sum(r['score'] for r in runs.values()) / len(runs), 'instances': runs, 'protocol_id': prefix,
            'instance_scores': {f'{prefix}:{n}': r['score'] for n, r in runs.items()}}


class FakeTask(Evaluation):
    """Scores programs by their tag from a table {tag: [scores per evaluation]}; the last entry repeats."""
    allowed_modules = ('math', 'time', 'ortools')

    def __init__(self, table, names=('a', 'tiny')):
        super().__init__(template_program=TEMPLATE, task_description='Task text.', timeout_seconds=None, exec_code=False)
        self.table, self.seen, self.instance_names = table, {}, list(names)

    def instance_text(self, name):
        return json.dumps({'data of': name})

    def evaluate_program(self, program_str, callable_func=None, **kwargs):
        return self.run(program_str, **kwargs)

    def run(self, code, instances=None, limit_scale=1.0):
        found = re.search(r'''["']tag["']: ["'](\w+)["']''', code)
        tag = found.group(1) if found else 'template'
        self.seen[tag] = self.seen.get(tag, -1) + (limit_scale == 1.0)
        rows = self.table.get(tag, [{n: None for n in self.instance_names}])
        row = rows[max(0, min(self.seen[tag], len(rows) - 1))]
        return copy.deepcopy(outcome({n: s for n, s in row.items() if instances is None or n in instances}))


class Script:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def draw_sample(self, prompt='', *args, **kwargs):
        self.prompts.append(kwargs['messages'][-1]['content'])
        return self.replies.pop(0)

    def close(self):
        pass


def reply(tag):
    return f'<concept>{tag}</concept>\n```python\n{program(tag)}```'


def method(tmp_path, table, replies, seeds=('seed',), confirm=None, **options):
    task, llm = FakeTask(table), Script(replies)
    confirm_task = FakeTask(confirm, [f'c{i}' for i in range(8)]) if confirm else None
    m = HypoEvo(llm, task, tmp_path, max_calls=len(replies), partitions=1, pop_size=4, hypothesis_enabled=False,
                operators=('cross',), initial_programs=[(s, program(s)) for s in seeds],
                constraints=Constraints(confirm=confirm_task, **options))
    m.evaluator.evaluate_program = task.run
    if confirm_task:
        m.confirm_evaluator.evaluate_program = confirm_task.run
    return m, llm


def gates(tmp_path):
    return [(g['gate'], g['id'], g['decision']) for g in map(json.loads, (tmp_path / 'gates.jsonl').read_text().splitlines())]


def test_a_failing_child_is_kept_out_and_repaired_with_the_checkers_words(tmp_path):
    table = {'seed': [{'a': .9, 'tiny': 1}], 'bad': [{'a': 1.5, 'tiny': None}], 'fixed': [{'a': .95, 'tiny': 1}]}
    m, llm = method(tmp_path, table, [reply('bad'), reply('fixed')])
    best = m.run()
    assert 'Constraint (9): ride time 31 > 30' in llm.prompts[1] and '"tag": "bad"' in llm.prompts[1].replace("'", '"')
    assert best.concept == 'fixed' and {x.concept for x in m.population.members} == {'seed', 'fixed'}
    assert ('G2', 2, 'rejected') in gates(tmp_path) and ('G2', 3, 'passed') in gates(tmp_path)
    rows = [json.loads(x) for x in (tmp_path / 'candidates.jsonl').read_text().splitlines()]
    assert [(r['operator'], r.get('repair_of')) for r in rows] == [('seed', None), ('cross', None), ('repair', 2)]
    assert all('solution' not in r for x in rows for r in x['result']['instances'].values())  # logs stay small


def test_repairs_are_bounded_and_code_the_gate_rejects_is_repaired_too(tmp_path):
    table = {'seed': [{'a': .9, 'tiny': 1}], 'bad': [{'a': .9, 'tiny': None}]}
    broken = '<concept>x</concept>\n```python\nimport os\n' + program('bad') + '```'
    m, llm = method(tmp_path, table, [broken, reply('bad'), reply('bad'), reply('bad')], repairs=2)
    best = m.run()
    assert 'unsupported import' in llm.prompts[1]
    rows = [json.loads(x) for x in (tmp_path / 'candidates.jsonl').read_text().splitlines()]
    assert [r['operator'] for r in rows] == ['seed', 'cross', 'repair', 'repair', 'cross'] and best.concept == 'seed'


def test_a_rejected_programs_accepted_solutions_still_count_as_known(tmp_path):
    # 'bad' fails on tiny, so it stays out; its solution to a was accepted and shows the seed is stuck below it.
    table = {'seed': [{'a': .9, 'tiny': 1}], 'bad': [{'a': 1.5, 'tiny': None}], 'fixed': [{'a': 1.5, 'tiny': 1}]}
    m, llm = method(tmp_path, table, [reply('bad'), '<diagnosis>d</diagnosis>', reply('fixed')], repairs=0)
    assert m.run().concept == 'fixed'
    assert [g for g in gates(tmp_path) if g[0] == 'G3'] == [('G3', 1, 'structural_gap'), ('G3', 3, 'gap_closed')]


def test_a_failing_seed_stands_in_until_something_failure_free_exists(tmp_path):
    table = {'seed': [{'a': .9, 'tiny': None}], 'fixed': [{'a': .2, 'tiny': .2}]}
    m, _ = method(tmp_path, table, [reply('fixed')])
    best = m.run()
    assert best.concept == 'fixed' and [x.concept for x in m.population.members] == ['fixed']
    assert gates(tmp_path)[0] == ('G2', 1, 'stand_in')


def test_a_lucky_score_does_not_make_a_champion(tmp_path):
    # 'lucky' scores 0.99 once and 0.90 after that: its mean 0.945 is under the champion's 0.95.
    table = {'seed': [{'a': .95, 'tiny': .95}], 'lucky': [{'a': .99, 'tiny': .99}, {'a': .9, 'tiny': .9}]}
    m, _ = method(tmp_path, table, [reply('lucky')])
    assert m.run().concept == 'seed'
    assert ('G4', 2, 'not_better_on_average') in gates(tmp_path)
    assert next(x for x in m.population.members if x.concept == 'lucky').score == pytest.approx(.945)


@pytest.mark.parametrize('values,expected', [([.95] * 8, 'kept_champion'), ([.99] * 8, 'new_champion'),
                                             ([.99] * 7 + [None], 'failed_on_confirmation')])
def test_a_champion_is_confirmed_on_instances_the_search_does_not_score(tmp_path, values, expected):
    table = {'seed': [{'a': .9, 'tiny': .9}], 'child': [{'a': .95, 'tiny': .95}]}
    confirm = {'seed': [{f'c{i}': .95 for i in range(8)}], 'child': [{f'c{i}': v for i, v in enumerate(values)}]}
    m, _ = method(tmp_path, table, [reply('child')], confirm=confirm)
    assert m.run().concept == ('child' if expected == 'new_champion' else 'seed')
    assert gates(tmp_path)[-1] == ('G4', 2, expected) or (expected != 'failed_on_confirmation' and ('G4', 2, expected) in gates(tmp_path))
    assert any(x.concept == 'child' for x in m.population.members) == (expected != 'failed_on_confirmation')


def test_a_structural_gap_becomes_a_counterexample_step(tmp_path):
    known = {'tiny': {'score': 1.0, 'objective': 100.0, 'solution': {'route': [1, 2]}, 'source': 'exact'}}
    table = {'seed': [{'a': .9, 'tiny': .9933}], 'child': [{'a': .9, 'tiny': 1.0}]}
    m, llm = method(tmp_path, table, ['<diagnosis>earliest start</diagnosis>', reply('child')], known=known)
    best = m.run()
    assert '{"route":[1,2]}' in llm.prompts[0] and '{"data of": "tiny"}' in llm.prompts[0]
    assert 'DIAGNOSIS\nearliest start' in llm.prompts[1] and 'ortools' in llm.prompts[1]
    assert best.concept == 'child' and {('G3', 1, 'structural_gap'), ('G3', 2, 'gap_closed')} <= set(gates(tmp_path))


def test_a_solution_the_champion_found_itself_is_no_structural_gap(tmp_path):
    known = {'tiny': {'score': 1.0, 'objective': 100.0, 'solution': {'r': 1}, 'source': 'file#0', 'program': None}}
    table = {'seed': [{'a': .9, 'tiny': .9}], 'child': [{'a': .8, 'tiny': .8}]}
    m, _ = method(tmp_path, table, [reply('child')], known=known)
    m.known.best['tiny']['program'] = hashlib.sha256(gate(m.evaluation, program('seed')).encode()).hexdigest()
    m.run()
    assert ('G3', 1, 'search_limited') in gates(tmp_path)
    assert not any(g[2] == 'structural_gap' for g in gates(tmp_path))


def test_a_champion_is_failure_free_on_every_confirmation_instance(tmp_path):
    table = {'seed': [{'a': .9, 'tiny': .9}], 'child': [{'a': .95, 'tiny': .95}]}
    # Better on every instance it solves; its one failure is outside the block of 6 it is compared on.
    confirm = {'seed': [{f'c{i}': .9 for i in range(8)}], 'child': [{f'c{i}': .99 if i < 7 else None for i in range(8)}]}
    m, _ = method(tmp_path, table, [reply('child')], confirm=confirm, confirm_block=6)
    m.challenges = 0
    assert m.run().concept == 'seed'
    decisions = [g for g in gates(tmp_path) if g[0] == 'G4']
    assert decisions[0] == ('G4', 1, 'new_champion') and decisions[-1] == ('G4', 2, 'failed_on_confirmation')


def test_without_a_champion_a_program_failing_confirmation_stays_and_beats_a_later_stand_in(tmp_path):
    # README §19.3: 'good' fails no search instance but 2 of 8 confirmation ones. It used to be evicted, which emptied
    # the population and let 'worse' (fails tiny) in as the run's result.
    table = {'seed': [{'a': .9, 'tiny': None}], 'good': [{'a': .8, 'tiny': .8}], 'worse': [{'a': .9, 'tiny': None}]}
    confirm = {'good': [{f'c{i}': None if i < 2 else .9 for i in range(8)}]}
    m, _ = method(tmp_path, table, [reply('good'), reply('worse')], confirm=confirm, repairs=0)
    best = m.run()
    assert best.concept == 'good' and [x.concept for x in m.population.members] == ['good']
    log = [json.loads(x) for x in (tmp_path / 'gates.jsonl').read_text().splitlines()]
    kept = [g for g in log if g['decision'] == 'failed_on_confirmation']
    assert kept and kept[0]['kept'] and kept[0]['confirm_failures'] == 2  # counted over all 8, not the first block
    assert ('G2', 3, 'rejected') in gates(tmp_path)


def test_without_a_champion_the_result_has_the_fewest_failures_over_search_and_confirmation(tmp_path):
    # Both fail no search instance; 'high' scores more but fails 3 confirmation instances, 'steady' fails 1.
    table = {'seed': [{'a': .5, 'tiny': None}], 'high': [{'a': .95, 'tiny': .95}], 'steady': [{'a': .8, 'tiny': .8}]}
    confirm = {'high': [{f'c{i}': None if i < 3 else .9 for i in range(8)}],
               'steady': [{f'c{i}': None if i == 7 else .9 for i in range(8)}]}
    m, _ = method(tmp_path, table, [reply('high'), reply('steady')], confirm=confirm, repairs=0)
    best = m.run()
    assert best.concept == 'steady' and m.champion is None
    fallback = [json.loads(x) for x in (tmp_path / 'gates.jsonl').read_text().splitlines()][-1]
    assert fallback['decision'] == 'fallback' and sorted(fallback['failures'].values()) == [1, 3]


def test_a_champion_removes_members_kept_without_one(tmp_path):
    table = {'seed': [{'a': .5, 'tiny': None}], 'shaky': [{'a': .8, 'tiny': .8}], 'clean': [{'a': .9, 'tiny': .9}]}
    confirm = {'shaky': [{f'c{i}': None if i == 0 else .9 for i in range(8)}], 'clean': [{f'c{i}': .9 for i in range(8)}]}
    m, _ = method(tmp_path, table, [reply('shaky'), reply('clean')], confirm=confirm, repairs=0)
    assert m.run().concept == 'clean' and [x.concept for x in m.population.members] == ['clean']


def test_an_exact_model_is_sent_back_until_it_reaches_the_reference(tmp_path):
    table = {'strict': [{'tiny': .9933}], 'right': [{'tiny': 1.0}]}

    class Task(FakeTask):
        def validate(self, code):
            return code

        def evaluate_program(self, code, callable_func=None, **kwargs):
            result = self.run(code)
            for r in result['instances'].values():
                r.update(time_limit_s=60, peak_mb=10.0)
            return {**result, 'feasible_instances': len(result['instances'])}

    for target, expected in ((0.0, 'strict'), (1 - 1e-4, 'right')):
        llm = Script([reply('strict'), reply('right')])
        llm.calls = 0
        seeds = make_seeds(Task(table, ('tiny',)), llm, 1, 1, tmp_path / f'{target}.jsonl', ask_for=EXACT, target=target)
        assert expected in seeds[0]['code'] and 'Write an exact method' in llm.prompts[0]
    assert 'this is not an exact method' in llm.prompts[1] and '0.9933' in llm.prompts[1]


def test_prepared_instances_put_hard_ones_first_and_cover_every_kind():
    made = [{'name': f'g{i}', 'kind': k, 'hard': i % 10 == 0, **({} if i % 17 == 1 else {'reference': 1.0})}
            for i in range(100) for k in [('uniform', 'grid', 'mixed', 'small')[i % 4]]]
    kept = split(made, 10, 24, np.random.default_rng(0))
    for name, size in (('search', 10), ('confirm', 24)):
        part = [m for m in kept if m['split'] == name]
        assert len(part) == size and {m['kind'] for m in part} == {'uniform', 'grid', 'mixed', 'small'}
    assert sum(m['hard'] for m in kept if m['split'] == 'search') == 5 and len({m['name'] for m in kept}) == 34
    assert all('reference' in m for m in kept)
    with pytest.raises(ValueError, match='accepted solution'):
        split(made[:20], 10, 24, np.random.default_rng(0))


def test_gap_detection_separates_stuck_from_search_limited():
    known = BestKnown({'a': {'score': 1.0, 'objective': 1, 'solution': None, 'source': 'r'},
                       'b': {'score': 1.0, 'objective': 1, 'solution': None, 'source': 'r'},
                       'c': {'score': 1.0, 'objective': 1, 'solution': None, 'source': 'r'}})
    result = outcome({'a': .99, 'b': .98, 'c': .9995})
    gaps = mark_stuck(known.gaps(result, 0.002), outcome({'a': .99, 'b': .95}))
    assert [(g['instance'], g['stuck']) for g in gaps] == [('b', False), ('a', True)]  # c is within the tolerance


def test_best_known_keeps_only_accepted_better_solutions():
    known = BestKnown({'a': {'score': 1.0, 'objective': 100, 'solution': None, 'source': 'reference'}})
    known.update(1, outcome({'a': .9}))
    assert known.best['a']['solution'] is None
    known.update(2, outcome({'a': 1.0}))  # as good as the reference, and it comes with a solution
    assert known.best['a']['source'] == 2 and known.best['a']['solution'] == {'value': 1.0}
    known.update(3, outcome({'a': None, 'b': .5}))
    assert known.best['a']['source'] == 2 and known.best['b']['source'] == 3


def test_verdict_and_merge():
    a, b = outcome({f'i{k}': .9 for k in range(8)}), outcome({f'i{k}': .92 for k in range(8)})
    assert verdict(a, b)['replace'] and not verdict(b, a)['replace'] and not verdict(a, a)['replace']
    few = {f'i{k}': .9 for k in range(4)}
    assert not verdict(outcome(few), outcome({k: 1.0 for k in few}))['replace']  # 4 instances cannot reach p < 0.05
    assert verdict(outcome({'i': None}), outcome({'i': .1}))['reason'] == 'champion_failed'
    assert verdict(a, {'score': None})['reason'] == 'challenger_failed'
    both = merge(outcome({'x': None, 'y': .8}), outcome({'x': .9, 'y': .9}))
    assert set(failures(both)) == {'x'} and both['instance_scores']['p:y'] == pytest.approx(.85)


def test_unvalidated_improvements_are_recalled_only_on_request(tmp_path):
    parent = Candidate(1, 'p', 'p', outcome({'a': .9, 'b': .9}))
    for flag in (False, True):
        memory = ExperimentMemory(tmp_path / f'{flag}.jsonl', recall_unvalidated=flag)
        memory.add(child_id=2, parents=[parent], operator='cross', hypothesis=None, child_code='c', result=outcome({'a': 1., 'b': 1.}))
        found = memory.retrieve([1])
        assert len(found) == flag and all(r['validated'] is False for r in found)


def test_the_generation_prompt_names_the_tasks_own_modules():
    default, own = (generation_prompt('ctx', 'cross', modules=m)[1]['content'] for m in (None, ('time', 'ortools')))
    assert DEFAULT_MODULES in default and 'Use only numpy' not in own and 'Import only these modules: time, ortools.' in own


def test_constraints_off_leaves_no_trace(tmp_path):
    task = FakeTask({'seed': [{'a': .9, 'tiny': None}]})
    m = HypoEvo(Script([reply('seed2')]), task, tmp_path, max_calls=1, partitions=1, hypothesis_enabled=False,
                initial_programs=[('seed', program('seed'))])
    m.evaluator.evaluate_program = task.run
    m.run()
    assert not (tmp_path / 'gates.jsonl').exists() and m.champion is None and not hasattr(task, 'keep_solutions')


def test_an_instance_no_program_solves_stops_blocking_after_three_programs_fail_it(tmp_path):
    # hoffman1993, 2026-12-11: no program solved one search instance in the time limit, so G2 kept every program out
    # and the population held one stand-in for the whole run. 'hard' is that instance here.
    table = {'s1': [{'a': .5, 'hard': None}], 's2': [{'a': .6, 'hard': None}], 's3': [{'a': .7, 'hard': None}],
             'better': [{'a': .9, 'hard': None}], 'broken': [{'a': .95, 'hard': None, 'tiny': None}]}
    task = FakeTask(table, ('a', 'hard'))
    m, _ = method(tmp_path, table, [reply('better')], seeds=('s1', 's2', 's3'), repairs=0)
    m.evaluation = task
    m.evaluator.evaluate_program = task.run
    best = m.run()
    decisions = [g for g in gates(tmp_path) if g[0] == 'G2']
    # The first two fail the same instance, so both stand in; the third failure makes 'hard' unsolved.
    assert decisions[:3] == [('G2', 1, 'stand_in'), ('G2', 2, 'stand_in'), ('G2', 3, 'passed_unsolved')]
    assert ('G2', 4, 'passed_unsolved') in decisions and m._unsolved() == {'hard'}
    assert best.concept == 'better' and m.champion is best
    assert {x.concept for x in m.population.members} >= {'s3', 'better'}


def test_once_a_program_solves_the_instance_failing_it_blocks_again(tmp_path):
    table = {'s1': [{'a': .5, 'hard': None}], 's2': [{'a': .6, 'hard': None}], 's3': [{'a': .9, 'hard': None}],
             'solver': [{'a': .3, 'hard': .3}], 'relapse': [{'a': .99, 'hard': None}]}
    task = FakeTask(table, ('a', 'hard'))
    m, llm = method(tmp_path, table, [reply('solver'), reply('relapse')], seeds=('s1', 's2', 's3'), repairs=0)
    m.evaluation = task
    m.evaluator.evaluate_program = task.run
    best = m.run()
    log = gates(tmp_path)
    assert ('G2', 3, 'left') in log and ('G2', 5, 'rejected') in log
    # 's3' was the champion while nobody solved 'hard'; 'solver' scores less on average but fails nothing.
    assert best.concept == 'solver' and [x.concept for x in m.population.members] == ['solver']
    champion = [json.loads(x) for x in (tmp_path / 'gates.jsonl').read_text().splitlines()
                if json.loads(x)['decision'] == 'new_champion']
    assert [c['id'] for c in champion] == [3, 4] and champion[-1]['reason'] == 'champion_fails_search'


def test_unsolved_after_zero_keeps_every_failure_blocking(tmp_path):
    table = {'s1': [{'a': .5, 'hard': None}], 's2': [{'a': .6, 'hard': None}], 's3': [{'a': .7, 'hard': None}]}
    task = FakeTask(table, ('a', 'hard'))
    m, _ = method(tmp_path, table, [reply('s1')], seeds=('s1', 's2', 's3'), unsolved_after=0, repairs=0)
    m.evaluation = task
    m.evaluator.evaluate_program = task.run
    m.run()
    assert {g[2] for g in gates(tmp_path) if g[0] == 'G2'} == {'stand_in'} and m.champion is None


def test_a_repair_request_says_which_failures_do_not_reject():
    from llm4ad.method.hypoevo.constraints import failure_report
    text = failure_report(outcome({'a': None, 'hard': None, 'b': .5}), unsolved={'hard'})
    assert 'A failure on hard does not reject a program' in text
    assert text.index('- a:') < text.index('- hard:')
