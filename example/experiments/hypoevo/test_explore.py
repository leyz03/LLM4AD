"""Offline checks for behaviour dedup and explore steps (docs/hypoevo-exploration/CHANGES.md C6-C7)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.method.hypoevo import HypoEvo
from llm4ad.method.hypoevo.hypoevo import validate_program
from llm4ad.method.hypoevo.explore import ExploreTrigger, distant_parents, explore_parents, gap_parents
from llm4ad.method.hypoevo.population import Candidate, NichePopulation
from evaluation import RoutingEvaluation
from run_experiment import FakeLLM, VARIANTS
from test_hypoevo import outcome, with_body


def member(i, values, concept=''):
    return Candidate(i, f'code {i}', concept or f'concept {i}', outcome(values))


@pytest.mark.parametrize('dedup,kept', [('code', 3), ('behaviour', 2)])
def test_behaviour_dedup_keeps_one_member_per_behaviour(dedup, kept):
    pop = NichePopulation(capacity=8, partitions=1, dedup=dedup)
    assert pop.register(member(1, [-5, -6]))
    assert pop.register(member(2, [-4, -7]))  # same mean as #1, different behaviour: kept in both modes
    clone = member(3, [-5, -6])  # different code, same per-instance scores as #1
    assert (pop.find_duplicate(clone) is not None) == (dedup == 'behaviour')
    assert pop.register(clone) == (dedup == 'code')
    assert len(pop.members) == kept and pop.members[0].id == 1  # the earlier program stays


def test_behaviour_dedup_falls_back_to_the_scalar_score():
    pop = NichePopulation(capacity=4, partitions=1, dedup='behaviour')
    pop.register(Candidate(1, 'a', 'a', {'score': -5.0}))
    assert not pop.register(Candidate(2, 'b', 'b', {'score': -5.0}))
    assert pop.register(Candidate(3, 'c', 'c', {'score': -5.5}))


def test_same_code_rule_is_unchanged_under_behaviour_dedup():
    pop = NichePopulation(capacity=4, partitions=1, dedup='behaviour')
    pop.register(Candidate(1, 'same', 'a', outcome([-5, -6])))
    assert pop.register(Candidate(2, 'same', 'a', outcome([-4, -6])))  # a nondeterministic rerun that scored better
    assert [x.id for x in pop.members] == [2]


def test_unknown_dedup_or_explore_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        NichePopulation(dedup='score')
    evaluator = RoutingEvaluation('tsp', size=5, instances=1)
    with pytest.raises(ValueError):
        HypoEvo(FakeLLM(evaluator), evaluator, tmp_path, explore='random')


def test_trigger_rules():
    t = ExploreTrigger()
    assert t.decide(0) is None
    for flag in (False, False, True, True, True):
        t.record(False, flag)
    assert t.decide(0) is None  # window of 6 not full yet
    t.record(False, False)
    assert t.decide(0) is None  # 3 of the last 6 neutral
    t.record(False, True)
    assert t.decide(0) == 'neutral'  # 4 of the last 6
    t.record(True, True)
    assert t.decide(99) is None  # cooldown after an explore step
    for _ in range(3):
        t.record(False, None)  # invalid children leave the window alone
    assert t.decide(0) == 'neutral'
    t = ExploreTrigger()
    for _ in range(4):
        t.record(False, False)
    assert t.decide(14) is None and t.decide(15) == 'stall'
    t = ExploreTrigger()
    for _ in range(12):
        t.record(False, False)
    assert t.decide(0) == 'forced'


def test_trigger_never_exceeds_the_share_cap():
    t = ExploreTrigger(cooldown=0)
    for _ in range(50):
        explored = t.decide(100) is not None
        t.record(explored, True)
        assert t.explores <= 0.4 * t.steps
    assert t.explores >= 19


def test_gap_parent_is_the_member_strongest_where_the_best_is_weakest():
    best = member(1, [-10, -10, -10, -10])
    weak_here = member(2, [-11, -11, -11, -8])  # beats the best on instance 3 only
    other = member(3, [-10.5, -10.5, -12, -12])
    parents, text = gap_parents([best, weak_here, other], best)
    assert [p.id for p in parents] == [1, 2]
    assert 'instance 3: -10 / -8 / -8' in text


def test_distant_pair_ignores_members_below_the_median():
    a = member(1, [-10, -12])
    b = member(2, [-12, -10])  # same mean as a, opposite profile
    c = member(3, [-10.5, -11.5])
    junk = member(4, [-50, -50])
    parents, text = distant_parents([a, b, c, junk])
    assert {p.id for p in parents} == {1, 2}
    assert text.startswith('Mean range-scaled per-instance difference between parents 0 and 1: 1.000')


def test_two_member_forms_fall_back_with_one_member():
    best = member(1, [-10, -10])
    form, parents, extra = explore_parents('gap', [best], best, [])
    assert form == 'assumption' and parents == [best]
    assert [t for t, _ in extra][0].startswith('POPULATION OVERVIEW')


class ScriptedRun:
    """HypoEvo on a tiny TSP whose evaluator scores seeds from a table and every LLM child as a Best Fit clone."""

    def __init__(self, tmp_path, **options):
        self.evaluator = RoutingEvaluation('tsp', size=5, instances=1)
        bodies = ['return int(unvisited_nodes[0])', 'return int(unvisited_nodes[-1])',
                  'return int(unvisited_nodes[len(unvisited_nodes) // 2])']
        self.seeds = [(f'seed {i}', with_body(self.evaluator, b)) for i, b in enumerate(bodies)]
        codes = [validate_program(c, self.evaluator.template_program) for _, c in self.seeds]  # as registered
        table = dict(zip(codes, [[-5, -6], [-5, -6], [-7, -5]]))
        self.method = HypoEvo(FakeLLM(self.evaluator), self.evaluator, tmp_path, partitions=1,
                              initial_programs=self.seeds, **options)
        self.method.evaluator.evaluate_program = lambda code: outcome(table.get(code, [-5, -6]))
        self.tmp_path = tmp_path

    def run(self):
        self.method.run()
        rows = [json.loads(line) for line in (self.tmp_path / 'candidates.jsonl').read_text().splitlines()]
        trace = [json.loads(line) for line in (self.tmp_path / 'llm_trace.jsonl').read_text().splitlines()]
        return rows, trace


def test_dedup_keeps_seed_clones_out_and_logs_the_duplicate(tmp_path):
    rows, _ = ScriptedRun(tmp_path, max_calls=6, dedup='behaviour').run()
    seeds = [r for r in rows if r['operator'] == 'seed']
    assert [r['retained'] for r in seeds] == [True, False, True]
    children = [r for r in rows if r['operator'] != 'seed' and r['result']['score'] is not None]
    assert children and all(r['duplicate_of'] == 1 and not r['retained'] for r in children)
    assert all(r['neutral'] == (r['parent_ids'][0] == 1) for r in children)


def test_explore_steps_replace_scheduled_operators_on_a_plateau(tmp_path):
    rows, trace = ScriptedRun(tmp_path, max_calls=60, dedup='behaviour', explore='diverse').run()
    children = [r for r in rows if r['operator'] != 'seed']
    explored = [r for r in children if r['operator'] == 'explore']
    assert explored and len(explored) <= 0.4 * len(children)
    assert {r['explore_form'] for r in explored} <= {'assumption', 'gap', 'distant'}
    assert all(r['explore_reason'] in ('neutral', 'stall', 'forced') for r in explored)
    assert all(r['calls'] - r['calls_before'] == 1 for r in explored)  # one LLM call per explore step
    gaps = [i for i, r in enumerate(children) if r['operator'] == 'explore']
    assert all(b - a > 3 for a, b in zip(gaps, gaps[1:]))  # cooldown: at least 3 other steps in between
    prompts = [r['messages'][-1]['content'] for r in trace]
    assert sum('EXPLORE.' in p for p in prompts) == len(explored)
    gap_rows = [r for r in explored if r['explore_form'] == 'gap']
    assert all(sorted(r['parent_ids']) == [1, 3] for r in gap_rows)


def test_single_form_and_default_runs(tmp_path):
    rows, _ = ScriptedRun(tmp_path / 'single', max_calls=40, explore='single').run()
    assert {r['explore_form'] for r in rows if r['operator'] == 'explore'} == {'different'}
    rows, trace = ScriptedRun(tmp_path / 'default', max_calls=20).run()
    assert not any(r['operator'] == 'explore' for r in rows)
    assert not any('EXPLORE.' in m['content'] for r in trace for m in r['messages'])


def test_e2_variants():
    assert VARIANTS['hypoevo_dedup'] == {'dedup': 'behaviour'}
    assert VARIANTS['hypoevo_x'] == {'explore': 'diverse'}
    assert VARIANTS['hypoevo_dedup_x'] == {'dedup': 'behaviour', 'explore': 'diverse'}
    assert VARIANTS['hypoevo_dedup_x0'] == {'dedup': 'behaviour', 'explore': 'single'}
