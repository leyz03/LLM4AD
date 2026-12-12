"""Offline checks that PartEvo niches receive offspring and cross-niche crossover runs."""
import ast
import os
import random
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.base import LLM
from llm4ad.method.partevo import PartEvo
from llm4ad.method.partevo.clustermanager import ClusterManager
from llm4ad.method.hypoevo.runtime import BudgetedLLM
from evaluation import RoutingEvaluation

EVOLUTION_OPERATORS = ('re', 'se', 'cn', 'lge')


class PartEvoFakeLLM(LLM):
    """Distinct TSP heuristics in PartEvo's tag format; plumbing only, never research evidence."""
    def __init__(self, template):
        super().__init__(do_auto_trim=False)
        self.template, self.count = template, 0
        self.rng = np.random.default_rng(0)
        self.lock = threading.Lock()

    def draw_sample(self, prompt='', *args, **kwargs):
        with self.lock:
            self.count += 1
            a, b = self.rng.uniform(-1, 1, size=2).round(3)
        tree = ast.parse(self.template)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        # Random weights give distinct scores, so score-based dedup does not collapse the population.
        fn.body = ast.parse(
            f'scores = distance_matrix[current_node, unvisited_nodes] + {a} * distance_matrix[unvisited_nodes, destination_node]'
            f' + {b} * np.mean(distance_matrix[unvisited_nodes], axis=1)\n'
            'return int(unvisited_nodes[np.argmin(scores)])').body
        # One reply satisfies the reflection, summary, and code parsers.
        return ('<reflection>Offline fixture.</reflection>\n<summary>Offline fixture.</summary>\n'
                f'<concept>Offline heuristic {self.count}.</concept>\n```python\n{ast.unparse(tree)}\n```')

    def close(self):
        pass


class Recorder:
    """Minimal profiler: PartEvo only advances its sample counter when a profiler is attached."""
    def __init__(self):
        self.funcs = []

    def record_parameters(self, *args, **kwargs):
        pass

    def register_function(self, func, program='', **kwargs):
        self.funcs.append(func)

    def finish(self):
        pass


def run_partevo(probe_every=None, **kwargs):
    random.seed(0)
    np.random.seed(0)
    task = RoutingEvaluation(task='tsp', size=20, instances=4, seed=7, timeout=20, probe_every=probe_every)
    recorder = Recorder()
    method = PartEvo(llm=PartEvoFakeLLM(task.template_program), evaluation=task, profiler=recorder,
                     max_sample_nums=48, max_generations=None, pop_size=8, partition_number=2, **kwargs)
    method.run()
    return method._pool, recorder.funcs


@pytest.mark.parametrize('operators', [None, EVOLUTION_OPERATORS])
def test_offspring_enter_niches_and_cn_gets_external_parent(operators):
    pool, funcs = run_partevo(**({'operators': operators} if operators else {}))
    assert pool.is_initialized
    assert {f.operator for f in funcs} >= set(EVOLUTION_OPERATORS)

    members = [ind for unit in pool.cluster_units.values() for ind in unit.population]
    evolved = [ind for ind in members if ind.function.operator in EVOLUTION_OPERATORS]
    assert evolved, 'niches still hold only the initial clustered programs'
    assert all(ind.cluster_id in pool.cluster_units for ind in evolved)

    cn = [f for f in funcs if f.operator == 'cn']
    assert all(len(f.parents) >= 2 for f in cn), 'cn ran without a helper from another niche'

    # Lineage feeds the evolution-tree viewer: parents precede children, evolved samples carry a niche.
    assert len({f.sample_num for f in funcs}) == len(funcs), 'parallel init samplers reused a sample id'
    assert all(p < f.sample_num for f in funcs for p in getattr(f, 'parents', []))
    assert all(f.niche is not None for f in funcs if f.operator in EVOLUTION_OPERATORS)


def test_niche_log_records_partition_and_offspring(tmp_path):
    import json
    run_partevo(niche_log_path=str(tmp_path / 'niches.jsonl'))
    events = [json.loads(l) for l in (tmp_path / 'niches.jsonl').read_text().splitlines()]
    init, offspring = events[0], events[1:]
    assert init['event'] == 'cluster_init' and len(init['labels']) == len(init['sample_nums'])
    sim = np.array(init['similarity'])
    assert np.allclose(sim, sim.T) and np.allclose(np.diag(sim), 1) and (sim[~np.eye(len(sim), dtype=bool)] < 1).any()
    assert offspring and all(e['event'] == 'offspring' for e in offspring)
    members = {c: set(n['members']) for c, n in init['niches'].items()}
    for e in offspring:
        # Each offspring is compared with exactly the members present when it arrived.
        assert {c: set(map(int, d)) for c, d in e['similarity'].items()} == members
        members = {c: set(n['members']) for c, n in e['niches'].items()}
        if e['outcome'] == 'entered':
            assert e['sample_num'] in members[str(e['from_niche'])]


class FailingLLM(LLM):
    def __init__(self):
        super().__init__(do_auto_trim=False)

    def draw_sample(self, prompt='', *args, **kwargs):
        raise ConnectionError('provider down')


def test_llm_interrupt_during_init_terminates(tmp_path):
    task = RoutingEvaluation(task='tsp', size=20, instances=4, seed=7, timeout=20)
    llm = BudgetedLLM(FailingLLM(), 150, tmp_path / 'trace.jsonl')
    method = PartEvo(llm=llm, evaluation=task, profiler=Recorder(), max_sample_nums=150,
                     max_generations=None, pop_size=8, partition_number=2)
    worker = threading.Thread(target=method.run, daemon=True)
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive(), 'PartEvo kept respawning init threads after BudgetExhausted'
    assert llm.stop_reason == 'api_error'


def test_unknown_operator_rejected():
    with pytest.raises(ValueError, match='cc'):
        ClusterManager(intra_operators=('re', 'se', 'cc', 'lge'))



CODES = ['def f(x):\n    return x + 1\n',
         'def f(x):\n    y = x * 2\n    for i in range(3):\n        y += i\n    return y\n',
         'def f(x):\n    if x > 0:\n        return x\n    return -x\n']


def test_codebleu_similarity_is_not_identity():
    # tree-sitter-python 0.23 made every calc_codebleu call raise, so the AST matrix silently became identity.
    from codebleu import calc_codebleu
    r = calc_codebleu([CODES[0]], [CODES[1]], lang='python', weights=(0.25, 0.25, 0.25, 0.25), tokenizer=None)
    assert 0 < 0.5 * r['syntax_match_score'] + 0.5 * r['dataflow_match_score'] < 1


def test_individual_feature_raises_when_codebleu_always_fails(monkeypatch):
    from llm4ad.base import TextFunctionProgramConverter
    from llm4ad.method.partevo import clustermanager
    from llm4ad.method.partevo.base import Evoind

    def broken(*args, **kwargs):
        raise TypeError('an integer is required')
    monkeypatch.setattr(clustermanager, 'codebleu_similarity', broken)
    pop = [Evoind(function=TextFunctionProgramConverter.text_to_function(c)) for c in CODES]
    with pytest.raises(RuntimeError, match='CodeBLEU failed on all 3 pairs'):
        clustermanager.individual_feature(pop, feature_type=('ast',))


def test_probe_tours_leave_scores_unchanged():
    plain = RoutingEvaluation(task='tsp', size=20, instances=4, seed=7)
    probed = RoutingEvaluation(task='tsp', size=20, instances=4, seed=7, probe_every=2)
    code = plain.baseline_program()
    a, b = plain.evaluate_program(code), probed.evaluate_program(code)
    assert a['score'] == b['score'] and 'probe_tours' not in a
    tours = b['probe_tours']
    assert len(tours) == 2 and all(t[0] == t[-1] == 0 and sorted(t[:-1]) == list(range(20)) for t in tours)


def test_tour_similarity_is_edge_jaccard():
    from types import SimpleNamespace
    from llm4ad.method.partevo.behaviour import tour_similarity
    a = SimpleNamespace(behaviour=[[0, 1, 2, 3, 0]])
    b = SimpleNamespace(behaviour=[[0, 3, 2, 1, 0]])  # same cycle reversed
    c = SimpleNamespace(behaviour=[[0, 2, 1, 3, 0]])  # shares edges 1-2 and 3-0 with a
    assert tour_similarity(a, b) == 1.0
    assert tour_similarity(a, c) == pytest.approx(2 / 6)
    with pytest.raises(ValueError, match='probe tours'):
        tour_similarity(a, SimpleNamespace(behaviour=None))


def test_tour_feature_clusters_on_behaviour_and_logs_it(tmp_path):
    import json
    pool, _ = run_partevo(probe_every=2, feature_used=('tour',), niche_log_path=str(tmp_path / 'niches.jsonl'))
    assert pool.is_initialized
    events = [json.loads(l) for l in (tmp_path / 'niches.jsonl').read_text().splitlines()]
    init = events[0]
    assert init['feature_type'] == ['tour']
    tour = np.array(init['tour_similarity'])
    assert np.allclose(tour, tour.T) and np.allclose(np.diag(tour), 1)
    offspring = [e for e in events if e['event'] == 'offspring']
    assert offspring and all(e['tour_similarity'] is not None for e in offspring)


def test_tour_feature_without_probe_fails_loudly():
    # Registration catches everything else; a niching failure must still stop the run.
    from llm4ad.method.partevo.clustermanager import NichingError
    with pytest.raises(NichingError, match='probe tours'):
        run_partevo(feature_used=('tour',))


def test_recluster_repartitions_members_and_keeps_niche_ids(tmp_path):
    import json
    pool, _ = run_partevo(probe_every=2, feature_used=('tour',), recluster_every=6,
                          niche_log_path=str(tmp_path / 'niches.jsonl'))
    events = [json.loads(l) for l in (tmp_path / 'niches.jsonl').read_text().splitlines()]
    reclusters = [e for e in events if e['event'] == 'recluster']
    assert reclusters, 'no recluster happened'
    for e in reclusters:
        before = {m for ms in e['before'].values() for m in ms}
        after = {m for n in e['niches'].values() for m in n['members']}
        # Every member is kept or reported as dropped by niche capacity; ids are the old niche ids.
        assert after | set(e['dropped']) == before and not after & set(e['dropped'])
        assert set(e['mapping'].values()) == set(map(int, e['before'])) == set(map(int, e['niches']))
        assert all(n['size'] <= 8 for n in e['niches'].values())
    # Offspring logged after a recluster are compared with the new membership.
    members = None
    for e in events:
        if e['event'] == 'offspring' and members is not None:
            assert {c: set(map(int, d)) for c, d in e['similarity'].items()} == members
        members = {c: set(n['members']) for c, n in e['niches'].items()}
    for c_id, unit in pool.cluster_units.items():
        assert all(ind.cluster_id == c_id for ind in unit.population)


def test_recluster_matches_niche_ids_by_overlap():
    """A partition that only renames clusters must keep every member in its niche."""
    from llm4ad.method.partevo import clustermanager as cm
    pool, _ = run_partevo(probe_every=2, feature_used=('tour',))
    before = {c: {ind.function.sample_num for ind in u.population} for c, u in pool.cluster_units.items()}
    owner = {n: c for c, ns in before.items() for n in ns}
    # Feature = one-hot of the current niche, so KMeans recovers it up to a label permutation.
    original = cm.individual_feature

    def niche_onehot(inds, **kwargs):
        for ind in inds:
            ind.set_feature(np.eye(len(before))[sorted(before).index(owner[ind.function.sample_num])] * 10)
    cm.individual_feature = niche_onehot
    try:
        pool.recluster()
    finally:
        cm.individual_feature = original
    after = {c: {ind.function.sample_num for ind in u.population} for c, u in pool.cluster_units.items()}
    assert after == before


def test_recluster_keeps_each_niche_operator_cycle():
    """recluster() must not restart the re/se/cn/lge cycle: restarting starved lge in the 2026-11-26 B2 run."""
    pool, _ = run_partevo(probe_every=2, feature_used=('tour',))
    ops = len(pool.intra_cluster_operators)
    import itertools
    for unit in pool.cluster_units.values():
        unit._intra_operators_iterator = itertools.cycle(pool.intra_cluster_operators)
        next(unit._intra_operators_iterator)  # one step into the cycle
    expected = {c: pool.intra_cluster_operators[1 % ops] for c in pool.cluster_units}
    pool.cluster_units[next(iter(pool.cluster_units))].cumulative_Non_improvement_count = 7
    stalled = next(iter(pool.cluster_units))
    pool.recluster()
    assert {c: next(u._intra_operators_iterator) for c, u in pool.cluster_units.items()} == expected
    assert pool.cluster_units[stalled].cumulative_Non_improvement_count == 7
