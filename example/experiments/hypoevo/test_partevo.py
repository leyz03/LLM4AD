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


def run_partevo(**kwargs):
    random.seed(0)
    np.random.seed(0)
    task = RoutingEvaluation(task='tsp', size=20, instances=4, seed=7, timeout=20)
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
