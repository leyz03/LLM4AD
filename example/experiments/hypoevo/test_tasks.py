"""Any LLM4AD task through tasks.TaskAdapter: data splits, per-instance scores, the interface gate, time limits."""
import __future__
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.base import SecureEvaluator
from llm4ad.method.hypoevo.hypoevo import validate_program
from llm4ad.task.optimization.jssp_construct.template import template_program as JSSP_TEMPLATE
from llm4ad.task.optimization.tsp_construct.evaluation import TSPEvaluation
from evaluation import RoutingEvaluation
from tasks import TaskAdapter, data_digest
from example_task_wsct import WSCTEvaluation

TSP = {'evaluation': 'llm4ad.task.optimization.tsp_construct.evaluation:TSPEvaluation',
       'kwargs': {'n_instance': 4, 'problem_size': 20}}
WSCT = {'evaluation': 'example_task_wsct.py:WSCTEvaluation', 'kwargs': {'n_instance': 4, 'n_jobs': 20}}
SMITH = '''import numpy as np

def priority(processing_time: float, weight: float) -> float:
    return weight / processing_time
'''


class SummingTask(WSCTEvaluation):
    """Scores the sum over instances, not the mean: per-instance scores would misstate it."""

    def evaluate_program(self, program_str, callable_func, **kwargs):
        return len(self._datasets) * super().evaluate_program(program_str, callable_func)


def test_search_split_is_the_upstream_data_and_test_split_is_disjoint():
    search, test = TaskAdapter('tsp', TSP, 'search'), TaskAdapter('tsp', TSP, 'test')
    assert search.digest == data_digest(TSPEvaluation(**TSP['kwargs']))
    assert test.digest != search.digest
    assert test.digest == TaskAdapter('tsp', TSP, 'test').digest  # the shifted seed is still a fixed seed
    assert search.protocol_id != test.protocol_id


def test_a_task_that_sets_no_seed_needs_its_own_test_arguments():
    spec = {'evaluation': 'llm4ad.task.optimization.admissible_set.evaluation:ASPEvaluation'}
    TaskAdapter('as', spec, 'search')
    with pytest.raises(ValueError, match='sets no seed'):
        TaskAdapter('as', spec, 'test')


def test_per_instance_scores_average_to_the_task_score():
    task = TaskAdapter('tsp', TSP, 'search')
    assert task.decomposition == 'per_instance'
    result = task.evaluate_program(task.baseline_program())
    assert len(result['instance_scores']) == 4
    assert all(k.startswith(task.protocol_id) for k in result['instance_scores'])
    whole = task.inner.evaluate_program(task.baseline_program(), task.compile(task.baseline_program()))
    assert result['score'] == pytest.approx(whole)
    assert task.inner.n_instance == 4 and len(task.inner._datasets) == 4  # restored after splitting


def test_a_task_whose_score_is_not_the_mean_keeps_its_scalar_score():
    task = TaskAdapter('sum', {**WSCT, 'evaluation': 'test_tasks.py:SummingTask'}, 'search')
    assert task.decomposition.startswith('scalar: mean of per-instance scores')
    result = task.evaluate_program(SMITH)
    assert result['instance_scores'] == {} and result['score'] == pytest.approx(0)


def test_a_task_file_outside_llm4ad_runs_in_spawned_evaluation():
    task = TaskAdapter('wsct', WSCT, 'search')
    evaluator = SecureEvaluator(task)
    base, smith = evaluator.evaluate_program(task.baseline_program()), evaluator.evaluate_program(SMITH)
    assert base['score'] < smith['score'] == pytest.approx(0)
    assert len(smith['instance_scores']) == 4


def test_the_task_time_limit_bounds_the_candidate_run():
    task = TaskAdapter('wsct', {**WSCT, 'timeout': 1}, 'search')
    stuck = SMITH.replace('    return weight', '    while True:\n        pass\n    return weight')
    started = time.monotonic()
    result = task.evaluate_program(stuck)
    assert result['score'] is None and 'time limit' in result['error']
    assert time.monotonic() - started < 5
    assert task.timeout_seconds > task.run_seconds  # process start-up is not charged to the candidate


def test_candidate_gets_the_template_preface_back_and_may_not_add_its_own():
    body = ('def determine_next_operation(current_status: CurrentStatus, feasible_operations: '
            'Sequence[Operation]) -> Operation:\n    return min(feasible_operations, key=lambda op: op[2])\n')
    code = validate_program(body, JSSP_TEMPLATE)
    assert 'Operation: TypeAlias' in code and 'from typing import' in code
    # Evaluators compile with postponed annotations (upstream's CurrentStatus is never defined); the aliases are.
    namespace = {}
    exec(compile(code, '<candidate>', 'exec', flags=__future__.annotations.compiler_flag), namespace)
    assert 'Operation' in namespace
    with pytest.raises(ValueError, match='top level'):
        validate_program('LIMIT = 3\n' + body, JSSP_TEMPLATE)


def test_routing_templates_keep_the_strict_gate():
    template = RoutingEvaluation(task='tsp', size=10, instances=2, seed=3).template_program
    code = ('import numpy as np\ndef select_next_node(current_node: int, destination_node: int, '
            'unvisited_nodes: np.ndarray, distance_matrix: np.ndarray) -> int:\n'
            '    return int(unvisited_nodes[0])\n')
    assert validate_program(code, template) == validate_program(code, template)
    with pytest.raises(ValueError, match='unsupported import'):
        validate_program('import sys\n' + code, template)
    with pytest.raises(ValueError, match='top level'):
        validate_program('X = 1\n' + code, template)
    validate_program('from typing import List\n' + code, template)  # annotation-only module, as EoH drops it


def test_annotations_follow_the_template_but_argument_names_may_not_change():
    template = RoutingEvaluation(task='tsp', size=10, instances=2, seed=3).template_program
    body = '    return int(unvisited_nodes[0])\n'
    loose = validate_program('def select_next_node(current_node, destination_node, unvisited_nodes: list, '
                             'distance_matrix):\n' + body, template)
    assert 'unvisited_nodes: np.ndarray' in loose and '-> int' in loose
    with pytest.raises(ValueError, match='signature changed'):
        validate_program('def select_next_node(current, destination_node, unvisited_nodes, distance_matrix):\n'
                         + body, template)


def test_negate_score_turns_a_task_that_points_the_wrong_way():
    spec = {'evaluation': 'llm4ad.task.optimization.knapsack_construct.evaluation:KnapsackEvaluation',
            'kwargs': {'n_instance': 3}}
    plain, fixed = TaskAdapter('k', spec, 'search'), TaskAdapter('k', {**spec, 'negate_score': True}, 'search')
    base = plain.baseline_program()
    assert plain.evaluate_program(base)['score'] < 0 < fixed.evaluate_program(base)['score']  # packed value
    assert fixed.evaluate_program(base)['score'] == pytest.approx(-plain.evaluate_program(base)['score'])
    assert fixed.decomposition == 'per_instance' and fixed.protocol_id != plain.protocol_id
