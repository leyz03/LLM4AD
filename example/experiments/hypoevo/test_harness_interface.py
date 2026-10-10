"""Harness interface fixes: CVRP capacity annotation, dropped top-level imports, stated allowlist."""
import ast
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.base import SampleTrimmer, TextFunctionProgramConverter
from llm4ad.method.hypoevo import prompt as hypoevo_prompt
from llm4ad.method.hypoevo.hypoevo import ALLOWED_MODULES, validate_program
from evaluation import RoutingEvaluation, fix_cvrp_template

TSP_SIGNATURE = ('def select_next_node(current_node: int, destination_node: int, '
                 'unvisited_nodes: np.ndarray, distance_matrix: np.ndarray) -> int:')


def small(task):
    return RoutingEvaluation(task=task, size=10, instances=2, seed=3, timeout=20)


def program_from_reply(reply, task):
    """The EoH/PartEvo sampler path: trim the preface, splice the body into the template."""
    func = SampleTrimmer.sample_to_function(SampleTrimmer.trim_preface_of_function(reply), task.template_program)
    return str(TextFunctionProgramConverter.function_to_program(func, task.template_program))


def entry(program):
    return next(n for n in ast.parse(program).body if isinstance(n, ast.FunctionDef))


def test_used_top_level_imports_survive_trimming():
    task = small('tsp')
    reply = f'''Improved heuristic:

```python
import math
from collections import deque
import numpy as np

{TSP_SIGNATURE}
    """Nearest neighbour with a tiny index tie-break."""
    queue = deque(unvisited_nodes)
    return int(min(queue, key=lambda n: distance_matrix[current_node, n] + 1e-9 * math.sqrt(n)))
```
'''
    program = program_from_reply(reply, task)
    assert task.evaluate_program(program)['score'] is not None
    fn = entry(program)
    # The hoisted imports sit after the docstring slot, so the template docstring is restored.
    assert ast.get_docstring(fn) == ast.get_docstring(entry(task.template_program))
    assert {a.name for n in fn.body if isinstance(n, ast.ImportFrom) for a in n.names} == {'deque'}


def test_unused_or_prose_imports_are_still_dropped():
    task = small('tsp')
    reply = f'''from the analysis above, nearest neighbour is strong.
import scipy
import math
{TSP_SIGNATURE}
    return int(min(unvisited_nodes, key=lambda n: math.fabs(distance_matrix[current_node, n])))
'''
    program = program_from_reply(reply, task)
    assert 'scipy' not in program
    assert task.evaluate_program(program)['score'] is not None


SCIPY_WITH_FALLBACK = f'''from scipy.spatial.distance import euclidean
{TSP_SIGNATURE}
    try:
        return int(min(unvisited_nodes, key=lambda n: euclidean([current_node], [n])))
    except Exception:
        return int(unvisited_nodes[np.argmin(distance_matrix[current_node, unvisited_nodes])])
'''


def test_disallowed_import_is_not_hoisted_so_programs_that_ran_still_run():
    # Replays of logged PartEvo replies found 42 such programs: the NameError was swallowed
    # and the fallback ran. Hoisting scipy would have made the allowlist reject them.
    task = small('tsp')
    program = program_from_reply(SCIPY_WITH_FALLBACK, task)
    assert 'scipy' not in program
    assert task.evaluate_program(program)['score'] is not None


def test_generic_trimmer_hoists_any_used_import(monkeypatch):
    monkeypatch.setattr(SampleTrimmer, 'hoistable_modules', None)  # LLM4AD default, no allowlist
    assert 'from scipy.spatial.distance import euclidean' in SampleTrimmer.trim_preface_of_function(SCIPY_WITH_FALLBACK)


def test_cvrp_template_declares_scalar_capacity():
    task = small('cvrp')
    args = {a.arg: ast.unparse(a.annotation) for a in entry(task.template_program).args.args}
    assert args['rest_capacity'] == 'int'
    assert 'scalar' in task.template_program
    validate_program(task.template_program, task.template_program)
    # The upstream body compares demand <= rest_capacity, which a scalar satisfies.
    assert task.evaluate_program(task.template_program)['score'] is not None
    assert 'rest_capacity: np.ndarray' not in small('tsp').template_program + task.template_program


def test_cvrp_template_fix_fails_loudly_if_upstream_changes():
    with pytest.raises(ValueError, match='upstream CVRP template changed'):
        fix_cvrp_template('def select_next_node(rest_capacity: float): pass')


@pytest.mark.parametrize('task', ['tsp', 'cvrp'])
def test_allowlist_is_stated_to_every_method(task):
    description = small(task).task_description
    assert ', '.join(ALLOWED_MODULES) in description
    assert 'inside the function body' in description
    # HypoEvo's own prompt repeats the list; keep the two from drifting apart.
    assert ', '.join(ALLOWED_MODULES) in Path(hypoevo_prompt.__file__).read_text()


@pytest.mark.parametrize('module,ok', [*((m, True) for m in ALLOWED_MODULES), ('scipy', False), ('sys', False)])
def test_validate_program_enforces_the_stated_allowlist(module, ok):
    template = small('tsp').template_program
    code = f'import numpy as np\n{TSP_SIGNATURE}\n    import {module}\n    return int(unvisited_nodes[0])\n'
    if ok:
        validate_program(code, template)
    else:
        with pytest.raises(ValueError, match='unsupported import'):
            validate_program(code, template)
