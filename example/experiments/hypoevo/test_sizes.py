"""Size classes in FrontierORTask (frontieror_task.py): each instance is small or large, the search score counts the
large ones (size_weights), and the prompt and HypoEvo's reports show every instance's size. Runs without the challenge's
starter: a toy problem in a minimal starter folder, with solve.py and the checker run as real subprocesses by the
interpreter running the tests."""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from frontieror_task import FrontierORTask, dimensions, size_class, weighted_mean
from llm4ad.method.hypoevo.constraints import BestKnown, failure_report, merge, profile

# The toolkit's __main__ block, reduced: read the instance, call solve, write the solution.
DATA_LOADER = '''

if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser()
    for flag in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(flag)
    args = parser.parse_args()
    with open(args.instance) as f:
        instance = json.load(f)
    with open(args.output, "w") as f:
        json.dump(solve(instance, int(args.time_limit)), f)
'''
# Toy problem: choose x_i >= w_i; minimize sum(x).
CHECKER = '''import argparse, json
parser = argparse.ArgumentParser()
for flag in ("--instance_path", "--solution_path", "--result_path"):
    parser.add_argument(flag)
a = parser.parse_args()
x, s = json.load(open(a.instance_path)), json.load(open(a.solution_path))
w = x["weights"]
ok = len(s.get("x", [])) == len(w) and all(v >= u for v, u in zip(s["x"], w))
json.dump({"feasible": ok, "violations": [] if ok else ["x_i < w_i"], "computed_objective_value": sum(s["x"]) if ok
           else None}, open(a.result_path, "w"))
'''
HEADER = 'def solve(instance: dict, time_limit_s: int) -> dict:\n'
EXACT = HEADER + '    w = instance["weights"]\n    return {"objective_value": sum(w), "x": list(w)}\n'
LOOSE = HEADER + '    w = [u + 1 for u in instance["weights"]]\n    return {"objective_value": sum(w), "x": w}\n'
# Gives up on instances with more than 10 items, as an exact model that runs out of time would.
SMALL_ONLY = HEADER + ('    w = instance["weights"]\n    if instance["dimensions"]["num_items"] > 10:\n'
                       '        return {}\n    return {"objective_value": sum(w), "x": list(w)}\n')
# Breaks on small instances only.
LARGE_ONLY = HEADER + ('    w = instance["weights"]\n    if len(w) <= 10:\n        raise RuntimeError("boom")\n'
                       '    return {"objective_value": sum(w), "x": list(w)}\n')


def toy(n):
    return {'name': f'toy {n}', 'dimensions': {'num_items': n}, 'seed': 7, 'weights': [i % 5 + 1 for i in range(n)]}


@pytest.fixture(scope='module')
def starter(tmp_path_factory):
    root = tmp_path_factory.mktemp('starter')
    problem = root / 'data/problems/toy'
    (problem / 'instances').mkdir(parents=True)
    (problem / 'checker').mkdir()
    (problem / 'problem.json').write_text(json.dumps({
        'objective': 'minimize', 'checker': 'checker/feasibility_check.py', 'description': 'Choose x_i >= w_i.',
        'instance_schema': '{"weights": "<list> w_i"}', 'solution_schema': '{"x": "<list> x_i"}'}))
    (problem / 'checker/feasibility_check.py').write_text(CHECKER)
    public = {'tiny_instance': 4, 'large_instance_1': 40}
    for name, n in public.items():
        (problem / f'instances/{name}.json').write_text(json.dumps(toy(n)))
    (problem / 'instances/index.json').write_text(json.dumps(
        [{'name': n, 'file': f'{n}.json', 'time_limit_s': 20} for n in public]))
    (root / 'data/image').mkdir(parents=True)
    (root / 'data/image/image.json').write_text(json.dumps({'python_version': '3.11', 'packages': []}))
    (root / 'toolkit/src/frontieror').mkdir(parents=True)
    (root / 'toolkit/src/frontieror/tools.py').write_text(f'DATA_LOADER = {DATA_LOADER!r}\n')
    (root / 'reference.json').write_text(json.dumps({'references': {n: sum(toy(k)['weights']) for n, k in public.items()}}))
    generated = root / 'generated'
    generated.mkdir()
    made = [('gen_000', 30, 'large', 'search'), ('gen_003', 6, 'small', 'search'), ('gen_001', 50, 'large', 'confirm')]
    for name, n, kind, split in made:
        (generated / f'{name}.json').write_text(json.dumps(toy(n)))
    (generated / 'index.json').write_text(json.dumps({'slug': 'toy', 'instances': [
        {'name': name, 'file': f'{name}.json', 'time_limit_s': 20, 'split': split, 'reference': sum(toy(n)['weights']),
         'kind': kind, 'label': f'{n} items'} for name, n, kind, split in made]}))
    (generated / 'solutions.json').write_text('{}')
    return root


def make(starter, **spec):
    return FrontierORTask('toy', {'kind': 'frontieror', 'starter': str(starter), 'python': sys.executable,
                                  'reference': str(starter / 'reference.json'), 'pin_cpus': False,
                                  'stage_local': False, **spec})


def test_size_classes_and_dimensions():
    assert size_class('tiny_instance') == 'small' and size_class('large_instance_2') == 'large'
    assert size_class('gen_003', 'small') == 'small' and size_class('gen_000', 'dense with bases') == 'large'
    assert size_class('tiny_instance', override={'tiny_instance': 'large'}) == 'large'
    with pytest.raises(ValueError):
        size_class('x', override={'x': 'medium'})
    # Shapes of the six problems: n at the top, num_* nested, identifiers left out.
    assert dimensions({'n': 200, 'alpha': 0.6, 'depot': 1}) == 'n=200'
    assert dimensions({'instance_id': 5, 'seed': 9, 'network': {'num_nodes': 50, 'num_arcs': 130},
                       'commodities': {'num_commodities': 500}}) == 'num_nodes=50, num_arcs=130, num_commodities=500'
    assert dimensions({'weights': [1, 2]}) == ''


def test_weighted_mean():
    assert weighted_mean({'a': 1.0, 'b': 0.5}, {'a': 0.0, 'b': 1.0}) == 0.5
    assert weighted_mean({'a': 1.0, 'b': 0.5}, None) == 0.75
    assert weighted_mean({'a': 1.0}, {'a': 0.0}) == 1.0  # only small instances: the plain mean


def test_the_search_score_counts_large_instances_and_small_ones_still_fail(starter):
    task = make(starter)
    assert task.sizes == {'tiny_instance': 'small', 'large_instance_1': 'large'}
    loose = task.evaluate_program(LOOSE)  # tiny: 10/14, large: 120/160
    runs = loose['instances']
    assert loose['score'] == pytest.approx(runs['large_instance_1']['score']) == pytest.approx(120 / 160)
    assert runs['tiny_instance']['size'] == 'small' and runs['large_instance_1']['dims'] == 'num_items=40'
    # Failing the large instance costs everything; failing the small one costs no score but is a failure.
    assert task.evaluate_program(SMALL_ONLY)['score'] == 0.0
    large_only = task.evaluate_program(LARGE_ONLY)
    assert large_only['score'] == 1.0 and large_only['instances']['tiny_instance']['status'] == 'crash'
    plain = make(starter, size_weights=None)
    assert plain.evaluate_program(LOOSE)['score'] == pytest.approx((10 / 14 + 120 / 160) / 2)
    assert plain.protocol_id != task.protocol_id
    # A subset of small instances alone falls back to the plain mean.
    assert task.evaluate_program(LOOSE, instances=['tiny_instance'])['score'] == pytest.approx(10 / 14)


def test_generated_instances_take_the_generators_size(starter):
    search = make(starter, generated=str(starter / 'generated'))
    assert search.sizes['gen_000'] == 'large' and search.sizes['gen_003'] == 'small'
    confirm = FrontierORTask('toy', {'kind': 'frontieror', 'starter': str(starter), 'python': sys.executable,
                                     'reference': str(starter / 'reference.json'), 'pin_cpus': False,
                                     'stage_local': False, 'generated': str(starter / 'generated')}, split='confirm')
    assert confirm.sizes == {'gen_001': 'large'}


def test_the_prompt_lists_sizes_and_asks_for_dispatch(starter):
    text = make(starter, generated=str(starter / 'generated')).task_description
    assert '- tiny_instance (small: num_items=4; 20 s)' in text and '- gen_000 (large: num_items=30; 20 s)' in text
    assert 'Only the large instances count in the score' in text
    assert 'Dispatch on size inside solve' in text and 'never from instance names' in text
    assert 'Only the large' not in make(starter, size_weights=None).task_description


def test_hypoevo_reports_show_sizes_and_repeats_keep_the_weights(starter):
    task = make(starter)
    first, again = task.evaluate_program(LARGE_ONLY), task.evaluate_program(LOOSE)
    report = failure_report(first)
    assert '- tiny_instance (small: num_items=4): crash' in report
    assert '- large_instance_1 (large: num_items=40): objective' in profile(again, BestKnown())
    merged = merge(again, task.evaluate_program(EXACT))
    assert merged['score'] == pytest.approx((120 / 160 + 1.0) / 2)  # large only, the mean of two evaluations


def test_bad_weights_are_refused(starter):
    with pytest.raises(ValueError):
        make(starter, size_weights={'small': -1})
    with pytest.raises(ValueError):
        make(starter, size_weights={'medium': 1})


def test_the_size_section_can_be_left_out(starter):
    old = make(starter, size_weights=None, size_prompt=False).task_description
    assert 'Dispatch on size' not in old and 'tiny_instance (small' not in old
    assert old.rstrip().endswith('calls solve and writes its result.')


def test_the_size_report_counts_failures_by_size(tmp_path):
    from frontieror_size_report import from_check, from_runs, summarize
    rows = [{'instance': 'b0_003', 'kind': 'small', 'program': 'A', 'status': 'ok', 'score': 1.0},
            {'instance': 'b0_000', 'kind': 'sparse', 'program': 'A', 'status': 'timeout', 'score': 0.0},
            {'instance': 'b0_001', 'kind': 'dense', 'program': 'A', 'status': 'ok', 'score': 0.8},
            {'instance': 'b0_000', 'kind': 'sparse', 'program': 'B', 'status': 'ok', 'score': 0.9}]
    (tmp_path / 'report.json').write_text(json.dumps({'rows': rows}))
    summary = summarize(from_check(tmp_path / 'report.json'))
    assert summary['A']['large'] == {'instances': 2, 'failures': 1, 'mean': 0.4}
    assert summary['A']['small']['failures'] == 0 and summary['B'] == {'large': {'instances': 1, 'failures': 0, 'mean': 0.9}}
    run = tmp_path / 'runs/hoffman1993/hypoevo_hard/2024'
    run.mkdir(parents=True)
    (run / 'result.json').write_text(json.dumps({'held_out': False, 'test': {'instances': {
        'tiny_instance': {'status': 'ok', 'score': 1.0}, 'gen_000': {'status': 'crash', 'score': 0.0, 'size': 'large'}}}}))
    rows, notes = from_runs([str(tmp_path / 'runs/*/*/*')])
    assert summarize(rows)[str(run)]['large']['failures'] == 1 and notes == [str(run)]
