"""FrontierOR problems through frontieror_task.FrontierORTask (docs/frontieror/README.md, T1-T4): the sandbox-like run,
the checker, the challenge's score, the interface gate, and the EoH/PartEvo reply path. Needs the starter with
`frontieror init` done (data/ and .envs/); skipped otherwise."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.base import SampleTrimmer
from llm4ad.method.hypoevo.hypoevo import gate
from llm4ad.method.hypoevo.memory import paired_evidence
from frontieror_task import DEFAULT_STARTER, FrontierORTask, instance_score

STARTER = Path(os.environ.get('FRONTIEROR_STARTER') or DEFAULT_STARTER)
pytestmark = pytest.mark.skipif(not (STARTER / 'data/problems/fischetti1998/problem.json').is_file()
                                or not list(STARTER.glob('.envs/*/venv/bin/python')),
                                reason='FrontierOR starter not initialised')
SPEC = {'kind': 'frontieror', 'reference': 'frontieror/references/fischetti1998.json', 'time_scale': 0.05}
GREEDY = (HERE / 'frontieror/fixtures/fischetti1998_greedy.py').read_text()
HEADER = 'def solve(instance: dict, time_limit_s: int) -> dict:\n'


@pytest.fixture(scope='module')
def task():
    return FrontierORTask('fischetti1998', SPEC)


def test_score_formula():
    assert instance_score(90, 100, 'minimize') == 100 / 90
    assert instance_score(90, 100, 'maximize') == 0.9
    assert instance_score(-90, -100, 'minimize') == 0.9
    assert instance_score(-90, -100, 'maximize') == 100 / 90
    assert instance_score(10, 100, 'minimize') == 2.0  # capped
    assert instance_score(-1, 0, 'minimize') == 2.0 and instance_score(1, 0, 'minimize') == 0.0
    assert instance_score(0, 0, 'maximize') == 1.0
    assert instance_score(None, 100, 'minimize') == 0.0


def test_task_reads_the_problem(task):
    assert task.direction == 'maximize' and [n for n, _, _ in task.instances] == ['large_instance_1', 'tiny_instance']
    assert all(t == 3 for _, _, t in task.instances)  # 60 s x 0.05
    assert 'Instance schema' in task.task_description and 'ortools' in task.task_description
    assert task.timeout_seconds > sum(t for _, _, t in task.instances)
    other = FrontierORTask('fischetti1998', {**SPEC, 'search': {'instances': ['tiny_instance']}})
    assert other.protocol_id != task.protocol_id


def test_feasible_program_scores_ratio_to_reference(task):
    result = task.evaluate_program(GREEDY)
    assert result['feasible_instances'] == 2 and 'error' not in result
    for name, run in result['instances'].items():
        assert run['status'] == 'ok' and run['score'] == run['objective'] / run['reference']
        assert result['instance_scores'][f'{task.protocol_id}:{name}'] == run['score']
    assert result['score'] == pytest.approx(sum(r['score'] for r in result['instances'].values()) / 2)


def test_failures_score_zero_but_stay_valid(task):
    cases = {
        'invalid_format': task.template_program,
        'crash': HEADER + '    raise RuntimeError("boom")\n',
        'timeout': HEADER + '    import time\n    time.sleep(30)\n',
        # The checker recomputes the objective and rejects a solution that misreports it.
        'infeasible': GREEDY.replace("'objective_value': float(", "'objective_value': 2 * float("),
    }
    for status, code in cases.items():
        result = task.evaluate_program(code)
        assert result['score'] == 0.0 and result['feasible_instances'] == 0, status
        assert {r['status'] for r in result['instances'].values()} == {status}, status
    crash = task.evaluate_program(cases['crash'])['instances']['tiny_instance']['message']
    assert 'boom' in crash and str(Path(os.environ.get('TMPDIR', '/tmp'))) not in crash  # shown as /work


def test_gate(task):
    nested = HEADER + '    import heapq\n    from ortools.sat.python import cp_model\n\n    def helper():\n' \
                      '        return cp_model\n    return {}\n'
    assert 'cp_model' in gate(task, nested)
    rejected = {
        'top-level helper': 'def helper():\n    return 1\n\n' + HEADER + '    return {}\n',
        'top-level class': 'class A:\n    pass\n\n' + HEADER + '    return {}\n',
        'module outside the image': HEADER + '    import os\n    return {}\n',
        'signature': 'def solve(instance: dict) -> dict:\n    return {}\n',
        'file access': HEADER + '    open("x")\n    return {}\n',
    }
    for label, code in rejected.items():
        with pytest.raises(ValueError):
            gate(task, code)
        assert task.evaluate_program(code)['score'] is None, label


def test_eoh_reply_path(task, monkeypatch):
    """EoH and PartEvo keep the first def's body: a reply with helpers nested in solve and imports above it runs."""
    monkeypatch.setattr(SampleTrimmer, 'hoistable_modules', frozenset(task.allowed_modules))
    body = GREEDY.split('"""', 2)[2]  # the fixture without its docstring
    reply = '{Greedy tour.}\n```python\nimport math\n\n' + HEADER + '    unused = math.pi\n' + body + '```'
    program = str(SampleTrimmer.sample_to_program(SampleTrimmer.trim_preface_of_function(reply),
                                                  task.template_program))
    assert 'import math' in program  # hoisted into the body
    assert task.evaluate_program(program)['feasible_instances'] == 2
    # A helper above solve is taken for solve's body: the documented failure the description warns about.
    helper_first = '```python\ndef helper(x):\n    return x\n\n' + HEADER + '    return {}\n```'
    program = str(SampleTrimmer.sample_to_program(SampleTrimmer.trim_preface_of_function(helper_first),
                                                  task.template_program))
    assert task.evaluate_program(program)['feasible_instances'] == 0


def test_experience_gate_compares_against_a_zero_parent(task):
    zero = task.evaluate_program(task.template_program)
    greedy = task.evaluate_program(GREEDY)
    evidence = paired_evidence(zero, greedy, relative_gain=task.relative_gain)
    assert evidence['status'] == 'improved' and evidence['rel_effect'] > 0.5 and 'p_value' in evidence


def test_scalar_mode_for_eoh(task):
    import copy
    scalar = copy.copy(task)
    scalar.detailed = False
    assert scalar.evaluate_program(GREEDY) == pytest.approx(task.evaluate_program(GREEDY)['score'])
    assert scalar.evaluate_program('def helper():\n    return 1\n') is None


def test_runs_are_pinned_to_two_free_cores(task):
    import threading
    from frontieror_task import cpu_slot
    name, path, limit = task.instances[1]
    probe = HEADER + '    import os\n    raise RuntimeError("AFFINITY=" + str(len(os.sched_getaffinity(0))))\n'
    run = task.run_instance(probe, name, path, limit)
    assert run['status'] == 'crash' and 'AFFINITY=2' in run['message'] and len(run['cpus']) == 2
    held, ready, release = [], threading.Barrier(2), threading.Event()

    def hold():
        with cpu_slot() as cpus:
            held.append(tuple(cpus))
            ready.wait(timeout=10)
            release.wait(timeout=10)

    threads = [threading.Thread(target=hold) for _ in range(2)]
    for t in threads:
        t.start()
    for _ in range(100):
        if len(held) == 2:
            break
        __import__('time').sleep(0.05)
    release.set()
    for t in threads:
        t.join()
    assert len(held) == 2 and not set(held[0]) & set(held[1])


def test_instances_run_at_once_on_disjoint_cores(task, monkeypatch):
    """By default every instance of a program runs at once, each on its own 2 cores; instance_jobs 1 is serial."""
    import frontieror_task
    if len(os.sched_getaffinity(0)) < 4:
        pytest.skip('needs 4 cores')
    spans, real_run = [], frontieror_task.run

    def timed_run(command, *args, **kwargs):
        started = time.monotonic()
        try:
            return real_run(command, *args, **kwargs)
        finally:
            if 'solve.py' in command:
                spans.append((started, time.monotonic()))

    monkeypatch.setattr(frontieror_task, 'run', timed_run)
    sleeper = HEADER + '    import time\n    time.sleep(1)\n    raise RuntimeError("done")\n'
    serial = FrontierORTask('fischetti1998', {**SPEC, 'instance_jobs': 1})
    assert task.instance_jobs == 2 and serial.protocol_id == task.protocol_id
    for evaluator, overlap in ((task, True), (serial, False)):
        spans.clear()
        runs = evaluator.evaluate_program(sleeper)['instances']
        assert list(runs) == [n for n, _, _ in task.instances]
        (_, first_end), (second_start, _) = sorted(spans)
        assert (second_start < first_end) == overlap
        if overlap:
            cpus = [set(r['cpus']) for r in runs.values()]
            assert all(len(c) == 2 for c in cpus) and not cpus[0] & cpus[1]
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError):
            FrontierORTask('fischetti1998', {**SPEC, 'instance_jobs': bad})


def test_memory_over_the_limit_is_a_crash():
    small = FrontierORTask('fischetti1998', {**SPEC, 'memory_mb': 200, 'time_scale': 0.2})
    name, path, limit = small.instances[1]
    # Held for 0.5 s: memory is sampled every 50 ms, and a peak right before exit was missed in 1 of 20 runs.
    run = small.run_instance(HEADER + '    import time\n    import numpy as np\n    a = np.ones(40_000_000)\n'
                             '    time.sleep(0.5)\n    return {}\n', name, path, limit)
    assert run['status'] == 'crash' and 'peak memory' in run['message'] and run['peak_mb'] > 200
    assert small.run_instance(GREEDY, name, path, limit)['peak_mb'] < 200  # the harness's own memory is not counted


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def draw_sample(self, prompt='', *args, **kwargs):
        self.seen.append(kwargs['messages'])
        return self.replies.pop(0)

    def close(self):
        pass


def test_seed_loop_sends_failures_back(task, tmp_path, monkeypatch):
    from llm4ad.method.hypoevo.runtime import BudgetedLLM
    from frontieror_seeds import make_seeds
    monkeypatch.setattr(SampleTrimmer, 'hoistable_modules', frozenset(task.allowed_modules))
    block = lambda code: f'<concept>Greedy tour.</concept>\n```python\n{code}```'
    replies = [block('def helper():\n    return 1\n\n' + HEADER + '    return {}\n'),  # rejected by the gate
               block(HEADER + '    raise RuntimeError("boom")\n'),  # crashes on both instances
               block(GREEDY)]  # feasible on both
    scripted = ScriptedLLM(replies)
    seeds = make_seeds(task, BudgetedLLM(scripted, 3, tmp_path / 'trace.jsonl'), size=2, repairs=3,
                       log_path=tmp_path / 'attempts.jsonl')
    assert len(seeds) == 1 and seeds[0]['attempts'] == 3 and seeds[0]['result']['feasible_instances'] == 2
    gate_feedback, crash_feedback = scripted.seen[1][-1]['content'], scripted.seen[2][-1]['content']
    assert 'rejected before it ran' in gate_feedback and 'inside the body of solve' in gate_feedback
    assert 'crash' in crash_feedback and 'boom' in crash_feedback and 'tiny_instance' in crash_feedback
    assert len((tmp_path / 'attempts.jsonl').read_text().splitlines()) == 3


def test_finalize_collects_distinct_programs(tmp_path):
    from frontieror_finalize import candidates, from_fake_llm
    run = tmp_path / 'out' / 'fischetti1998' / 'eoh' / '2024'
    run.mkdir(parents=True)
    rows = [{'id': 1, 'code': 'A', 'score': 0.5}, {'id': 2, 'code': 'B', 'score': None},
            {'id': 3, 'code': 'A\n', 'score': 0.7}, {'id': 4, 'code': 'C', 'result': {'score': 0.6}}]
    (run / 'candidates.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    found = candidates([run])
    assert [(c['code'].strip(), c['search_score']) for c in found] == [('A', 0.7), ('C', 0.6)]
    assert from_fake_llm(run)  # unknown provenance counts as fake
    (tmp_path / 'out' / 'resolved_config.json').write_text(json.dumps({'backend': 'https'}))
    assert not from_fake_llm(run)


def test_harness_rescues_crashes_hangs_and_misreported_objectives():
    """The runtime harness (README §25) with the greedy fixture as fallback and the checker as validator."""
    config = {'margin_frac': 0, 'margin_min_s': 0.5, 'finish_s': 1.0, 'fallback_reserve_frac': 0,
              'fallback_reserve_min_s': 1.5}
    spec = {**SPEC, 'time_scale': 0.1, 'harness': {'fallback': 'frontieror/fixtures/fischetti1998_greedy.py',
                                                   'validator': 'checker', 'config': config}}
    task, plain = FrontierORTask('fischetti1998', spec), FrontierORTask('fischetti1998', {**SPEC, 'time_scale': 0.1})
    assert task.protocol_id != plain.protocol_id
    with pytest.raises(ValueError, match='unknown keys'):
        FrontierORTask('fischetti1998', {**spec, 'harness': {'fallbak': 'x.py'}})
    greedy = plain.evaluate_program(GREEDY)['instances']
    cases = {
        'fallback': [HEADER + '    raise RuntimeError("boom")\n', HEADER + '    import time\n    time.sleep(30)\n'],
        # The validator's objective replaces the misreported one, so the checker accepts the candidate's tour.
        'candidate': [GREEDY.replace("'objective_value': float(", "'objective_value': 2 * float(")],
    }
    for source, programs in cases.items():
        for code in programs:
            for name, run in task.evaluate_program(code)['instances'].items():
                report = run['harness']
                assert run['status'] == 'ok' and report['source'] == source, (name, run['message'], report)
                assert run['score'] == pytest.approx(greedy[name]['score'])
                assert report['validated'] and run['wall_s'] < run['time_limit_s']
    hang = task.evaluate_program(cases['fallback'][1])['instances']['tiny_instance']['harness']
    assert hang['programs']['candidate']['status'] == 'stopped_for_fallback' and 'time.sleep' not in hang['stack']
    assert 'in solve' in hang['stack'] and '/work/' in hang['stack']
