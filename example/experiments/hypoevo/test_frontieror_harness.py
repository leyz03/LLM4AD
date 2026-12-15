"""Fault injection for the runtime harness (frontieror/harness.py, docs/frontieror/README.md §25).

Each test writes a problem folder (the harness as solve.py, candidate.py, optional fallback.py and validator.py,
harness.json) and runs it the way the sandbox does, with a 4 s limit and short margins. A toy problem: choose an
integer x in [0, hi]; minimize |x - target| (or maximize x). The interpreter is the challenge's Python 3.14 when the
starter has it ($FRONTIEROR_HARNESS_PYTHON overrides), else the one running the tests.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HARNESS = HERE / 'frontieror/harness.py'
INSTANCE = {'target': 10, 'hi': 100}
LIMIT = 4
CONFIG = {'direction': 'minimize', 'margin_frac': 0, 'margin_min_s': 0.5, 'finish_s': 0.5, 'gap_frac': 0,
          'gap_min_s': 0.2, 'fallback_reserve_frac': 0, 'fallback_reserve_min_s': 0.8, 'validate_interval_s': 0.2,
          'report_interval_s': 0.05}
EXIT_BY = LIMIT - CONFIG['margin_min_s']            # 3.5 s after exec
STOP_AT = EXIT_BY - CONFIG['finish_s']              # 3.0 s
CHECKPOINT = STOP_AT - CONFIG['fallback_reserve_min_s']  # 2.2 s
GAP = CONFIG['gap_min_s']

VALIDATOR = '''
def check(instance, solution):
    x = solution.get('x')
    if not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= instance['hi']:
        return False, None, f'x={x!r} outside 0..{instance["hi"]}'
    return True, abs(x - instance['target']), ''
'''
FALLBACK = '''
def solve(instance, time_limit_s):
    return {'x': 0, 'objective_value': instance['target']}
'''


def interpreter():
    """A node-local copy of the challenge's environment, as evaluations use it: started from Lustre, Python 3.14 can
    take seconds before its first line."""
    if os.environ.get('FRONTIEROR_HARNESS_PYTHON'):
        return os.environ['FRONTIEROR_HARNESS_PYTHON']
    envs = sorted((HERE.parents[2] / 'frontieror-starter/.envs').glob('python-3.14-*/venv/bin/python'))
    if not envs:
        return sys.executable
    sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
    from frontieror_task import stage_python
    return str(stage_python(envs[0]))


def run(tmp_path, candidate, fallback=FALLBACK, validator=VALIDATOR, **config):
    folder, out = tmp_path / 'algorithm', tmp_path / 'out'
    folder.mkdir(parents=True)
    out.mkdir()
    shutil.copyfile(HARNESS, folder / 'solve.py')
    (folder / 'candidate.py').write_text(candidate)
    if fallback:
        (folder / 'fallback.py').write_text(fallback)
    if validator:
        (folder / 'validator.py').write_text(validator)
    (folder / 'harness.json').write_text(json.dumps({**CONFIG, **config}))
    (tmp_path / 'instance.json').write_text(json.dumps(INSTANCE))
    python = interpreter()  # staging the environment is not the harness's time
    started = time.monotonic()
    proc = subprocess.run([python, 'solve.py', '--problem', 'toy', '--instance', str(tmp_path / 'instance.json'),
                           '--output', str(out / 'solution.json'), '--time-limit', str(LIMIT)],
                          cwd=folder, capture_output=True, text=True, timeout=LIMIT + 10,
                          env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    wall = time.monotonic() - started
    lines = [l for l in proc.stderr.splitlines() if l.startswith('[harness] {')]
    assert lines, proc.stderr
    event = json.loads(lines[-1][len('[harness] '):])
    solution = json.loads((out / 'solution.json').read_text())
    assert proc.returncode == 0
    assert wall < EXIT_BY + 0.4, (wall, event)  # +0.4: the test's own process start-up and timer resolution
    return event, solution, proc.stderr, wall


def test_returns_the_candidate_with_the_validators_objective(tmp_path):
    event, solution, _, wall = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': 7, 'objective_value': 999}
''')
    assert solution == {'x': 7, 'objective_value': 3}
    assert event['source'] == 'candidate' and event['validated']
    assert event['programs']['candidate']['status'] == 'returned'
    assert 'fallback' not in event['programs']  # not needed, never run
    assert wall < 2


def test_budget_ends_before_the_checkpoint_without_report_and_later_with_it(tmp_path):
    body = "    return {'x': 7, 'objective_value': 3, 'budget': time_limit_s}\n"
    event, solution, _, _ = run(tmp_path / 'a', 'def solve(instance, time_limit_s):\n' + body)
    assert not event['reports']
    assert CHECKPOINT - GAP - 0.8 < solution['budget'] <= CHECKPOINT - GAP
    event, solution, _, _ = run(tmp_path / 'b', 'def solve(instance, time_limit_s, report=None):\n' + body)
    assert event['reports']
    assert STOP_AT - GAP - 0.8 < solution['budget'] <= STOP_AT - GAP


def test_a_hang_without_a_solution_gets_the_fallback(tmp_path):
    event, solution, stderr, wall = run(tmp_path, '''
def solve(instance, time_limit_s):
    import time
    time.sleep(1000)
''')
    assert event['programs']['candidate']['status'] == 'stopped_for_fallback'
    assert event['programs']['fallback']['status'] == 'returned'
    assert solution['x'] == 0 and event['source'] == 'fallback'
    assert '[harness] stack of candidate' in stderr and 'in solve' in stderr
    assert CHECKPOINT - 0.1 < wall


def test_a_reported_solution_survives_a_hang_and_the_stack_shows_where(tmp_path):
    event, solution, stderr, wall = run(tmp_path, '''
def spin_forever():
    while True:
        pass

def solve(instance, time_limit_s, report):
    report({'x': 9, 'objective_value': 1})
    spin_forever()
''')
    assert event['programs']['candidate']['status'] == 'stopped_at_deadline'
    assert 'fallback' not in event['programs']
    assert solution == {'x': 9, 'objective_value': 1} and event['source'] == 'candidate'
    assert 'spin_forever' in stderr


def test_an_exception_gets_the_fallback_at_once(tmp_path):
    event, solution, _, wall = run(tmp_path, '''
def solve(instance, time_limit_s):
    raise ValueError('boom')
''')
    candidate = event['programs']['candidate']
    assert candidate['status'] == 'error' and 'ValueError: boom' in candidate['error']
    assert solution['x'] == 0 and event['source'] == 'fallback'
    assert wall < 2


def test_a_killed_program_gets_the_fallback(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    import os, signal
    os.kill(os.getpid(), signal.SIGKILL)
''')
    assert event['programs']['candidate']['status'] == 'died_signal_9'
    assert solution['x'] == 0


def test_a_memory_bomb_is_stopped_before_the_cap(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s, report):
    import time
    report({'x': 8, 'objective_value': 2})
    chunks = []
    while True:
        chunks.append(b'\\x01' * (20 << 20))
        time.sleep(0.01)
''', memory_cap_mb=300)
    assert event['programs']['candidate']['status'] == 'stopped_memory'
    assert event['peak_mb'] > 300
    assert solution == {'x': 8, 'objective_value': 2}  # the reported solution is kept


def test_an_infeasible_answer_gets_the_fallback(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': -5, 'objective_value': 0}
''')
    assert event['rejected'] == 1 and 'outside' in event['last_reject']
    assert solution['x'] == 0 and event['source'] == 'fallback'


def test_grandchildren_are_killed_with_the_program(tmp_path):
    event, solution, stderr, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    import subprocess, sys, time
    p = subprocess.Popen(['sleep', '1000'])
    print('GRANDCHILD', p.pid, file=sys.stderr, flush=True)
    time.sleep(1000)
''')
    pid = int(next(l for l in stderr.splitlines() if l.startswith('GRANDCHILD')).split()[1])
    for _ in range(40):
        try:
            with open(f'/proc/{pid}/stat') as f:
                if f.read().rsplit(')', 1)[1].split()[0] == 'Z':
                    break
        except FileNotFoundError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f'grandchild {pid} still running')
    assert solution['x'] == 0


def test_without_a_validator_the_fallback_solution_is_kept(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    raise RuntimeError('no luck')
''', validator=None)
    assert not event['validator']
    assert solution['x'] == 0 and event['source'] == 'fallback' and not event['validated']


def test_without_a_validator_the_candidate_answer_is_written_as_is(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': 7, 'objective_value': 999}
''', validator=None)
    assert solution == {'x': 7, 'objective_value': 999} and event['source'] == 'candidate'
    assert 'fallback' not in event['programs']


def test_without_a_fallback_a_failure_still_exits_cleanly(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    raise RuntimeError('no luck')
''', fallback=None)
    assert solution == {} and event['source'] is None


def test_maximize_keeps_the_best_reported_solution(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s, report):
    import time
    report({'x': 50, 'objective_value': 50})
    time.sleep(0.3)
    report({'x': 20, 'objective_value': 20})
    time.sleep(0.3)
    return {'x': 10, 'objective_value': 10}
''', validator='''
def check(instance, solution):
    x = solution.get('x')
    return isinstance(x, int) and 0 <= x <= instance['hi'], x, ''
''', direction='maximize')
    assert solution['x'] == 50 and event['source'] == 'candidate'
    assert event['programs']['candidate']['solutions'] == 3


def test_a_solution_json_cannot_hold_is_an_error_not_a_crash(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': float('nan'), 'objective_value': 1}
''')
    assert event['programs']['candidate']['status'] == 'error'
    assert solution['x'] == 0


def test_report_never_raises_into_the_program(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s, report):
    report({'x': object()})
    return {'x': 7, 'objective_value': 3}
''')
    candidate = event['programs']['candidate']
    assert candidate['status'] == 'returned' and candidate['bad_reports'] == 1
    assert solution['x'] == 7


def test_a_large_solution_passes_through(tmp_path):
    event, solution, _, _ = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': 7, 'objective_value': 3, 'pad': 'a' * 5_000_000}
''')
    assert len(solution['pad']) == 5_000_000 and event['source'] == 'candidate'


def test_a_hanging_validator_cannot_make_the_harness_late(tmp_path):
    event, solution, _, wall = run(tmp_path, '''
def solve(instance, time_limit_s):
    return {'x': 7, 'objective_value': 3}
''', validator='''
def check(instance, solution):
    while True:
        pass
''')
    assert event['harness_error'] == 'deadline'
    assert solution['x'] == 7 and not event['validated']  # the newest answer, unchecked, as a last resort
