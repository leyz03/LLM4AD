"""A FrontierOR Challenge problem as a harness task (docs/frontieror/README.md, T1-T4).

The input is a problem as the challenge toolkit downloads it (`uv run frontieror init` in the starter):
  <starter>/data/problems/<slug>/problem.json                statement, schemas, direction
  <starter>/data/problems/<slug>/instances/index.json         public instances and their time limits
  <starter>/data/problems/<slug>/checker/feasibility_check.py
plus a reference objective per instance: the challenge scores against a frozen reference it does not publish, so a
local stand-in is given (frontieror/references/<slug>.json).

The program evolved is the whole algorithm, `solve(instance, time_limit_s) -> dict`. It is evaluated the way the
toolkit's native mode runs the sandbox: written as solve.py with the toolkit's data loader appended, run by the
challenge's Python 3.14 environment (<starter>/.envs) from a read-only folder with OMP_NUM_THREADS=2, stopped at the
instance's time limit, then checked by the problem's checker. Candidate code never runs in the harness's interpreter.
The sandbox's 2 CPUs and 4 GB are emulated, which the toolkit's native mode does not do: the run is pinned to two
cores no other evaluation on the node holds, and a peak resident memory over 4 GB counts as a crash (the sandbox kills
the program; here it is found after the run).

Score of an instance: the challenge's formula, the ratio to the reference oriented so that higher is better, at most
2; a timeout, crash, bad output or infeasible solution scores 0. The program's score is the mean over instances weighted
by size class (size_weights), so a program that fails everywhere scores 0 and stays valid, as on the leaderboard. Only
the interface gate (signature, top-level statements, modules) makes a candidate invalid.

Size: every instance is 'small' or 'large'. Public instances named tiny_* are small, other public ones large; generated
ones take the generator's label (kind 'small'). By default only large instances count in the search score: every
program scores full marks on the tiny public instance, and the challenge's hidden instances are large, so an equal mean
gave half the score to an instance that tells programs apart by failures alone. A failure on a small instance still
scores 0 there and is still a failure for HypoEvo's G2. The prompt lists each instance with its size class and its
dimensions, and asks for one solve() that dispatches on size.

Imports and helpers must sit inside `solve`: EoH and PartEvo keep only the entry function's body (SampleTrimmer), so
the gate holds HypoEvo to the same shape and the task description asks for it.

A task spec (config["task_specs"][name]) with "kind": "frontieror":
  slug          problem slug (default: the spec's name)
  starter       the starter repository (default: $FRONTIEROR_STARTER, else <repo>/frontieror-starter)
  python        interpreter for solve.py and the checker (default: the one <starter>/.envs/*/venv/bin/python)
  reference     JSON file {"references": {instance name: objective}}, relative to this directory
  search, test  {"instances": [names]} per split; search defaults to every public instance; no test split unless given
  generated     folder of generated instances (frontieror_prepare.py): its "search" ones are added to the search
                split, its "confirm" ones are the split 'confirm' (HypoEvo's hard constraints, constraints.py)
  time_scale    factor on every time limit, to search faster than the challenge's limits (default 1)
  pin_cpus      pin each run to 2 free cores (default true); memory_mb: the memory limit (default 4096)
  instance_jobs how many instances of one program run at once (default: all of them; 1: one after the other). Each
                takes its own 2 cores and waits while none are free: a job needs 2 x instances x runs at once cores
  stage_local   run from node-local copies of the environment and problem files (default true; $FRONTIEROR_CACHE)
  baseline      program file for the fallback candidate (default: the template, which scores 0)
  sizes         {instance name: 'small' or 'large'}, overriding the size class of public instances
  size_weights  {'small': w, 'large': w} for the search score (default {'small': 0, 'large': 1}); null: plain mean.
                When the instances evaluated have no weight in total (only small ones), the plain mean is used
  size_prompt   list the instances with their sizes in the task description and ask for dispatch on size (default
                true). With size_weights null and size_prompt false the task is as before size classes existed
  smoke         spec keys merged in for --smoke runs
"""
from __future__ import annotations

import ast
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm4ad.base import Evaluation
from llm4ad.method.hypoevo.hypoevo import validate_program

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_STARTER = ROOT / 'frontieror-starter'
# Standard-library modules a solver may import, on top of the challenge image's packages.
STDLIB_MODULES = ('math', 'random', 'statistics', 'collections', 'itertools', 'functools', 'heapq', 'bisect', 'time',
                  'copy', 'operator', 'dataclasses', 'typing', 'array', 'fractions', 'enum')
# The sandbox's limits (toolkit constants.py).
SANDBOX_CPUS = 2
SANDBOX_MEMORY_MB = 4096
MAX_SOLUTION_BYTES = 16 * 1024 * 1024
CHECKER_TIMEOUT_S = 120
LOG_TAIL_BYTES = 4096
# Slack on the outer evaluation timeout for spawning the evaluation process and copying files.
STARTUP_SECONDS = 60
# Lock files that hand out disjoint CPU pairs to concurrent evaluations on one node.
LOCK_DIR = Path(os.environ.get('FRONTIEROR_LOCK_DIR') or tempfile.gettempdir()) / f'frontieror-cpus-{os.getuid()}'
# Node-local copies of the algorithm environment and the problems' files (stage_local).
CACHE_DIR = Path(os.environ.get('FRONTIEROR_CACHE') or tempfile.gettempdir()) / f'frontieror-cache-{os.getuid()}'

TEMPLATE = '''
def solve(instance: dict, time_limit_s: int) -> dict:
    """Solve one instance of the problem.
    Args:
        instance: the instance, parsed from JSON, as the instance schema describes it.
        time_limit_s: seconds for the whole run, counted from Python's start-up; a run still going then scores 0.
    Return:
        The solution as a dict in the solution schema, with "objective_value" and the decision fields.
    """
    return {}
'''

DESCRIPTION = '''{description}

Instance schema (each value gives a type in angle brackets, then its meaning):
{instance_schema}

Solution schema:
{solution_schema}

The objective is to {direction} objective_value.

Design `solve(instance, time_limit_s)`, which solves one instance and returns its solution as a dict in the solution \
schema: "objective_value", computed exactly as the problem defines it from your decisions, and every decision field \
with the schema's exact names and nesting; leave out internal variables. A checker verifies every constraint and \
recomputes the objective; an infeasible solution, or one whose objective_value disagrees with its decisions, scores 0.
Requirements:
- Return within time_limit_s seconds, which also covers Python's start-up, imports and reading the instance. Keep a \
safety margin of at least 10%: a run still going at the limit scores 0 even if it found a solution. When time runs \
short, return the best feasible solution found so far.
- Do not hard-code or embed instance data; solve must handle any instance of the schema, small or large.
- It runs with 2 CPU cores and 4 GB of memory, without network access. If you use a MIP/LP/CP solver, set its time \
limit below time_limit_s and let it use at most 2 threads.
- Put every import and every helper function or class inside the body of solve; nothing else may appear at top \
level. Only these modules are available: {modules}. Gurobi, CPLEX and other commercial solvers are not installed.
- The program runs on Python {python_version}; use syntax that Python 3.11 also accepts.
- Do not read or write files or print: the harness reads the instance, calls solve and writes its result.{size_section}'''

SIZE_SECTION = '''

Instances differ widely in size, and one program must handle all of them. The search runs your program on these instances (size class: dimensions, time limit):
{instance_table}
{weight_note}Dispatch on size inside solve: read the instance's dimensions first and pick a method that fits them and time_limit_s; choose the threshold from the dimensions, never from instance names.
- Small instances: solve exactly (MIP/CP model or exact search) and return as soon as optimality is proven.
- Large instances: build a feasible solution quickly with a construction heuristic, then improve it with local search or large neighbourhood search until the time budget is used up. An exact component on a large instance (a MIP over a subproblem, a CP-SAT call) needs its own time cap, well below time_limit_s, and the heuristic solution as fallback.'''


def data_loader(starter):
    """The toolkit's DATA_LOADER (tools.py): the __main__ block appended to solve, read from the toolkit itself so
    that it stays the sandbox's. The toolkit needs Python 3.14 and is not imported."""
    tree = ast.parse((starter / 'toolkit/src/frontieror/tools.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and
                any(getattr(t, 'id', None) == 'DATA_LOADER' for t in n.targets))
    return ast.literal_eval(node.value)


def instance_score(objective, reference, direction):
    """The challenge's instance score (docs/main/scoring): the ratio to the reference oriented so that higher is
    better, at most 2; opposite signs or a zero reference score 2 if better, 0 if worse and 1 if equal."""
    if objective is None:
        return 0.0
    minimize = direction == 'minimize'
    if objective > 0 and reference > 0:
        score = reference / objective if minimize else objective / reference
    elif objective < 0 and reference < 0:
        score = objective / reference if minimize else reference / objective
    elif objective == reference:
        score = 1.0
    else:
        score = 2.0 if (objective < reference) == minimize else 0.0
    return min(2.0, score)


SIZE_WEIGHTS = {'small': 0.0, 'large': 1.0}
# Integer fields that give an instance's size: n, num_*, number_of_* at any depth up to 3, except identifiers.
SIZE_FIELD_SKIP = ('seed', 'instance_id', 'id')


def size_class(name, generated_kind=None, override=None):
    """'small' or 'large'. override: the spec's sizes; generated_kind: the generator's kind for generated ones."""
    if override and name in override:
        if override[name] not in ('small', 'large'):
            raise ValueError(f'size of {name} must be small or large, not {override[name]!r}')
        return override[name]
    if generated_kind is not None:
        return 'small' if generated_kind == 'small' else 'large'
    return 'small' if name.startswith('tiny') else 'large'


def dimensions(instance, depth=3):
    """The size fields of a parsed instance, as 'key=value' text: integers named n, num_* or number_of_*."""
    found = {}

    def walk(x, level):
        if not isinstance(x, dict) or level > depth:
            return
        for k, v in x.items():
            key = str(k)
            if isinstance(v, dict):
                walk(v, level + 1)
            elif (type(v) is int and key not in SIZE_FIELD_SKIP and key not in found and
                  (key == 'n' or key.startswith(('num_', 'number_of_')))):
                found[key] = v
    walk(instance, 1)
    return ', '.join(f'{k}={v}' for k, v in found.items())


def weighted_mean(scores, weights):
    """scores {name: score}; weights {name: weight} or None. The plain mean without weights or with none in total."""
    total = sum(weights.get(n, 1.0) for n in scores) if weights else 0.0
    if total <= 0:
        return sum(scores.values()) / len(scores)
    return sum(weights.get(n, 1.0) * s for n, s in scores.items()) / total


def finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def tail(path):
    data = path.read_bytes() if path.is_file() else b''
    if len(data) > LOG_TAIL_BYTES:
        data = b'...\n' + data[-LOG_TAIL_BYTES:]
    return data.decode('utf-8', errors='replace')


def read_only(folder):
    for path in [*folder.rglob('*'), folder]:
        path.chmod(0o555 if path.is_dir() else 0o444)


def writable(folder):
    for path in [folder, *folder.rglob('*')]:
        if path.is_dir() and not path.is_symlink():
            path.chmod(stat.S_IRWXU)


def tree_rss_mb(pid):
    """Resident memory in MB of a process and its descendants (/proc), the sum a container's memory limit counts."""
    total_kb, stack, seen = 0, [pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            with open(f'/proc/{p}/status') as f:
                total_kb += next((int(line.split()[1]) for line in f if line.startswith('VmRSS:')), 0)
            for task in os.listdir(f'/proc/{p}/task'):
                with open(f'/proc/{p}/task/{task}/children') as f:
                    stack += [int(c) for c in f.read().split()]
        except (OSError, ValueError):
            continue
    return total_kb / 1024


def run(command, cwd, env, timeout, log, sample_s=0.05):
    """(exit code, or None at the timeout; peak resident memory in MB of the process tree, sampled every sample_s
    seconds after exec, so the harness's own memory, which a forked child shares until exec, is not counted). The
    process group is killed either way, which also stops what the program left running."""
    with log.open('wb') as out:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        deadline, peak = time.monotonic() + timeout, 0.0
        try:
            while process.poll() is None and time.monotonic() < deadline:
                peak = max(peak, tree_rss_mb(process.pid))
                time.sleep(sample_s)
        finally:
            code = process.poll()
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return code, peak


@contextlib.contextmanager
def cpu_slot(n=SANDBOX_CPUS):
    """n CPUs of this process's allowed set that no other evaluation on this node holds, for the sandbox's 2-CPU
    limit; waits until a slot is free. Solvers that size their thread pool by the machine (CP-SAT starts one worker
    per core: 56 on a Savio node) then share these n cores, as under the sandbox's CPU quota."""
    cpus = sorted(os.sched_getaffinity(0))
    slots = [cpus[i:i + n] for i in range(0, len(cpus) - n + 1, n)] or [cpus]
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for slot in slots:
            handle = (LOCK_DIR / ('cpus-' + '-'.join(map(str, slot)) + '.lock')).open('w')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield slot
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(0.2)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def stage_python(python, cache=None):
    """A node-local copy of a virtual environment and the interpreter it is built on, made once per node and reused
    (a lock guards the copy). On Savio the starter's environment sits on Lustre scratch, where a stat can wait minutes
    for a lock: then a run spent its time limit before solve started, and evaluations hit their outer timeout."""
    cache = Path(cache or CACHE_DIR)
    venv = Path(python).parent.parent
    real = Path(os.path.realpath(python))
    base = real.parent.parent
    key = hashlib.sha256('|'.join([str(venv.resolve()), str(base), (venv / 'pyvenv.cfg').read_text(),
                                   *[f.read_text() for f in venv.parent.glob('requirements.lock')]]).encode())
    target = cache / f'env-{key.hexdigest()[:16]}'
    local = target / 'venv/bin' / Path(python).name
    with file_lock(cache / f'{target.name}.lock'):
        if (target / 'complete').is_file():
            return local
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(base, target / 'base', symlinks=True)
        shutil.copytree(venv, target / 'venv', symlinks=True)
        for link in (target / 'venv/bin').iterdir():
            if link.is_symlink():
                pointed = Path(os.path.realpath(venv / 'bin' / link.name))
                if pointed.is_relative_to(base):
                    link.unlink()
                    link.symlink_to(target / 'base' / pointed.relative_to(base))
        cfg = target / 'venv/pyvenv.cfg'
        cfg.write_text(''.join(f'home = {target / "base/bin"}\n' if line.startswith('home') else line
                               for line in cfg.read_text().splitlines(keepends=True)))
        done = subprocess.run([str(local), '-I', '-c', 'import sys; print(sys.prefix)'], capture_output=True,
                              text=True, timeout=300)
        if done.returncode != 0 or Path(done.stdout.strip()).resolve() != (target / 'venv').resolve():
            raise RuntimeError(f'the local copy of {venv} does not run as its own environment: {done.stderr[-300:]}')
        (target / 'complete').write_text('')
    return local


def stage_problem(problem_dir, cache=None):
    """A node-local copy of a problem's folder (statement, instances, checker), keyed by its contents."""
    cache = Path(cache or CACHE_DIR)
    digest = hashlib.sha256()
    for f in sorted(problem_dir.rglob('*')):
        if f.is_file():
            digest.update(str(f.relative_to(problem_dir)).encode() + f.read_bytes())
    target = cache / f'problem-{problem_dir.name}-{digest.hexdigest()[:16]}'
    with file_lock(cache / f'{target.name}.lock'):
        if not (target / 'complete').is_file():
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(problem_dir, target / problem_dir.name)
            (target / 'complete').write_text('')
    return target / problem_dir.name


def algorithm_python(starter):
    """The interpreter of the starter's algorithm environment (built by `frontieror init` in .envs/)."""
    found = sorted(Path(starter).glob('.envs/*/venv/bin/python'))
    if len(found) != 1:
        raise ValueError(f'expected one algorithm environment in {starter}/.envs, found {len(found)}; '
                         'set "python" in the task spec')
    return found[0]


def run_checker(python, checker, root, instance, solution):
    """The problem's checker on a solution, run as the sandbox runs it from a new folder `root` with in/ and out/:
    (status, message, objective) with status ok, infeasible or checker_error."""
    (root / 'in').mkdir(parents=True)
    (root / 'out').mkdir()
    shutil.copyfile(instance, root / 'in/instance.json')
    shutil.copyfile(solution, root / 'in/solution.json')
    command = [str(python), str(checker), '--instance_path', 'in/instance.json',
               '--solution_path', 'in/solution.json', '--result_path', 'out/result.json']
    env = {'HOME': str(root), 'LANG': os.environ.get('LANG', 'C.UTF-8'), 'PYTHONDONTWRITEBYTECODE': '1'}
    exit_code, _ = run(command, root, env, CHECKER_TIMEOUT_S, root / 'log.txt')
    if exit_code is None:
        return 'checker_error', f'the checker did not finish within {CHECKER_TIMEOUT_S} s', None
    if exit_code != 0:
        return 'infeasible', f'checker exited with code {exit_code}: {tail(root / "log.txt")[-500:]}', None
    try:
        verdict = json.loads((root / 'out/result.json').read_text())
    except (OSError, ValueError):
        return 'checker_error', 'the checker wrote no readable result', None
    if not verdict.get('feasible'):
        violations = verdict.get('violations') or verdict.get('violated_constraints') or ['no details']
        return 'infeasible', 'infeasible: ' + '; '.join(str(v)[:200] for v in violations[:10]), None
    objective = verdict.get('computed_objective_value')
    if not finite_number(objective):
        return 'checker_error', 'the checker computed no objective', None
    return 'ok', 'feasible', float(objective)


class FrontierORTask(Evaluation):
    def __init__(self, name, spec, split='search', smoke=False, detailed=True):
        if split not in ('search', 'confirm', 'test'):
            raise ValueError('split must be search, confirm or test')
        opts = {**spec, **(spec.get('smoke', {}) if smoke else {})}
        # detailed=False returns the score alone, for methods that take a scalar (EoH; run_experiment sets it).
        self.name, self.split, self.detailed = name, split, detailed
        self.slug = opts.get('slug', name)
        self.starter = Path(os.environ.get('FRONTIEROR_STARTER') or opts.get('starter') or DEFAULT_STARTER)
        if not self.starter.is_absolute():
            self.starter = (HERE / self.starter).resolve()
        problem_dir = self.starter / 'data/problems' / self.slug
        if not (problem_dir / 'problem.json').is_file():
            raise ValueError(f'{problem_dir} has no problem.json: run `uv run frontieror init` in {self.starter}')
        # Copies on node-local disk of the problem and the algorithm environment (default true); see stage_python.
        self.stage_local = bool(opts.get('stage_local', True))
        if self.stage_local:
            problem_dir = stage_problem(problem_dir)
        meta = json.loads((problem_dir / 'problem.json').read_text())
        self.direction = meta['objective']
        if self.direction not in ('minimize', 'maximize'):
            raise ValueError(f'{self.slug}: unknown objective direction {self.direction!r}')
        if not meta.get('checker'):
            raise ValueError(f'{self.slug}: no published checker, so solutions cannot be scored locally')
        self.checker = (problem_dir / meta['checker']).resolve()

        index = {i['name']: i for i in json.loads((problem_dir / 'instances/index.json').read_text())}
        chosen = (opts.get(split) or {}).get('instances')
        if split == 'confirm':
            if not opts.get('generated'):
                raise ValueError(f'{name}: a confirm split needs "generated"')
            chosen = []
        elif chosen is None:
            if split == 'test':
                raise ValueError(f'{name}: a test split needs "test": {{"instances": [...]}}')
            chosen = list(index)
        unknown = set(chosen) - set(index)
        if unknown or not (chosen or split == 'confirm'):
            raise ValueError(f'{name}: unknown or no instances {sorted(unknown)}; public ones: {sorted(index)}')
        scale = float(opts.get('time_scale', 1))
        if not scale > 0:
            raise ValueError('time_scale must be positive')
        self.instances = [(n, problem_dir / 'instances' / index[n]['file'],
                           max(1, round(int(index[n]['time_limit_s']) * scale))) for n in chosen]
        self.sizes = {n: size_class(n, override=opts.get('sizes')) for n in chosen}
        if not opts.get('reference'):
            raise ValueError(f'{name}: give "reference", a file of reference objectives per instance')
        self.reference_file = (HERE / opts['reference']).resolve()
        references = json.loads(self.reference_file.read_text())['references']
        missing = [n for n, _, _ in self.instances if not finite_number(references.get(n))]
        if missing:
            raise ValueError(f'{name}: no reference objective for {missing} in {self.reference_file}')
        self.references = {n: float(references[n]) for n, _, _ in self.instances}
        # Best known solutions ({instance: {objective, solution, source}}); public instances have a reference only.
        self.solutions = {}
        if opts.get('generated') and split != 'test':
            folder = (HERE / opts['generated']).resolve()
            made = json.loads((folder / 'index.json').read_text())
            if made['slug'] != self.slug:
                raise ValueError(f'{folder} holds instances of {made["slug"]}, not {self.slug}')
            extra = [i for i in made['instances'] if i['split'] == split]
            if not extra or {i['name'] for i in extra} & set(self.references):
                raise ValueError(f'{folder}: no {split} instances, or names that clash with public ones')
            self.instances += [(i['name'], folder / i['file'], max(1, round(i['time_limit_s'] * scale))) for i in extra]
            self.sizes.update({i['name']: size_class(i['name'], i.get('kind', 'large'), opts.get('sizes'))
                               for i in extra})
            self.references.update({i['name']: float(i['reference']) for i in extra})
            known = json.loads((folder / 'solutions.json').read_text())
            self.solutions = {n: known[n] for n in self.references if n in known}
        self.keep_solutions = False  # return each accepted solution with its run (HypoEvo's constraints set it)

        self.python = Path(opts['python']) if opts.get('python') else algorithm_python(self.starter)
        if self.stage_local:
            self.python = stage_python(self.python)
        image = json.loads((self.starter / 'data/image/image.json').read_text())
        self.python_version = image['python_version']
        self.allowed_modules = tuple(dict.fromkeys([*image['packages'], *STDLIB_MODULES]))
        # The sandbox's CPU and memory limits, emulated: 2 pinned cores (taskset) and a peak-memory check.
        self.pin_cpus = bool(opts.get('pin_cpus', True))
        if self.pin_cpus and not shutil.which('taskset'):
            raise ValueError('pin_cpus needs taskset; set "pin_cpus": false to run unpinned')
        self.memory_mb = float(opts.get('memory_mb', SANDBOX_MEMORY_MB))
        # Wall-clock only: every run keeps its own 2 cores and time limit, so this is not part of protocol_id.
        self.instance_jobs = opts.get('instance_jobs', len(self.instances))
        if type(self.instance_jobs) is not int or self.instance_jobs < 1:
            raise ValueError('instance_jobs must be a positive integer')
        self.data_loader = data_loader(self.starter)
        weights = opts.get('size_weights', SIZE_WEIGHTS)
        if weights is not None and (set(weights) - {'small', 'large'} or
                                    any(not finite_number(w) or w < 0 for w in weights.values())):
            raise ValueError('size_weights must map small and large to non-negative numbers')
        self.size_weights = None if weights is None else {**SIZE_WEIGHTS, **weights}
        self.weights = None if weights is None else {n: self.size_weights[c] for n, c in self.sizes.items()}
        self.dims = {}
        for n, path, _ in self.instances:
            try:
                self.dims[n] = dimensions(json.loads(path.read_text()))
            except ValueError:
                self.dims[n] = ''
        table = '\n'.join(f'- {n} ({self.sizes[n]}: {self.dims[n] or "see the instance"}; {t} s)'
                          for n, _, t in self.instances)
        counted = sorted({c for c in self.sizes.values() if self.weights and self.size_weights[c] > 0})
        weight_note = ('' if self.weights is None or set(counted) == set(self.sizes.values()) or not counted else
                       f'Only the {" and ".join(counted)} instances count in the score; on the others a program must '
                       'still return a feasible solution: a failure there counts against the program.\n')

        template = TEMPLATE.strip() + '\n'
        super().__init__(template_program=template,
                         task_description=DESCRIPTION.format(
                             description=meta['description'].strip(), instance_schema=meta['instance_schema'],
                             solution_schema=meta['solution_schema'], direction=self.direction,
                             modules=', '.join(self.allowed_modules), python_version=self.python_version,
                             size_section=SIZE_SECTION.format(instance_table=table, weight_note=weight_note)
                             if opts.get('size_prompt', True) else ''),
                         timeout_seconds=None, safe_evaluate=True, fork_proc=False, exec_code=False)
        # The sum also covers instances that run one after the other because too few cores are free.
        self.timeout_seconds = sum(t + CHECKER_TIMEOUT_S for _, _, t in self.instances) + STARTUP_SECONDS
        baseline = opts.get('baseline')
        self._baseline = self.validate((HERE / baseline).read_text() if baseline else template)
        self.decomposition = f'per_instance: {len(self.instances)} instance(s)'
        config = {'version': 1, 'slug': self.slug, 'split': split, 'direction': self.direction,
                  'problem_sha256': sha256(problem_dir / 'problem.json'), 'checker_sha256': sha256(self.checker),
                  'instances': [[n, sha256(p), t] for n, p, t in self.instances], 'references': self.references,
                  'data_loader_sha256': hashlib.sha256(self.data_loader.encode()).hexdigest(),
                  'python_version': self.python_version, 'packages': image['packages'],
                  'pin_cpus': self.pin_cpus, 'memory_mb': self.memory_mb,
                  'sizes': self.sizes, 'size_weights': self.size_weights}
        self.protocol_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def validate(self, code):
        return validate_program(code, self.template_program, self.allowed_modules)

    def baseline_program(self):
        return self._baseline

    @property
    def instance_names(self):
        return [n for n, _, _ in self.instances]

    def instance_text(self, name):
        return next(p for n, p, _ in self.instances if n == name).read_text()

    def known_solutions(self):
        """What is known to be reachable per instance, for constraints.Constraints(known=...)."""
        known = {}
        for n in self.instance_names:
            reference, found = self.references[n], self.solutions.get(n)
            score = instance_score(found['objective'], reference, self.direction) if found else 0.0
            if found and score >= 1 - 1e-6:
                known[n] = {'score': score, **{k: found.get(k) for k in ('objective', 'solution', 'source', 'program')}}
            else:  # a public instance's reference is better than what the preparing programs found
                known[n] = {'score': 1.0, 'objective': reference, 'solution': None, 'source': 'reference'}
        return known

    @staticmethod
    def relative_gain(parent_score, child_score):
        """Unit of HypoEvo's experience margin: instance scores are already ratios to the reference, so a gain is
        their difference (0.005 = half a percent of the reference); a parent scoring 0 still compares."""
        return child_score - parent_score

    def evaluate_program(self, program_str, callable_func=None, instances=None, limit_scale=1.0, **kwargs):
        """instances: the names to run (default all). limit_scale: a factor on their time limits, for a comparison with
        another limit; such a result gets its own protocol id, so it is never paired with a normal one."""
        try:
            code = self.validate(program_str)
        except (ValueError, SyntaxError, TypeError) as exc:
            result = {'score': None, 'instance_scores': {}, 'protocol_id': self.protocol_id,
                      'error': f'{type(exc).__name__}: {exc}'}
            return result if self.detailed else None
        # Threads suffice: the work is in the solver and checker subprocesses. map keeps the instances' order.
        chosen = [(n, p, max(1, round(t * limit_scale))) for n, p, t in self.instances if instances is None or n in instances]
        protocol = self.protocol_id if limit_scale == 1.0 else f'{self.protocol_id}@{limit_scale:g}'
        with ThreadPoolExecutor(max_workers=self.instance_jobs) as pool:
            results = pool.map(lambda instance: self.run_instance(code, *instance), chosen)
            runs = {name: result for (name, _, _), result in zip(chosen, results)}
        result = {'score': weighted_mean({n: r['score'] for n, r in runs.items()}, self.weights),
                  'instance_scores': {f'{protocol}:{n}': r['score'] for n, r in runs.items()},
                  'protocol_id': protocol, 'instances': runs, 'instance_weights': self.weights,
                  'feasible_instances': sum(r['status'] == 'ok' for r in runs.values())}
        if not result['feasible_instances']:
            first = next(iter(runs.values()))
            result['error'] = f"no instance passed: {first['status']}: {first['message'][:300]}"
        return result if self.detailed else result['score']

    def run_instance(self, code, name, instance, limit):
        """Run solve.py on one instance as the sandbox does, then the checker; the instance's result and score."""
        work = Path(tempfile.mkdtemp(prefix=f'frontieror-{self.slug}-'))
        try:
            algorithm, given, out, scratch = (work / d for d in ('algorithm', 'in', 'out', 'tmp'))
            for d in (algorithm, given, out, scratch):
                d.mkdir()
            (algorithm / 'solve.py').write_text((code.rstrip() + self.data_loader).rstrip() + '\n')
            shutil.copyfile(instance, given / 'instance.json')
            read_only(algorithm)
            read_only(given)
            env = {'PATH': f"{self.python.parent}{os.pathsep}{os.environ.get('PATH', '')}",
                   'VIRTUAL_ENV': str(self.python.parent.parent), 'HOME': str(scratch), 'TMPDIR': str(scratch),
                   'LANG': os.environ.get('LANG', 'C.UTF-8'), 'PYTHONDONTWRITEBYTECODE': '1',
                   'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': str(SANDBOX_CPUS), 'SANDBOX_PROBLEM': self.slug,
                   'SANDBOX_TIMEOUT_S': str(limit)}
            command = [str(self.python), 'solve.py', '--problem', self.slug, '--instance', str(given / 'instance.json'),
                       '--output', str(out / 'solution.json'), '--time-limit', str(limit)]
            with cpu_slot() if self.pin_cpus else contextlib.nullcontext(None) as cpus:
                if cpus is not None:
                    command = ['taskset', '-c', ','.join(map(str, cpus)), *command]
                started = time.monotonic()
                code_, peak_mb = run(command, algorithm, env, limit, work / 'log.txt')
                wall = time.monotonic() - started
            if peak_mb > self.memory_mb:
                # The sandbox kills a program over its memory limit; here it is found after the run.
                status, message, objective = ('crash', f'peak memory {peak_mb:.0f} MB, over the sandbox limit of '
                                              f'{self.memory_mb:.0f} MB', None)
            else:
                status, message, objective = self.outcome(code_, limit, work, given / 'instance.json',
                                                          out / 'solution.json')
            # Paths as the sandbox shows them: this run's folder is /work (no machine paths in prompts).
            message = message.replace(str(work), '/work')
            reference = self.references[name]
            solution = {'solution': json.loads((out / 'solution.json').read_text())} \
                if self.keep_solutions and status == 'ok' else {}
            return {**solution, 'status': status, 'message': message, 'objective': objective, 'reference': reference,
                    'score': instance_score(objective if status == 'ok' else None, reference, self.direction),
                    'wall_s': round(wall, 3), 'time_limit_s': limit, 'peak_mb': round(peak_mb, 1),
                    'cpus': cpus, 'size': self.sizes[name], 'dims': self.dims[name]}
        finally:
            writable(work)
            shutil.rmtree(work, ignore_errors=True)

    def outcome(self, exit_code, limit, work, instance, solution):
        """(status, message, objective) with the toolkit's statuses: ok, timeout, crash, no_output, too_large,
        invalid_json, invalid_format, infeasible, checker_error."""
        if exit_code is None:
            return 'timeout', f'still running at the time limit of {limit} s', None
        if exit_code != 0:
            return 'crash', f'exit code {exit_code}: {tail(work / "log.txt")[-1500:]}', None
        if not solution.is_file():
            return 'no_output', 'no solution file was written', None
        if solution.stat().st_size > MAX_SOLUTION_BYTES:
            return 'too_large', f'solution file over {MAX_SOLUTION_BYTES // 2 ** 20} MB', None
        try:
            parsed = json.loads(solution.read_bytes())
        except (ValueError, UnicodeDecodeError) as exc:
            return 'invalid_json', f'solution is not valid JSON: {exc}', None
        if not isinstance(parsed, dict) or not finite_number(parsed.get('objective_value')):
            return 'invalid_format', 'the solution must be an object with a finite numeric objective_value', None
        return self.check(work, instance, solution)

    def check(self, work, instance, solution):
        return run_checker(self.python, self.checker, work / 'check', instance, solution)
