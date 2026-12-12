"""Any LLM4AD task in the harness: the input is a task (an Evaluation), plus optional initial algorithms, as for EoH.

EoH takes an `Evaluation` instance and needs nothing else from it: a template program, a task description, and a
scalar score where higher is better. The harness asks for more, and TaskAdapter supplies it for any upstream task
without editing the task:
  - a held-out test set. Upstream tasks hard-code their instance seed (mostly np.random.seed(2024)), so the test
    split is built under `instance_seed`, which shifts every seed the task sets while it builds its data; the two
    data sets are hashed and must differ;
  - per-instance scores (`instance_scores`), which HypoEvo's paired experience gate and behaviour niching use. Almost
    every upstream task keeps its instances in `self._datasets` and scores the mean over them; the adapter
    evaluates one instance at a time and keeps this only if, on the baseline program, the mean of the per-instance
    scores equals the task's own score. Otherwise it reports the scalar alone, and the gate sees no evidence;
  - the same interface gate as the harness's own tasks (validate_program: the template's entry function, the
    module allowlist), applied before the candidate's code runs, and fresh globals per instance;
  - a protocol_id over the task, its arguments and a hash of its data;
  - the task's time limit on the candidate's own run, as under EoH's forked evaluation, not on process start-up.

A task spec (config["task_specs"][name]):
  evaluation     "package.module:Class", or "path/to/file.py:Class" for a task outside LLM4AD
  kwargs         constructor arguments of both splits
  search, test   per-split constructor arguments (override kwargs)
  instance_seed  {"search": int, "test": int}: seed shift per split; defaults 0 (upstream data) and 1
  smoke          constructor arguments merged in for --smoke runs (small instances)
  timeout        evaluation timeout in seconds (default: the task's own)
  per_instance   false to keep the task's scalar score
  baseline       path to a program to use as the fallback seed and reference (default: the template)
  negate_score   true for a task whose score points the wrong way (knapsack_construct returns minus the value it
                 should maximise, so its search would minimise the packed value)
Initial algorithms are config["seed_population"], as for the built-in tasks.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import pickle
import random
import signal
import sys
import threading
from pathlib import Path

import numpy as np

from llm4ad.base import Evaluation
from llm4ad.method.hypoevo.hypoevo import allowed_modules, validate_program

HERE = Path(__file__).resolve().parent
COUNT_ATTRS = ('n_instance', 'n_instances')
# The task's time limit bounds the candidate's run, timed inside the evaluation process; the outer limit adds this
# for starting that process (spawned, it re-imports the harness: ~10 s under load, more than some tasks' limit).
STARTUP_SECONDS = 60


def task_file(module_name):
    file = Path(module_name)
    return (file if file.is_absolute() else HERE / file).resolve()


def load_class(path):
    """"package.module:Class", or "file.py:Class" (relative to this directory). A file is imported by its name with
    its directory on sys.path, so that spawned evaluation processes can unpickle the task."""
    module_name, _, cls = path.partition(':')
    if not cls:
        raise ValueError(f'evaluation must be "module:Class", got {path!r}')
    if module_name.endswith('.py'):
        file = task_file(module_name)
        loaded = sys.modules.get(file.stem)
        if loaded is not None and Path(getattr(loaded, '__file__', '') or '').resolve() != file:
            raise ValueError(f'task file {file} shares its module name with {loaded.__name__!r}; rename it')
        if str(file.parent) not in sys.path:
            sys.path.insert(0, str(file.parent))
        module_name = file.stem
    return getattr(importlib.import_module(module_name), cls)


def module_files(path):
    """Source files of a task spec's module directory, for the protocol's source hash."""
    module_name = path.partition(':')[0]
    if module_name.endswith('.py'):
        file = task_file(module_name)
    else:
        file = Path(importlib.util.find_spec(module_name).origin)
    return sorted(file.parent.glob('*.py'))


def shift_seed(seed, offset):
    if not offset or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        return seed
    return int(np.random.SeedSequence([int(seed), int(offset)]).generate_state(1)[0])


@contextlib.contextmanager
def instance_seed(offset):
    """Shift every integer seed set through numpy or random while the task builds its instances.
    Yields a list that counts the seeds shifted."""
    calls = []
    if not offset:
        yield calls
        return
    saved = np.random.seed, np.random.default_rng, np.random.RandomState, random.seed
    seed, default_rng, RandomState, random_seed = saved

    def counted(s):
        calls.append(s)
        return shift_seed(s, offset)

    class Shifted(RandomState):
        def __init__(self, s=None):
            super().__init__(counted(s))

    np.random.seed = lambda s=None: seed(counted(s))
    np.random.default_rng = lambda s=None: default_rng(counted(s))
    np.random.RandomState = Shifted
    random.seed = lambda s=None, *a, **k: random_seed(counted(s), *a, **k)
    try:
        yield calls
    finally:
        np.random.seed, np.random.default_rng, np.random.RandomState, random.seed = saved


def data_digest(evaluation):
    data = getattr(evaluation, '_datasets', None)
    if data is None:
        return None
    try:
        return hashlib.sha256(pickle.dumps(data, protocol=4)).hexdigest()
    except Exception:
        return None


def finite_scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
        return float(value)
    return None


class TaskAdapter(Evaluation):
    def __init__(self, name, spec, split='search', smoke=False, detailed=True):
        if split not in ('search', 'test'):
            raise ValueError('split must be search or test')
        self.name, self.split, self.detailed = name, split, detailed
        self.kwargs = {**spec.get('kwargs', {}), **spec.get(split, {}), **(spec.get('smoke', {}) if smoke else {})}
        self.offset = spec.get('instance_seed', {}).get(split, 0 if split == 'search' else 1)
        cls = load_class(spec['evaluation'])
        with instance_seed(self.offset) as calls:
            self.inner = cls(**self.kwargs)
        if self.offset and not calls:
            raise ValueError(f'{name}: the task sets no seed to shift; give its test split different arguments')
        template = str(self.inner.template_program)
        validate_program(template, template)  # the harness gate must accept the task's own template
        self.entry = next(n.name for n in ast.parse(template).body if isinstance(n, ast.FunctionDef))
        super().__init__(template_program=template,
                         task_description=self.inner.task_description +
                         '\nPlace any imports inside the function body; only these modules are available: '
                         f'{", ".join(allowed_modules(template))}.',
                         timeout_seconds=None,
                         safe_evaluate=True, fork_proc=False, exec_code=False)
        self.sign = -1.0 if spec.get('negate_score') else 1.0
        self.run_seconds = spec.get('timeout', self.inner.timeout_seconds)
        self.timeout_seconds = self.run_seconds + STARTUP_SECONDS if self.run_seconds else None
        self.digest, self.protocol_id = data_digest(self.inner), ''
        baseline = spec.get('baseline')
        self._baseline = validate_program((HERE / baseline).read_text() if baseline else template, template)
        data = getattr(self.inner, '_datasets', None)
        self.keys = None
        if spec.get('per_instance', True) and isinstance(data, (list, tuple, dict)) and len(data) > 1:
            self.keys = list(data) if isinstance(data, dict) else list(range(len(data)))
        self.decomposition = 'per_instance' if self.keys else 'scalar: no instance list (_datasets) to split'
        if self.keys:
            self.check_decomposition()
        config = {'version': 1, 'evaluation': spec['evaluation'], 'kwargs': self.kwargs, 'split': split,
                  'instance_seed': self.offset, 'data_sha256': self.digest, 'per_instance': bool(self.keys),
                  'negate_score': self.sign < 0}
        self.protocol_id = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()

    def baseline_program(self):
        return self._baseline

    def task_score(self, code):
        """The task's own score of the program (sign-corrected), or None if it is not a finite scalar."""
        score = finite_scalar(self.inner.evaluate_program(code, self.compile(code)))
        return None if score is None else self.sign * score

    def compile(self, code):
        scope = {}
        exec(code, scope)
        return scope[self.entry]

    @staticmethod
    def single(data, key):
        return {key: data[key]} if isinstance(data, dict) else type(data)([data[key]])

    def per_instance(self, code, reseed=True):
        """Scores by instance, each with fresh globals and seeds; restores the task's data afterwards. Upstream
        tasks divide by their instance count attribute (n_instance / n_instances), which is set to 1 meanwhile."""
        data, scores = self.inner._datasets, {}
        counts = {k: getattr(self.inner, k) for k in COUNT_ATTRS if getattr(self.inner, k, None) == len(data)}
        try:
            for k in counts:
                setattr(self.inner, k, 1)
            for i, key in enumerate(self.keys):
                self.inner._datasets = self.single(data, key)
                if reseed:
                    np.random.seed(i)
                    random.seed(i)
                score = self.task_score(code)
                if score is None:
                    raise ValueError(f'instance {i}: no finite scalar score')
                scores[f'{self.protocol_id}:{i:03d}'] = score
        finally:
            self.inner._datasets = data
            for k, v in counts.items():
                setattr(self.inner, k, v)
        return scores

    def check_decomposition(self):
        """Per-instance scores stand for the task only if their mean is the task's score (on the baseline). Both
        runs draw from one random stream seeded once, so a task or baseline that uses randomness compares too."""
        code = self._baseline
        try:
            np.random.seed(0); random.seed(0)
            whole = self.task_score(code)
            np.random.seed(0); random.seed(0)
            parts = self.per_instance(code, reseed=False)
        except Exception as exc:
            whole, parts = None, None
            reason = f'{type(exc).__name__}: {exc}'
        else:
            reason = 'baseline has no finite score'
        if whole is None or not parts:
            self.keys, self.decomposition = None, f'scalar: decomposition check failed ({reason})'
            return
        mean = float(np.mean(list(parts.values())))
        if not math.isclose(mean, whole, rel_tol=1e-6, abs_tol=1e-9):
            self.keys = None
            self.decomposition = f'scalar: mean of per-instance scores {mean:.6g} != task score {whole:.6g}'

    def evaluate_program(self, program_str, callable_func=None, **kwargs):
        with self.time_limit():
            return self._evaluate(program_str)

    @contextlib.contextmanager
    def time_limit(self):
        """Raise TimeoutError in the candidate after run_seconds (main thread of the evaluation process only)."""
        if not self.run_seconds or threading.current_thread() is not threading.main_thread():
            yield
            return

        def expire(*_):
            raise TimeoutError(f'exceeded the task time limit of {self.run_seconds} s')

        previous = signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, self.run_seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def _evaluate(self, program_str):
        scores = {}
        try:
            code = validate_program(program_str, self.template_program)
            if self.keys:
                scores = self.per_instance(code)
                score = float(np.mean(list(scores.values())))
            else:
                score = self.task_score(code)
                if score is None:
                    raise ValueError('the task returned no finite scalar score')
            result = {'score': score, 'instance_scores': scores, 'protocol_id': self.protocol_id}
        except Exception as exc:
            result = {'score': None, 'instance_scores': scores, 'protocol_id': self.protocol_id,
                      'error': f'{type(exc).__name__}: {exc}'}
        return result if self.detailed else result['score']
