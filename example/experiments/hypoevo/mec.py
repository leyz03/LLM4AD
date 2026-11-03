"""MEC task offloading as black-box metaheuristic design (PartEvo's mec_task_offloading_blackbox).

The system model is ported from the PartEvo author repo (github.com/QingL2000/PartEvo, commit 69e031c,
src/PartEvo/problems/optimization/mec_task_offloading_blackbox/run.py, granularity 1). The evaluator
follows PLAN_niching.md §4.4 instead of the original:
- the 30,000-evaluation cap is enforced by a counter, and a run is scored by its best-so-far value;
- every instance runs R times with fixed seeds, and all algorithms share the seeds and initial populations;
- instances are regenerated from instance_params with fixed seeds (the author's pkl files are not loaded);
- every instance is certified feasible: the paper reports raw objective values without feasibility, and
  with the original parameters most large instances admit no solution meeting the delay constraint, so
  the objective there measures constraint violation rather than cost. For each (S, J, Is_mean), instance
  seeds k = 0, 1, ... are tried in order and the first one for which a violation-only DE_optimized
  search reaches zero violation is accepted (mec_offline.py --select-instances, seeds/mec_instances.json);
- failures are classified instead of collapsed into None;
- each run has the paper's 180-second limit, checked whenever the candidate calls objective_function
  (SecureEvaluator's timeout bounds the whole evaluation, including code that never calls it).
Queries outside the bounds are clipped before evaluation: unclipped ratios above 1 make gamma negative
and the cost negative, which would let a candidate score by leaving the feasible box.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from llm4ad.base import Evaluation, SampleTrimmer
from llm4ad.method.hypoevo.hypoevo import ALLOWED_MODULES, validate_program

SampleTrimmer.hoistable_modules = frozenset(ALLOWED_MODULES)

INSTANCE_FILE = Path(__file__).resolve().parent / 'seeds/mec_instances.json'
REFERENCE_FILE = Path(__file__).resolve().parent / 'seeds/mec_reference.json'
RUN_SECONDS = 180
DEFAULT_SEEDS = {'search': 12024, 'test': 22024}
MAX_EVALS = 30_000
POP_SIZE = 50
# (S, J, Is_mean) from MECENV: the search set is test_mode=False, the test set is test_mode=True.
SEARCH_PARAMS = [(15, 16, 150), (30, 16, 150)]
TEST_PARAMS = [(5, 16, 150), (15, 16, 300), (45, 16, 120), (20, 16, 70), (30, 16, 200), (1, 16, 100)]

TEMPLATE_PROGRAM = '''import numpy as np

def algo(initial_population, individual_upper, individual_lower, objective_function):
    """Return the best solution found as a 1-D numpy array."""
    scores = [objective_function(x) for x in initial_population]
    return initial_population[int(np.argmin(scores))]
'''

TASK_DESCRIPTION = (
    "You are tasked with solving a Mixed-Integer Nonlinear Programming (MINLP) problem using a novel "
    "metaheuristic optimization algorithm. The goal is to obtain a solution that minimizes the objective value.\n"
    "Please design a metaheuristic algorithm that can effectively solve this MINLP problem and return the optimal solution.\n"
    "Each solution is represented as a 1-dimensional numpy array.\n"
    "'initial_population' is a set of pre-initialized solutions.\n"
    "'individual_upper' and 'individual_lower' define the upper and lower bounds for the decision variables.\n"
    "'objective_function' is a Python function that can be called to compute the objective value of candidate solutions.\n"
    "'initial_population' is a 2-dimensional numpy array.\n"
    "'individual_upper' and 'individual_lower' are 1-dimensional numpy arrays, each with the same length as the solution.\n"
    "'objective_function' takes a solution as its input and returns its fitness value.\n"
    "The output 'best_solution' should be a 1-dimensional numpy array.\n"
    f"The algorithm is allowed a maximum of {MAX_EVALS:,} evaluations by calling the 'objective_function'; "
    "calls beyond that stop the run, which is then scored by the best value seen within the limit. "
    f"Each run must finish within {RUN_SECONDS} seconds."
)


class MECInstance:
    def __init__(self, S, J, Is_mean, seed):
        self.S, self.J, self.Is_mean = S, J, Is_mean
        rng = np.random.default_rng(seed)
        self.I_s = np.clip(rng.normal(Is_mean, 30, S), 10, None) * 1024 ** 3  # bytes
        self.z_S = np.array([3000, 3500, 4000, 1000])  # FLOPs/byte per application type
        self.O_S = np.array([1 / 50, 1 / 80, 1 / 150, 1 / 6])  # output/input size ratio
        self.z_s = rng.integers(0, len(self.z_S), S)
        self.d_s = self.I_s * self.z_S[self.z_s]
        self.f1_s = rng.normal(5.6e11, 1e10, S)  # device FLOPs/s
        self.f2_j = 10.1e12  # edge FLOPs/s
        self.f3 = 48.6e12  # cloud FLOPs/s
        self.pai_2 = 0.0001 / 1e8  # cloud $/FLOP
        unit_flop_en = self.pai_2 * 0.6
        self.psi_1_j = np.clip(rng.normal(unit_flop_en, unit_flop_en / 5, J), unit_flop_en * 0.9, None)
        self.qLk = 1e-10  # device J/FLOP
        self.phi2j_max = np.full(J, 1024 ** 4)  # edge memory, bytes
        self.B_j = np.full(J, 8e8)
        self.P_s = np.full(S, 0.25)
        self.P_j = np.full(J, 20)
        self.v = 3
        self.h1 = 0.99
        self.N0 = 10 ** (-20.4)
        self.Mj = np.full(J, 1e11 / 8)  # edge-cloud backhaul, bytes/s
        self.Es_max = 324000 / 2
        self.T_s_max = self.d_s / self.f1_s * 0.5
        self.penalty_param = 1000

        # Base stations on a grid over a 1000x1000 map, devices uniform; connect within 300.
        rows = int(np.ceil(np.sqrt(J)))
        cols = int(np.ceil(J / rows))
        xb, yb = np.meshgrid(np.linspace(1000 / (cols + 1), 1000 - 1000 / (cols + 1), cols),
                             np.linspace(1000 / (rows + 1), 1000 - 1000 / (rows + 1), rows))
        bases = np.stack([xb.ravel()[:J], yb.ravel()[:J]], axis=1)
        devices = np.stack([rng.uniform(0, 1000, S), rng.uniform(0, 1000, S)], axis=1)
        self.distances_stj = np.linalg.norm(devices[:, None] - bases[None], axis=-1)
        self.pi_S = [np.flatnonzero(row <= 300) for row in self.distances_stj]
        self.c_s_j = np.zeros((S, J))
        for s in range(S):
            self.c_s_j[s, rng.choice(self.pi_S[s])] = 1

        self.dim = 3 * S
        self.lower, self.upper = np.zeros(self.dim), np.ones(self.dim)

    def initial_population(self, rng):
        half = POP_SIZE // 2
        lhs = qmc.LatinHypercube(d=self.dim, rng=rng).random(POP_SIZE - half)
        return np.vstack([rng.uniform(self.lower, self.upper, (half, self.dim)),
                          qmc.scale(lhs, self.lower, self.upper)])

    def decode(self, x):
        S = self.S
        alpha = x[:S].copy()
        beta = (1 - alpha) * x[S:2 * S]
        gamma = 1 - alpha - beta
        e = np.zeros((S, self.J))
        e[np.arange(S), np.clip(np.floor(self.J * x[2 * S:3 * S]).astype(int), 0, self.J - 1)] = 1
        return alpha, beta, gamma, self.c_s_j, e

    def transmission_speed(self, c):
        share = self.B_j / np.clip(np.sum(c, axis=0), 1, None)
        noise = self.N0 * share
        gain = (self.distances_stj ** -self.v) * abs(self.h1) ** 2
        up = share * np.log2(1 + self.P_s[:, None] * gain / noise) / 8
        down = share * np.log2(1 + self.P_j * gain / noise) / 8
        return up, down

    def completion_time(self, alpha, beta, gamma, c, e):
        en_Is, cdc_Is = beta * self.I_s, gamma * self.I_s
        tau1_s = alpha * self.d_s / self.f1_s
        tau2_sj = (beta * self.d_s)[:, None] / (self.f2_j / np.clip(np.sum(e, axis=0), 1, None)) * e
        tau3_sj = (gamma * self.d_s / self.f3)[:, None] * c
        up, down = self.transmission_speed(c)
        Oa_s, Ob_s = en_Is * self.O_S[self.z_s], cdc_Is * self.O_S[self.z_s]
        tau1up = en_Is[:, None] / up * c
        hops = np.sum(np.abs(c - e), axis=1)
        M = self.Mj[np.argmax(c, axis=1)]
        tau2right_s, tau2left_s = en_Is * hops / M, Oa_s * hops / M
        tau3up_s = (1 / up + 1 / M[:, None]) * cdc_Is[:, None] * c
        tau3down_s = (Ob_s / M)[:, None] * c
        tau_down_s = (Oa_s + Ob_s)[:, None] / down * c
        edge = np.sum(tau1up + tau2_sj, axis=1) + tau2left_s + tau2right_s
        cloud = np.sum(tau3_sj + tau3up_s + tau3down_s, axis=1)
        return np.maximum(np.maximum(edge, cloud) + np.sum(tau_down_s, axis=1), tau1_s)

    def cost_and_violation(self, x):
        alpha, beta, gamma, c, e = self.decode(x)
        cost = (np.sum(self.psi_1_j * self.d_s[:, None] * beta[:, None] * e)
                + np.sum(self.pai_2 * self.d_s[:, None] * gamma[:, None] * c))
        T_s = self.completion_time(alpha, beta, gamma, c, e)
        energy = np.sum(np.maximum(self.d_s * alpha * self.qLk - self.Es_max, 0))
        memory = np.sum(np.maximum(np.sum((self.I_s * beta)[:, None] * e, 0) - self.phi2j_max, 0))
        delay = np.sum(np.maximum(T_s - self.T_s_max, 0))
        bias = np.sum(alpha + beta + gamma - 1)  # zero up to rounding; kept to match the original
        return cost, energy + memory + delay + bias

    def objective(self, x):
        cost, violation = self.cost_and_violation(x)
        return float(cost + violation * self.penalty_param)


class _Feasible(BaseException):
    pass


def feasibility_witness(inst, seed):
    """True if DE_optimized minimizing constraint violation alone reaches zero violation."""
    from mec_human_algo import DE_optimized

    def violation(x):
        v = inst.cost_and_violation(np.clip(x, inst.lower, inst.upper))[1]
        if v <= 1e-9:
            raise _Feasible
        return v
    np.random.seed(seed)
    try:
        DE_optimized(inst.initial_population(np.random.default_rng(seed)), inst.upper.copy(), inst.lower.copy(),
                     violation)
    except _Feasible:
        return True
    return False


class EvalBudgetExceeded(BaseException):
    """BaseException so a candidate's `except Exception` cannot swallow the stop."""


class RunTimeout(BaseException):
    pass


class BadSolution(Exception):
    pass


class CountedObjective:
    def __init__(self, inst, seconds=None):
        self.inst, self.calls = inst, 0
        self.best, self.best_x = np.inf, None
        self.deadline = None if seconds is None else time.monotonic() + seconds

    def __call__(self, x):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise RunTimeout
        if self.calls >= MAX_EVALS:
            raise EvalBudgetExceeded
        self.calls += 1
        x = np.clip(np.asarray(x, dtype=float), self.inst.lower, self.inst.upper)
        f = self.inst.objective(x)
        if f < self.best:
            self.best, self.best_x = f, x
        return f


def run_seed(instance_seed, i, r):
    return int(np.random.SeedSequence((instance_seed, i, r)).generate_state(1)[0])


def run_algorithm(algo, inst, seed, seconds=None):
    """One paired run: the population and the global RNG state depend only on the seed."""
    population = inst.initial_population(np.random.default_rng(seed))
    np.random.seed(seed)
    random.seed(seed)
    obj = CountedObjective(inst, seconds)
    exceeded = False
    try:
        solution = algo(population, inst.upper.copy(), inst.lower.copy(), obj)
    except EvalBudgetExceeded:
        exceeded = True
    if not exceeded:
        solution = np.asarray(solution, dtype=float)
        if solution.shape != (inst.dim,):
            raise BadSolution(f'returned shape {solution.shape}, expected ({inst.dim},)')
        if not (np.all(solution >= inst.lower) and np.all(solution <= inst.upper)):
            raise BadSolution('returned solution outside bounds')
    if obj.best_x is None:
        raise BadSolution('objective_function was never called')
    _, violation = inst.cost_and_violation(obj.best_x)
    return {'q': obj.best, 'evals': obj.calls, 'exceeded': exceeded, 'feasible': bool(violation <= 1e-9)}


class MECEvaluation(Evaluation):
    def __init__(self, split='search', seed=None, runs=3, reference=None, run_seconds=RUN_SECONDS, detailed=True,
                 instance_keys=None):
        params = SEARCH_PARAMS if split == 'search' else TEST_PARAMS
        super().__init__(template_program=TEMPLATE_PROGRAM,
                         task_description=TASK_DESCRIPTION +
                         '\nPlace any imports inside the function body; only these modules are available: '
                         f'{", ".join(ALLOWED_MODULES)}.',
                         timeout_seconds=run_seconds * len(params) * runs + 60, safe_evaluate=True,
                         fork_proc=False, exec_code=False)
        seed = DEFAULT_SEEDS[split] if seed is None else seed
        self.split, self.seed, self.runs, self.detailed = split, seed, runs, detailed
        self.run_seconds, self.params = run_seconds, params
        if instance_keys is None:
            instance_keys = json.loads(INSTANCE_FILE.read_text())[split][str(seed)]
        self.instance_keys = list(instance_keys)
        # reference[i] is q_base,i (strongest human baseline); without it scores are -log q.
        self.reference = np.ones(len(self.params)) if reference is None else np.asarray(reference, dtype=float)
        config = {'version': 3, 'task': 'mec', 'split': split, 'seed': seed, 'runs': runs,
                  'max_evals': MAX_EVALS, 'run_seconds': run_seconds, 'params': self.params, 'instance_keys': self.instance_keys,
                  'reference': self.reference.tolist()}
        self.protocol_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.instances = [MECInstance(S, J, Is_mean, seed=(seed, i, k))
                          for i, ((S, J, Is_mean), k) in enumerate(zip(self.params, self.instance_keys))]

    def baseline_program(self):
        return self.template_program

    def run_seeds(self, i):
        return [run_seed(self.seed, i, r) for r in range(self.runs)]

    def evaluate_program(self, program_str, callable_func=None, **kwargs):
        scores, q, runs = {}, {}, []
        try:
            try:
                code = validate_program(program_str, self.template_program)
            except SyntaxError as exc:
                raise _Classified('parse', exc)
            except ValueError as exc:
                raise _Classified('interface', exc)
            entry = next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
            for i, inst in enumerate(self.instances):
                qs = []
                for seed in self.run_seeds(i):
                    scope = {}
                    exec(code, scope)
                    try:
                        run = run_algorithm(scope[entry], inst, seed, self.run_seconds)
                    except RunTimeout as exc:
                        raise _Classified('timeout', exc)
                    except BadSolution as exc:
                        raise _Classified('bad_solution', exc)
                    except Exception as exc:
                        raise _Classified('runtime', exc)
                    runs.append({'instance': i, 'seed': seed, **run})
                    qs.append(run['q'])
                key = f'{self.protocol_id}:{i}'
                q[key] = float(np.mean(qs))
                scores[key] = -float(np.log(q[key] / self.reference[i]))
            result = {'score': float(np.mean(list(scores.values()))), 'instance_scores': scores,
                      'instance_q': q, 'runs': runs, 'protocol_id': self.protocol_id}
        except _Classified as exc:
            result = {'score': None, 'instance_scores': scores, 'instance_q': q, 'runs': runs,
                      'protocol_id': self.protocol_id, 'error_kind': exc.kind,
                      'error': f'{type(exc.cause).__name__}: {exc.cause}'}
        return result if self.detailed else result['score']


class _Classified(Exception):
    def __init__(self, kind, cause):
        super().__init__(kind)
        self.kind, self.cause = kind, cause
