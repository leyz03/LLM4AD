"""Paired TSP/CVRP constructive benchmarks with independent search/test data.

Uses LLM4AD's published task interfaces and uniform random instance family,
not TSPLIB/CVRPLIB or a claim of known-optimum gaps. All methods share this
stricter evaluator. Evaluation is process-isolated by SecureEvaluator; it is
not an OS security sandbox.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from llm4ad.base import Evaluation, SampleTrimmer
from llm4ad.method.hypoevo.hypoevo import ALLOWED_MODULES, validate_program

# Methods extract candidates with SampleTrimmer; recover only imports this harness accepts.
SampleTrimmer.hoistable_modules = frozenset(ALLOWED_MODULES)


def fix_cvrp_template(template_program):
    """Upstream annotates rest_capacity as an array, but the harness passes the scalar
    remaining capacity; models that trusted the annotation indexed it and crashed."""
    for old, new in [('rest_capacity: np.ndarray', 'rest_capacity: int'),
                     ('rest_capacity: rest capacity of vehicle',
                      'rest_capacity: remaining capacity of the current vehicle (a scalar int)')]:
        if template_program.count(old) != 1:
            raise ValueError(f'upstream CVRP template changed; expected one {old!r}')
        template_program = template_program.replace(old, new)
    return template_program


def integer_action(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError('action must be an integer node ID')
    return int(value)


class RoutingEvaluation(Evaluation):
    def __init__(self, task='tsp', size=50, instances=16, seed=2024,
                 capacity=40, timeout=30, split='search', detailed=True, probe_every=None):
        if task not in ('tsp', 'cvrp') or size < 3 or instances < 1 or capacity < 9:
            raise ValueError('invalid routing configuration')
        # Read the upstream literal task definitions without importing its
        # package __init__, which eagerly loads plotting/evaluation dependencies.
        path = Path(__file__).resolve().parents[3] / 'llm4ad/task/optimization' / f'{task}_construct/template.py'
        definitions = {}
        for statement in ast.parse(path.read_text()).body:
            if isinstance(statement, ast.Assign):
                for name in statement.targets:
                    if isinstance(name, ast.Name) and name.id in {'template_program', 'task_description'}:
                        definitions[name.id] = ast.literal_eval(statement.value)
        template_program = definitions['template_program']
        if task == 'cvrp':
            template_program = fix_cvrp_template(template_program)
        task_description = definitions['task_description']
        # validate_program enforces the module allowlist; stating it here lets every method see it.
        super().__init__(template_program=template_program,
                         task_description=task_description +
                         '\nReturn an integer from the provided feasible unvisited nodes. '
                         'For CVRP, depot 0 is also allowed when not already at the depot. '
                         'Do not modify input arrays. Evaluation score is negative mean tour length. '
                         'Place any imports inside the function body; only these modules are available: '
                         f'{", ".join(ALLOWED_MODULES)}.',
                         timeout_seconds=timeout, safe_evaluate=True, fork_proc=False,
                         exec_code=False)
        self.task, self.size, self.instances = task, size, instances
        self.seed, self.capacity, self.split, self.detailed = seed, capacity, split, detailed
        # Behaviour probe: with probe_every=k the result also carries the routes built on instances 0, k, 2k, ...
        # (`probe_tours`), for behaviour-based niching. Scores and protocol_id do not change.
        self.probe_every = probe_every
        config = {'version': 1, 'task': task, 'size': size, 'instances': instances,
                  'seed': seed, 'capacity': capacity, 'split': split}
        self.protocol_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        rng = np.random.default_rng(seed)
        self.data = []
        for i in range(instances):
            n = size + (task == 'cvrp')
            coordinates = rng.random((n, 2))
            distance = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
            demands = rng.integers(1, 10, size=n)
            demands[0] = 0
            self.data.append((distance, demands))

    def baseline_program(self):
        tree = ast.parse(self.template_program)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        fn.body = ast.parse('return int(unvisited_nodes[np.argmin(distance_matrix[current_node, unvisited_nodes])])').body
        return ast.unparse(tree) + '\n'

    @staticmethod
    def readonly(a):
        result = a.copy()
        result.flags.writeable = False
        return result

    def run_instance(self, fn, distance, demands, routes=None):
        """Minus the route length; the route is appended to `routes` when given."""
        remaining = set(range(1, len(distance)))
        current, capacity = 0, self.capacity
        route = [0]
        # A valid CVRP construction needs at most one depot return per customer.
        for _ in range(2 * len(distance)):
            if not remaining:
                route.append(0)
                break
            feasible = sorted(n for n in remaining if self.task == 'tsp' or demands[n] <= capacity)
            if not feasible:
                if current == 0:
                    raise ValueError('infeasible demands')
                route.append(0)
                current, capacity = 0, self.capacity
                continue
            nodes = np.array(feasible, dtype=int)
            # Match TSP's nearest-first input convention in the upstream task.
            if self.task == 'tsp':
                nodes = nodes[np.argsort(distance[current, nodes], kind='stable')]
                node = fn(current, 0, self.readonly(nodes), self.readonly(distance))
            else:
                node = fn(current, 0, self.readonly(nodes), capacity,
                          self.readonly(demands), self.readonly(distance))
            node = integer_action(node)
            if self.task == 'cvrp' and node == 0:
                if current == 0:
                    raise ValueError('repeated depot without progress')
                current, capacity = 0, self.capacity
                route.append(0)
                continue
            if node not in feasible:
                raise ValueError('infeasible, duplicate, or out-of-range node')
            remaining.remove(node)
            if self.task == 'cvrp':
                capacity -= int(demands[node])
                if capacity < 0:
                    raise ValueError('capacity violation')
            route.append(node)
            current = node
        if remaining or route[-1] != 0:
            raise ValueError('incomplete route')
        length = float(sum(distance[a, b] for a, b in zip(route, route[1:])))
        if not np.isfinite(length) or length <= 0:
            raise ValueError('nonfinite or nonpositive tour cost')
        if routes is not None:
            routes.append([int(n) for n in route])
        return -length

    def probes(self, i, probe):
        return probe if probe is not None and i % self.probe_every == 0 else None

    def with_probe(self, result, probe):
        if probe is not None and result['score'] is not None:
            result['probe_tours'] = probe
        return result

    def evaluate_program(self, program_str, callable_func=None, **kwargs):
        scores = {}
        try:
            code = validate_program(program_str, self.template_program)
            # Fresh globals and seeds per instance prevent cross-instance state leakage.
            entry = next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
            probe = [] if self.probe_every else None
            for i, (distance, demands) in enumerate(self.data):
                np.random.seed(self.seed + i)
                random.seed(self.seed + i)
                scope = {}
                exec(code, scope)
                scores[f'{self.protocol_id}:{i}'] = self.run_instance(scope[entry], distance, demands,
                                                                      self.probes(i, probe))
            result = self.with_probe({'score': float(np.mean(list(scores.values()))),
                                      'instance_scores': scores, 'protocol_id': self.protocol_id}, probe)
        except Exception as exc:
            result = {'score': None, 'instance_scores': scores, 'protocol_id': self.protocol_id,
                      'error': f'{type(exc).__name__}: {exc}'}
        return result if self.detailed else result['score']


class TSPSetEvaluation(RoutingEvaluation):
    """EoH-S's TSP protocol (Liu et al., AAAI 2026): search on 128 clustered instances with 10-200 cities,
    test on uniform instances with 50-500 cities, each scored by its gap to the LKH tour length.
    Instances and LKH lengths come from seeds/tsp_eohs.json (built by tsp_eohs_data.py). The step-by-step
    construction is RoutingEvaluation's TSP one; an instance scores -gap, and the score is the mean."""
    DATA = Path(__file__).resolve().parent / 'seeds/tsp_eohs.json'

    def __init__(self, split='search', timeout=120, detailed=True, probe_every=None):
        super().__init__(task='tsp', size=3, instances=1, seed=0, timeout=timeout, split=split, detailed=detailed,
                         probe_every=probe_every)
        raw = self.DATA.read_bytes()
        rows = json.loads(raw)[split]
        self.data, self.lkh, self.sizes = [], [], []
        for row in rows:
            coords = np.array(row['coords'])
            self.data.append((np.linalg.norm(coords[:, None] - coords[None], axis=-1), None))
            self.lkh.append(row['lkh'])
            self.sizes.append(len(coords))
        config = {'version': 1, 'task': 'tsp_eohs', 'split': split, 'data_sha256': hashlib.sha256(raw).hexdigest()}
        self.protocol_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def relative_gain(parent_score, child_score):
        """Relative tour-length reduction, the unit of HypoEvo's experience margin (as on budget150).
        An instance scores -gap, so its tour is LKH * (1 - score); a gap-relative margin would admit
        gains near 0.1% of tour length."""
        return (child_score - parent_score) / (1 - parent_score)

    def evaluate_program(self, program_str, callable_func=None, **kwargs):
        scores = {}
        try:
            code = validate_program(program_str, self.template_program)
            entry = next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
            probe = [] if self.probe_every else None
            for i, ((distance, _), length) in enumerate(zip(self.data, self.lkh)):
                np.random.seed(i)
                random.seed(i)
                scope = {}
                exec(code, scope)
                tour = -self.run_instance(scope[entry], distance, None, self.probes(i, probe))
                scores[f'{self.protocol_id}:{i:03d}'] = -(tour - length) / length
            gaps = -np.array(list(scores.values()))
            result = self.with_probe(
                {'score': float(-gaps.mean()), 'instance_scores': scores, 'protocol_id': self.protocol_id,
                 'gap_by_size': {int(n): float(gaps[np.array(self.sizes) == n].mean()) for n in sorted(set(self.sizes))}
                 if self.split == 'test' else None}, probe)
        except Exception as exc:
            result = {'score': None, 'instance_scores': scores, 'protocol_id': self.protocol_id,
                      'error': f'{type(exc).__name__}: {exc}'}
        return result if self.detailed else result['score']
