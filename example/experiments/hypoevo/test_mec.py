"""Offline checks of the MEC evaluator protocol (PLAN_niching.md §4.4)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from mec import MAX_EVALS, BadSolution, MECEvaluation, MECInstance, run_algorithm

INST = MECInstance(3, 16, 150, seed=0)


def test_cap_is_enforced_and_scored_best_so_far():
    def greedy(pop, up, low, f):
        while True:  # never stops on its own; even `except Exception` must not swallow the cap
            try:
                f(np.random.uniform(low, up))
            except Exception:
                pass
    run = run_algorithm(greedy, INST, 1)
    assert run['exceeded'] and run['evals'] == MAX_EVALS and np.isfinite(run['q'])


def test_paired_runs_share_population():
    seen = []
    run_algorithm(lambda pop, up, low, f: seen.append(pop.copy()) or f(pop[0]) * 0 + pop[0], INST, 7)
    run_algorithm(lambda pop, up, low, f: seen.append(pop.copy()) or f(pop[0]) * 0 + pop[0], INST, 7)
    assert np.array_equal(*seen)


def test_out_of_bounds_query_is_clipped():
    run = run_algorithm(lambda pop, up, low, f: (f(np.full_like(up, 5.0)), up)[1], INST, 1)
    assert run['q'] == INST.objective(INST.upper) and run['q'] >= 0


@pytest.mark.parametrize('algo, kind', [
    ('def algo(initial_population, individual_upper, individual_lower, objective_function):\n    return initial_population[0][:2]\n', 'bad_solution'),
    ('def algo(initial_population, individual_upper, individual_lower, objective_function):\n    return initial_population[0]\n', 'bad_solution'),
    ('def algo(initial_population, individual_upper, individual_lower):\n    return 0\n', 'interface'),
    ('def algo(initial_population, individual_upper, individual_lower, objective_function):\n    return 1/0\n', 'runtime'),
    ('def algo(:\n', 'parse'),
])
def test_failures_are_classified(algo, kind):
    assert MECEvaluation('search', runs=1).evaluate_program(algo)['error_kind'] == kind
