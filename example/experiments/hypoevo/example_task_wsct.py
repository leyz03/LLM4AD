"""A task written from scratch for the harness: single-machine scheduling, minimise total weighted completion time.

What a new task provides (the same as for EoH):
  - template_program: the function the LLM writes, with a working (weak) implementation;
  - task_description: what the function is for;
  - an Evaluation subclass whose evaluate_program(program_str, callable_func) returns a score, higher is better.
Keep the instances in `self._datasets` (a list) and score their mean, and the harness also gets per-instance scores;
draw them from a seeded generator, and it also builds a disjoint test split (tasks.py). Initial algorithms, if any,
go in a seed-population file (config["seed_population"]).

Config entry: "wsct": {"evaluation": "example_task_wsct.py:WSCTEvaluation", "smoke": {"n_instance": 3}}

Smith's rule (order by weight / processing time) is optimal here, so a score is minus the mean gap to the optimum.
"""
from __future__ import annotations

import numpy as np

from llm4ad.base import Evaluation

template_program = '''
import numpy as np

def priority(processing_time: float, weight: float) -> float:
    """Priority of a job on a single machine; jobs run in decreasing priority.
    Args:
        processing_time: time the job occupies the machine (> 0).
        weight: importance of finishing the job early (> 0).
    Return:
        A float; higher runs earlier.
    """
    return -processing_time
'''

task_description = ('Jobs with processing times and weights run one at a time on a single machine. Design a priority '
                    'function so that running jobs in decreasing priority minimises the total weighted completion time.')


def weighted_completion(order, p, w):
    return float(np.sum(w[order] * np.cumsum(p[order])))


class WSCTEvaluation(Evaluation):
    def __init__(self, timeout_seconds=30, n_instance=16, n_jobs=50, seed=2024, **kwargs):
        super().__init__(template_program=template_program, task_description=task_description,
                         timeout_seconds=timeout_seconds)
        self.n_instance = n_instance
        rng = np.random.default_rng(seed)
        self._datasets = [(rng.uniform(1, 10, n_jobs), rng.uniform(1, 10, n_jobs)) for _ in range(n_instance)]

    def evaluate_program(self, program_str, callable_func, **kwargs):
        gaps = []
        for p, w in self._datasets:
            keys = np.array([float(callable_func(float(a), float(b))) for a, b in zip(p, w)])
            if not np.all(np.isfinite(keys)):
                return None
            cost = weighted_completion(np.argsort(-keys, kind='stable'), p, w)
            best = weighted_completion(np.argsort(-(w / p), kind='stable'), p, w)
            gaps.append(cost / best - 1)
        return -float(np.mean(gaps))
