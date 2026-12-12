"""Offline checks of the EoH-S TSP protocol (seeds/tsp_eohs.json, TSPSetEvaluation)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from evaluation import TSPSetEvaluation
from llm4ad.method.hypoevo import HypoEvo
from llm4ad.method.hypoevo.memory import paired_evidence
from run_experiment import FakeLLM


def test_splits_match_the_paper():
    search, test = TSPSetEvaluation('search'), TSPSetEvaluation('test')
    assert len(search.data) == 128 and 10 <= min(search.sizes) and max(search.sizes) <= 200
    assert sorted(set(test.sizes)) == [50, 100, 200, 500] and len(test.data) == 64
    assert search.protocol_id != test.protocol_id


def test_gap_to_lkh_is_scored_per_instance():
    ev = TSPSetEvaluation('test')
    result = ev.evaluate_program(ev.baseline_program())
    gaps = -np.array([result['instance_scores'][k] for k in sorted(result['instance_scores'])])
    # LKH is near-optimal, so nearest neighbour sits well above it on every instance.
    assert (gaps > 0).all() and 0.15 < gaps.mean() < 0.35
    assert result['score'] == -gaps.mean() and set(result['gap_by_size']) == {50, 100, 200, 500}


def test_invalid_heuristic_is_rejected():
    ev = TSPSetEvaluation('search')
    bad = ev.baseline_program().replace('return int(', 'return -1 + 0 * int(')
    assert ev.evaluate_program(bad)['score'] is None


def gaps(gap, n=16):
    return {'score': -gap, 'instance_scores': {f'p:{i:03d}': -gap for i in range(n)}, 'protocol_id': 'p'}


def test_experience_margin_is_relative_to_tour_length():
    unit = TSPSetEvaluation.relative_gain
    assert unit(-0.25, -0.20) == pytest.approx(0.04)  # tour 1.25 * LKH -> 1.20 * LKH
    # Gap 0.25 -> 0.2485 is 0.6% of the gap but 0.12% of the tour: below the 0.5% margin.
    assert paired_evidence(gaps(0.25), gaps(0.2485))['p_value'] < 0.05  # the gap-relative default admits it
    assert paired_evidence(gaps(0.25), gaps(0.2485), relative_gain=unit)['p_value'] == 1.0
    assert paired_evidence(gaps(0.25), gaps(0.24), relative_gain=unit)['p_value'] < 0.05  # tour -0.8%


def test_hypoevo_takes_the_margin_unit_from_the_task(tmp_path):
    ev = TSPSetEvaluation('search')
    method = HypoEvo(FakeLLM(ev), ev, tmp_path, max_calls=1)
    assert method.memory.relative_gain is TSPSetEvaluation.relative_gain
