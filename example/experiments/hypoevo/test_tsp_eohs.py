"""Offline checks of the EoH-S TSP protocol (seeds/tsp_eohs.json, TSPSetEvaluation)."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from evaluation import TSPSetEvaluation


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
