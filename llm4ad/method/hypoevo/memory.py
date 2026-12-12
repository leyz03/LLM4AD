"""Bounded retrieval memory backed by an append-only experiment ledger.

Observed paired improvements are evidence about a change, not causal proof of
the LLM's proposed mechanism. Invalid children are retained as failure events.
An improvement is recalled as experience only when it passes the gate: an
exact one-sided Wilcoxon signed-rank test, on per-instance relative gains
minus a minimum-gain margin, below alpha. Every attempt, gated or not, stays
in the ledger.
"""
from __future__ import annotations

import difflib
import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Hypothesis:
    observation: str
    mechanism: str
    intervention: str
    prediction: str
    risk: str

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("hypothesis must be a JSON object")
        names = tuple(cls.__dataclass_fields__)
        if any(not isinstance(value.get(k), str) or not value[k].strip() for k in names):
            raise ValueError("hypothesis requires five nonempty text fields")
        if any(len(value[k]) > 2000 for k in names):
            raise ValueError('hypothesis fields are limited to 2000 characters')
        if value['prediction'] != 'mean_score_increases':
            raise ValueError("supported prediction: mean_score_increases")
        return cls(**{k: value[k].strip() for k in names})


def wilcoxon_greater_p(diffs, tolerance=1e-12):
    """Exact one-sided Wilcoxon signed-rank p that diffs are shifted above zero.

    Zeros are dropped and tied |diff| share their average rank; the null
    distribution conditions on those ranks, so ties are handled exactly.
    """
    d = [x for x in diffs if abs(x) > tolerance]
    if not d:
        return 1.0
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    ranks = [0] * len(d)  # doubled ranks keep average ranks integral
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = i + j + 2
        i = j + 1
    observed = sum(r for r, x in zip(ranks, d) if x > 0)
    counts = [1] + [0] * sum(ranks)  # counts[s]: sign patterns with doubled W+ = s
    for r in ranks:
        for total in range(len(counts) - 1 - r, -1, -1):
            counts[total + r] += counts[total]
    return sum(counts[observed:]) / 2 ** len(d)


def hodges_lehmann(values):
    """Median of Walsh averages: the effect estimate that matches the Wilcoxon test."""
    return median((values[i] + values[j]) / 2 for i in range(len(values)) for j in range(i, len(values)))


def relative_to_parent(parent_score, child_score):
    """Default unit of the margin: the paired change over the parent's magnitude. A routing
    score is minus the route length, so this is the relative route-length reduction."""
    return (child_score - parent_score) / abs(parent_score)


def paired_evidence(parent, child, tolerance=1e-9, margin=0.005, relative_gain=relative_to_parent):
    if child.get('score') is None:
        return {'status': 'invalid_child', 'delta': None, 'instance_deltas': []}
    if parent is None:
        return {'status': 'no_comparator', 'delta': None, 'instance_deltas': []}
    a, b = parent.get('instance_scores', {}), child.get('instance_scores', {})
    same_protocol = (parent.get('protocol_id') and
                     parent.get('protocol_id') == child.get('protocol_id'))
    if not same_protocol or not a or set(a) != set(b):
        return {'status': 'insufficient_evidence', 'delta': None, 'instance_deltas': []}
    deltas = [float(b[k]) - float(a[k]) for k in sorted(a)]
    if not all(math.isfinite(d) for d in deltas):
        return {'status': 'insufficient_evidence', 'delta': None, 'instance_deltas': []}
    delta = sum(deltas) / len(deltas)
    status = 'improved' if delta > tolerance else 'regressed' if delta < -tolerance else 'unchanged'
    evidence = {'status': status, 'delta': delta, 'instance_deltas': deltas,
                'wins': sum(d > tolerance for d in deltas),
                'losses': sum(d < -tolerance for d in deltas),
                'scope': 'paired search instances; mechanism not causally verified'}
    if status == 'improved':
        # Relative gains keep instances of different cost scales comparable.
        try:
            rel = [relative_gain(float(a[k]), float(b[k])) for k in sorted(a)]
        except ZeroDivisionError:
            return evidence
        evidence.update(rel_effect=hodges_lehmann(rel), margin=margin,
                        p_value=wilcoxon_greater_p([r - margin for r in rel]))
    return evidence


def passes_gate(evidence, alpha=0.05):
    """Experience = confidence (p < alpha) that the relative gain exceeds the margin."""
    return evidence['status'] == 'improved' and evidence.get('p_value', 1.0) < alpha


class ExperimentMemory:
    def __init__(self, path: Path, capacity=128, alpha=0.05, min_rel_improvement=0.005, relative_gain=None,
                 recall_unvalidated=False):
        if capacity < 1:
            raise ValueError('memory capacity must be positive')
        if not 0 < alpha <= 1 or min_rel_improvement < 0:
            raise ValueError('gate needs 0 < alpha <= 1 and min_rel_improvement >= 0')
        self.alpha, self.min_rel_improvement = alpha, min_rel_improvement
        self.relative_gain = relative_gain or relative_to_parent
        self.recall_unvalidated = recall_unvalidated
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = deque(maxlen=capacity)
        self.version = 0
        self.summary = ''
        self.summary_version = -1
        self.validated_version = -1  # version right after the latest validated record was added

    def add(self, *, child_id, parents, operator, hypothesis, child_code, result, error=None):
        parent = parents[0] if parents else None
        evidence = paired_evidence(parent.result if parent else None, result,
                                   margin=self.min_rel_improvement, relative_gain=self.relative_gain)
        record = {
            'id': child_id, 'parent_ids': [p.id for p in parents], 'operator': operator,
            'hypothesis': asdict(hypothesis) if hypothesis else None,
            'parent_score': parent.result['score'] if parent else None,
            'child_score': result.get('score'), 'protocol_id': result.get('protocol_id'),
            'evidence': evidence,
            'validated': passes_gate(evidence, self.alpha),
            'error': error or result.get('error'),
            'metadata': result.get('metadata', {}),
            'hypothesis_test_eligible': bool(hypothesis) and evidence['status'] in
                {'improved', 'regressed', 'unchanged'},
            'code_diff': ''.join(difflib.unified_diff(
                parent.code.splitlines(keepends=True) if parent else [],
                child_code.splitlines(keepends=True), fromfile='parent', tofile='child')),
        }
        # Persist before retention/selection, including failed and rejected children.
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self.records.append(record)
        self.version += 1
        if record['validated']:
            self.validated_version = self.version
        return record

    def has_new_validated(self):
        """A validated record arrived after the records the current summary was written from."""
        return self.validated_version > self.summary_version

    def retrieve(self, parent_ids=(), operator='', limit=6, include_failures=True):
        # Ungated improvements stay in the ledger but are not recalled as experience. With recall_unvalidated they
        # are, carrying validated=false: where the gate cannot open (fewer than 5 instances) the rule left the model
        # with regressions only (docs/frontieror/README.md §15.1).
        pool = [r for r in self.records
                if r['evidence']['status'] != 'improved' or r['validated'] or self.recall_unvalidated]
        if not include_failures:
            pool = [r for r in pool if r['evidence']['status'] not in {'regressed', 'invalid_child'}]
        parent_ids = set(parent_ids)
        ranked = sorted(pool, key=lambda r: (
            bool(parent_ids.intersection(r['parent_ids']) or r['id'] in parent_ids),
            r['operator'] == operator, r['id']), reverse=True)
        # Prefer a relevant contrast when one exists, rather than just top scores.
        chosen = []
        for statuses in ({'improved'}, {'regressed', 'invalid_child'}):
            if len(chosen) >= limit:
                break
            match = next((r for r in ranked if r['evidence']['status'] in statuses), None)
            if match is not None:
                chosen.append(match)
        for r in ranked:
            if len(chosen) >= limit:
                break
            if r not in chosen:
                chosen.append(r)
        # Diffs, raw programs and per-instance deltas remain on disk; retrieval has bounded text size.
        # Prompts get the paired summary (delta, wins, losses, p_value, rel_effect): 128 deltas per
        # record made up half of each prompt on tsp_eohs (cancelled job 40908362).
        return [{**{k: v for k, v in r.items() if k != 'code_diff'},
                 'evidence': {k: v for k, v in r['evidence'].items() if k != 'instance_deltas'}}
                for r in chosen]

    def update_summary(self, text, source_version):
        if text.strip():
            self.summary = text.strip()[:4000]
            self.summary_version = source_version
