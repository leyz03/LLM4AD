"""Per-offspring similarity and partition log for PartEvo niches (example/experiments/hypoevo/PLAN_niching.md §1).

Off unless PartEvo gets `niche_log_path`. Each line of the JSONL file is one event:
- cluster_init: niche members, their pairwise similarity, the feature type, and the KMeans labels;
- offspring: every valid offspring after clustering, with its similarity to every niche member present
  when it arrived, what registration did with it, and the niches afterwards;
- recluster: membership before, the new-cluster -> niche-id mapping, members dropped by niche capacity, and the
  niches afterwards (only with ClusterManager.recluster_every).
When functions carry probe tours (behaviour.py), init and offspring events also log `tour_similarity`, the
tour-edge Jaccard in the same layout as the CodeBLEU `similarity`.
Every member was compared with all members present when it entered, so pairwise similarity between any
two members alive at the same time can be rebuilt offline from the log.
Similarity is CodeBLEU's 0.5 * syntax + 0.5 * dataflow match, the quantity behind the 'ast' feature. CodeBLEU
is asymmetric; the code that sorts first as a string is passed as the reference so a pair always gets one value.
"""
from __future__ import annotations

import json
from pathlib import Path

from codebleu import calc_codebleu

from .behaviour import tour_similarity


def codebleu_similarity(reference: str, candidate: str) -> float:
    r = calc_codebleu([reference], [candidate], lang='python', weights=(0.25, 0.25, 0.25, 0.25), tokenizer=None)
    return 0.5 * r['syntax_match_score'] + 0.5 * r['dataflow_match_score']


class NicheLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def similarity(self, a, b) -> float:
        ka, kb = a.to_code_without_docstring(), b.to_code_without_docstring()
        if ka == kb:
            return 1.0
        key = (ka, kb) if ka < kb else (kb, ka)
        if key not in self._cache:
            self._cache[key] = codebleu_similarity(*key)
        return self._cache[key]

    def similarities(self, func, units) -> dict:
        return {int(c): {int(ind.function.sample_num): self.similarity(func, ind.function) for ind in unit.population}
                for c, unit in units.items()}

    @staticmethod
    def tour_similarities(func, units):
        if not getattr(func, 'behaviour', None):
            return None
        return {int(c): {int(ind.function.sample_num): tour_similarity(func, ind.function) for ind in unit.population}
                for c, unit in units.items()}

    @staticmethod
    def state(units) -> dict:
        out = {}
        for c, unit in units.items():
            best = unit.get_best_individual()
            out[int(c)] = {'members': [int(ind.function.sample_num) for ind in unit.population],
                           'size': len(unit), 'best': None if best is None else best.function.score,
                           'non_improvement': unit.cumulative_Non_improvement_count}
        return out

    def cluster_init(self, funcs, labels, units, feature_type):
        self._write({'event': 'cluster_init', 'feature_type': list(feature_type),
                     'sample_nums': [int(f.sample_num) for f in funcs],
                     'labels': [int(l) for l in labels],
                     'similarity': [[self.similarity(a, b) for b in funcs] for a in funcs],
                     'tour_similarity': [[tour_similarity(a, b) for b in funcs] for a in funcs]
                     if all(getattr(f, 'behaviour', None) for f in funcs) else None,
                     'niches': self.state(units)})

    def recluster(self, before, mapping, dropped, units, feature_type):
        self._write({'event': 'recluster', 'feature_type': list(feature_type), 'before': before,
                     'mapping': {int(k): int(v) for k, v in mapping.items()}, 'dropped': dropped,
                     'niches': self.state(units)})

    def offspring(self, func, from_niche, outcome, similarity, units, tour_similarity=None):
        parents = [int(p) for p in getattr(func, 'parents', [])]
        self._write({'event': 'offspring', 'sample_num': int(func.sample_num),
                     'operator': getattr(func, 'operator', None), 'parents': parents,
                     'primary_parent': parents[0] if parents else None,
                     'from_niche': None if from_niche is None else int(from_niche),
                     'score': func.score, 'outcome': outcome, 'similarity': similarity,
                     'tour_similarity': tour_similarity, 'niches': self.state(units)})

    def _write(self, event):
        with self.path.open('a') as f:
            f.write(json.dumps(event) + '\n')
