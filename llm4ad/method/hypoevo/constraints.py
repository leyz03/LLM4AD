"""Hard constraints on what may enter the population and what may become the champion (docs/frontieror/README.md §15).

The harness enforces them in code; prompts only carry the evidence. An evaluation supports them when its result has
    result['instances'] = {name: {'status', 'score', 'objective', 'message', 'wall_s', 'solution'}}
with status 'ok' for a run the checker accepted, and when evaluate_program takes instances=[names] and limit_scale=x.

  G2  a program that fails on any instance does not enter the population; it goes back to the model with the checker's
      words, at most `repairs` times. An instance that at least `unsolved_after` distinct programs of the run failed and
      none solved is 'unsolved': a failure there does not block entry (ranking still counts it). Without this rule one
      instance nobody solves in the time limit kept every new program out (hoffman1993, 2026-12-11)
  G3  a program whose result on an instance stays at the same value, worse than a solution known to be feasible, when
      its time limit changes is not short of search: a rule in it excludes the better solution. Nothing is rejected
      (every program of a population may share the flaw); the gap becomes a 'counterexample' step
  G4  a new champion is measured twice and must beat the old one on instances the search does not score on, with no
      failure; one lucky evaluation cannot promote a program
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import fmean

from .memory import wilcoxon_greater_p


@dataclass
class Constraints:
    confirm: object = None  # an evaluation on instances the search never scores on; None: G4 only measures twice
    known: dict = field(default_factory=dict)  # {instance: {'score', 'objective', 'solution' (or None), 'source'}}
    repairs: int = 2
    unsolved_after: int = 3  # distinct failing programs, and no accepted run, that make an instance unsolved; 0: off
    gap: float = 0.002  # score difference to the best known solution that counts as a gap
    gap_attempts: int = 3  # counterexample steps per gap of one champion
    probe_scale: float = 0.2  # factor on the time limit of G3's second run
    alpha: float = 0.05
    confirm_block: int = 12  # confirmation instances used per challenge, taken in turn
    max_example_chars: int = 24000  # an instance or solution longer than this is not shown to the model


def weighted_score(result):
    """The mean of the instances' scores with the task's weights (result['instance_weights'], by instance name), as the
    task computed result['score']; the plain mean when it gives none or no weight in total."""
    runs, weights = result['instances'], result.get('instance_weights')
    total = sum(weights.get(n, 1.0) for n in runs) if weights else 0.0
    if total <= 0:
        return fmean(r['score'] for r in runs.values())
    return sum(weights.get(n, 1.0) * r['score'] for n, r in runs.items()) / total


def size(run):
    """' (large: n=200)' for a run whose task gave the instance's size class and dimensions, else ''."""
    if not run.get('size'):
        return ''
    return f" ({run['size']}" + (f": {run['dims']})" if run.get('dims') else ')')


def failures(result):
    """{instance: run} of the runs that were not accepted."""
    return {n: r for n, r in (result.get('instances') or {}).items() if r['status'] != 'ok'}


def failure_report(result, limit=4, unsolved=()):
    """The evidence a repair request gets: what went wrong on which instance, in the checker's or Python's words.
    Failures on unsolved instances (no program of the run has solved them) come last and are named as such."""
    if result.get('score') is None:
        return f"The program was rejected before it ran, or its evaluation did not finish: {result.get('error')}"
    runs, failed = result['instances'], failures(result)
    hard = [n for n in failed if n in unsolved]
    failed = {**{n: r for n, r in failed.items() if n not in unsolved}, **{n: failed[n] for n in hard}}
    lines = [f'{len(failed)} of {len(runs)} instances failed. One failure is enough for a program to be rejected.']
    if hard:
        lines[0] = (f'{len(failed)} of {len(runs)} instances failed. A failure on {", ".join(hard)} does not reject a '
                    'program, because no program has solved it yet; any other failure does.')
    for name, r in list(failed.items())[:limit]:
        lines.append(f"- {name}{size(r)}: {r['status']} after {r['wall_s']:.1f} s. {r['message'].strip()[-900:]}")
    if len(failed) > limit:
        lines.append(f'- and {len(failed) - limit} more')
    passed = [n for n in runs if n not in failed]
    if passed:
        lines.append('Instances it solved: ' + ', '.join(passed[:20]))
    return '\n'.join(lines)


def merge(first, again, weight=1):
    """Mean of `weight` earlier evaluations (first) and a new one, per instance. A failure in any of them stays."""
    mean = lambda a, b: (a * weight + b) / (weight + 1)
    merged = {**again, 'evaluations': weight + 1}
    merged['instance_scores'] = {k: mean(v, again['instance_scores'][k]) for k, v in first['instance_scores'].items()}
    merged['score'] = fmean(merged['instance_scores'].values())
    merged['instances'] = {}
    for n, old in first['instances'].items():
        new = again['instances'][n]
        run = old if old['status'] != 'ok' else new
        merged['instances'][n] = {**run, 'score': mean(old['score'], new['score'])}
    if merged['instances'] and len(merged['instances']) == len(merged['instance_scores']):
        merged['score'] = weighted_score(merged)
    merged['feasible_instances'] = sum(r['status'] == 'ok' for r in merged['instances'].values())
    return merged


class BestKnown:
    """The best accepted solution per instance: given ones first, then whatever the run's own programs find."""

    def __init__(self, known=None):
        self.best = {n: dict(k) for n, k in (known or {}).items()}

    def update(self, source, result):
        """Takes the solutions out of the result (logs and memory keep scores only) and keeps the better ones."""
        for name, run in (result.get('instances') or {}).items():
            solution = run.pop('solution', None)
            if run['status'] != 'ok':
                continue
            have = self.best.get(name)
            if (have is None or run['score'] > have['score'] + 1e-9 or
                    (have.get('solution') is None and solution is not None and run['score'] >= have['score'] - 1e-9)):
                self.best[name] = {'score': run['score'], 'objective': run['objective'], 'solution': solution,
                                   'source': source}

    def gaps(self, result, tolerance):
        """Instances where the result is worse than the best known solution, largest gap first."""
        found = [{'instance': n, 'score': r['score'], 'objective': r['objective'], 'best_score': self.best[n]['score'],
                  'best_objective': self.best[n]['objective'], 'has_solution': self.best[n].get('solution') is not None}
                 for n, r in (result.get('instances') or {}).items()
                 if r['status'] == 'ok' and n in self.best and self.best[n]['score'] - r['score'] > tolerance]
        return sorted(found, key=lambda g: g['score'] - g['best_score'])


def mark_stuck(gaps, probe, tolerance=1e-6):
    """G3: a gap is structural when the run at another time limit ends at the same score."""
    for g in gaps:
        run = (probe.get('instances') or {}).get(g['instance'])
        g['probe_score'] = run['score'] if run and run['status'] == 'ok' else None
        g['stuck'] = g['probe_score'] is not None and abs(g['probe_score'] - g['score']) <= tolerance
        g['own_solution'] = run.get('solution') if run else None
    return gaps


def verdict(champion, challenger, alpha=0.05):
    """G4 on two results for the same confirmation instances: whether the challenger replaces the champion."""
    if challenger.get('score') is None or failures(challenger):
        return {'replace': False, 'reason': 'challenger_failed'}
    if champion.get('score') is None:
        return {'replace': False, 'reason': 'champion_not_measured'}
    if failures(champion):
        return {'replace': True, 'reason': 'champion_failed'}
    diffs = [challenger['instances'][n]['score'] - r['score'] for n, r in champion['instances'].items()]
    p = wilcoxon_greater_p(diffs)
    better = fmean(diffs) > 0 and p < alpha
    return {'replace': better, 'reason': 'better' if better else 'not_significantly_better',
            'mean_difference': fmean(diffs), 'p_value': p, 'instances': len(diffs),
            'wins': sum(d > 1e-9 for d in diffs), 'losses': sum(d < -1e-9 for d in diffs)}


def profile(result, known, limit=30):
    """A program's result per instance, for the prompt: the total score alone does not say where it loses."""
    lines = []
    for name, r in list((result.get('instances') or {}).items())[:limit]:
        best = known.best.get(name)
        lines.append(f"- {name}{size(r)}: " + (f"objective {r['objective']:g}, score {r['score']:.4f}" if r['status'] == 'ok'
                                      else f"{r['status']}") +
                     (f", best known solution scores {best['score']:.4f}" if best else ''))
    return '\n'.join(lines)
