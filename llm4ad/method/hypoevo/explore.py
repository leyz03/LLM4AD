"""Explore steps (docs/hypoevo-exploration/README.md §3.2, §4.2): when to explore, whom to show, what to add.

Each explore step is one LLM call, like a cross step. Its forms differ in the parents and the extra context:

  assumption (X1)  parent 0 = population best, for reference only; adds the population's concepts and the recent
                   edits that changed no decision. Asks for an algorithm that breaks an assumption they all share.
  gap (X2)         parent 0 = best, parent 1 = the member that does best on the instances where the best is weakest;
                   adds those instances' scores. Asks for an algorithm aimed at them.
  distant (X3)     the two members, among those scoring at least the population median, whose per-instance results
                   differ most. Asks to combine their core mechanisms.
  different        single-form control, like EoH's e1: parent 0 = best plus the population's concepts. Asks for an
                   algorithm fundamentally different from all of them.

'diverse' picks one of the first three uniformly at random each explore step; 'single' always uses 'different'.
gap and distant need two members; with one they fall back to assumption.

Trigger T2 (values fixed in advance, never tuned during a run): explore when at least 4 of the last 6 valid
children had exactly their primary parent's behaviour, or the best has not improved for 15 LLM calls; after an
explore step at least 3 other steps; one explore step is forced after 12 steps without; explore steps never exceed
40% of steps.
"""
from __future__ import annotations

from collections import deque
from statistics import median

import numpy as np

FORMS = {'diverse': ('assumption', 'gap', 'distant'), 'single': ('different',)}


class ExploreTrigger:
    def __init__(self, neutral_window=6, neutral_min=4, stall_calls=15, cooldown=3, force_after=12, max_share=0.4):
        self.neutral_min, self.stall_calls = neutral_min, stall_calls
        self.cooldown, self.force_after, self.max_share = cooldown, force_after, max_share
        self.recent = deque(maxlen=neutral_window)  # one flag per valid child: same behaviour as its primary parent
        self.steps = self.explores = 0
        self.since_explore = 0  # steps since the last explore step, or since the start

    def decide(self, calls_since_improvement):
        """The reason to make the next step an explore step, or None."""
        if self.explores and self.since_explore < self.cooldown:
            return None
        if self.explores + 1 > self.max_share * (self.steps + 1):
            return None
        if self.since_explore >= self.force_after:
            return 'forced'
        if len(self.recent) == self.recent.maxlen and sum(self.recent) >= self.neutral_min:
            return 'neutral'
        if calls_since_improvement >= self.stall_calls:
            return 'stall'
        return None

    def record(self, explored, neutral):
        """After every step; neutral is None for an invalid child."""
        self.steps += 1
        self.explores += explored
        self.since_explore = 0 if explored else self.since_explore + 1
        if neutral is not None:
            self.recent.append(bool(neutral))


def profiles(members):
    """Per-instance scores (rows: members) and the same scaled by each instance's range over the members, 0 for the
    worst member and 1 for the best; an instance where all members are equal is 0 for all. Falls back to the scalar
    score when the members share no per-instance split."""
    shared = set.intersection(*(set(m.result.get('instance_scores') or ()) for m in members))
    keys = sorted(shared)
    if keys:
        raw = np.array([[m.result['instance_scores'][k] for k in keys] for m in members], dtype=float)
    else:
        keys, raw = ['score'], np.array([[m.score] for m in members], dtype=float)
    low, high = raw.min(axis=0), raw.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    return keys, raw, (raw - low) / span


def _fmt(x):
    return f'{x:.6g}'


def overview(members, limit=300):
    rows = sorted(members, key=lambda m: m.score, reverse=True)
    return '\n'.join(f'id={m.id} score={_fmt(m.score)} niche={m.niche}: {m.concept[:limit]}' for m in rows)


def gap_parents(members, best):
    """Parent 0 = best, parent 1 = the member doing best on best's weakest instances, and a text profile. Weakest =
    smallest margin of the best over the strongest other member (negative where it loses), at most a quarter of the
    instances (1-8)."""
    keys, raw, z = profiles(members)
    b = next(i for i, m in enumerate(members) if m.id == best.id)
    others = [i for i in range(len(members)) if i != b]
    margin = z[b] - z[others].max(axis=0)
    weak = list(np.argsort(margin, kind='stable')[:max(1, min(8, len(keys) // 4))])
    helper = max(others, key=lambda i: (z[i, weak].sum(), members[i].score))
    lines = [f'Search instances: {len(keys)}. Parent 0 scores higher on {int((raw[b] > raw[helper]).sum())}, '
             f'parent 1 on {int((raw[helper] > raw[b]).sum())}, equal on {int((raw[b] == raw[helper]).sum())}.',
             "Parent 0's weakest instances (score of parent 0 / parent 1 / best member on the instance):"]
    lines += [f'  instance {i}: {_fmt(raw[b, i])} / {_fmt(raw[helper, i])} / {_fmt(raw[:, i].max())}' for i in weak]
    return [members[b], members[helper]], '\n'.join(lines)


def distant_parents(members):
    """The pair with the largest mean range-scaled per-instance difference, among members scoring at least the
    median (all members if fewer than two do); the better one is parent 0."""
    cut = median(m.score for m in members)
    pool = [m for m in members if m.score >= cut]
    pool = pool if len(pool) >= 2 else list(members)
    keys, raw, z = profiles(pool)
    pairs = [(float(np.abs(z[i] - z[j]).mean()), i, j) for i in range(len(pool)) for j in range(i + 1, len(pool))]
    distance, i, j = max(pairs, key=lambda p: (p[0], -p[1], -p[2]))
    if pool[j].score > pool[i].score:
        i, j = j, i
    text = (f'Mean range-scaled per-instance difference between parents 0 and 1: {distance:.3f} (0 = identical results, '
            f'1 = opposite extremes on every instance). Parent 0 scores higher on {int((raw[i] > raw[j]).sum())} of '
            f'{len(keys)} search instances, parent 1 on {int((raw[j] > raw[i]).sum())}.')
    return [pool[i], pool[j]], text


def explore_parents(form, members, best, neutral_edits):
    """(form actually used, parents, extra context sections as (title, text))."""
    if form in ('gap', 'distant') and len(members) < 2:
        form = 'assumption'
    if form == 'gap':
        parents, text = gap_parents(members, best)
        return form, parents, [('INSTANCE PROFILE', text)]
    if form == 'distant':
        parents, text = distant_parents(members)
        return form, parents, [('BEHAVIOUR DIFFERENCE', text)]
    extra = [('POPULATION OVERVIEW (concepts of all current members, best first)', overview(members))]
    if form == 'assumption':
        extra.append(('EDITS THAT CHANGED NO DECISION (child scored exactly like its parent on every search instance)',
                      '\n'.join(neutral_edits) if neutral_edits else 'none recorded yet'))
    return form, [best], extra
