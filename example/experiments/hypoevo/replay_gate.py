"""Offline replay of the experience gate on finished HypoEvo-family runs.

Recomputes each trial's paired search evidence with the current memory code,
applies the gate (one-sided Wilcoxon on relative gains minus a margin, p < alpha),
then re-checks every improved trial on the held-out test instances already
cached by diagnose.py. It never calls an LLM and never evaluates new programs;
held-out scores are an analysis only and never feed back into search. A gate
used during search must be confirmed on a separate validation split, not on test.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from diagnose import HYPO_METHODS, OfflineScores, read_jsonl
from run_experiment import task_for
from llm4ad.method.hypoevo.memory import paired_evidence, passes_gate


def binom_tail(n, k, q):
    return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def sign_test_power(n, q, alpha):
    """Power of the one-sided exact sign test with n untied instances and win rate q."""
    k = next((k for k in range(n + 1) if binom_tail(n, k, 0.5) < alpha), None)
    return 0.0 if k is None else binom_tail(n, k, q)


def replay_run(config, run_dir, task, scores, alpha, min_rel):
    seed_code = task_for(config, task, 'search').baseline_program()
    seed = {'code': seed_code, 'search': scores.get(task, 'search', seed_code)}
    by_id = {0: seed}
    for c in read_jsonl(run_dir / 'candidates.jsonl'):
        by_id[c['id']] = {'code': c['code'], 'search': c['result']}
    rows, skipped = [], 0
    for t in read_jsonl(run_dir / 'trials.jsonl'):
        child, parent = by_id.get(t['id']), by_id.get(t['parent_ids'][0]) if t['parent_ids'] else None
        if child is None or parent is None or parent['search'] is None:
            # e.g. the seed's code changed since the run, so its cached scores are gone.
            skipped += t['evidence']['status'] == 'improved'
            continue
        search = paired_evidence(parent['search'], child['search'], margin=min_rel)
        if search['status'] != 'improved':
            continue
        # Held-out check asks only whether the child improves at all (no margin).
        test = paired_evidence(scores.get(task, 'test', parent['code']) or {},
                               scores.get(task, 'test', child['code']) or {'score': None}, margin=0.0)
        rows.append({'id': t['id'], 'gated': passes_gate(search, alpha),
                     'search_p': search['p_value'], 'test': test})
    return rows, skipped


def summarize(rows, alpha):
    held = [r['test'] for r in rows if r['test'].get('instance_deltas')]
    rate = lambda pred: f"{sum(map(pred, held))}/{len(held)}" if held else '—'
    win_rates = [t['wins'] / (t['wins'] + t['losses']) for t in held if t['wins'] + t['losses']]
    return (len(rows), rate(lambda t: t['status'] == 'improved'), rate(lambda t: t.get('p_value', 1.0) < alpha),
            f'{median(win_rates):.2f}' if win_rates else '—')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir', type=Path)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--min-rel', type=float, default=0.005)
    args = p.parse_args()
    root = args.output_dir.resolve()
    config = json.loads((root / 'resolved_config.json').read_text())
    scores = OfflineScores(config, root / 'diagnostics' / 'offline_scores.jsonl')
    n_test = config['task']['test_instances']
    groups, skipped = defaultdict(list), 0
    for task in config['tasks']:
        for method in config['methods']:
            for seed in config['seeds']:
                run_dir = root / task / method / str(seed)
                if method in HYPO_METHODS and (run_dir / 'trials.jsonl').exists():
                    rows, n = replay_run(config, run_dir, task, scores, args.alpha, args.min_rel)
                    groups[task, method] += rows
                    skipped += n
    lines = [f'# Experience gate replay ({root.name})', '',
             f'Gate: exact one-sided Wilcoxon signed-rank test over '
             f"{config['task']['train_instances']} search instances that the per-instance relative gain "
             f'exceeds {args.min_rel}, p < {args.alpha}. Held-out check: the same parent/child pair on '
             f'{n_test} cached test instances, Wilcoxon with no margin (analysis only; never used for selection).',
             f'Skipped improved trials whose parent has no cached search scores: {skipped}.', '',
             '| Task | Method | search group | trials | held-out mean improves | held-out p<α | held-out median win rate |',
             '|---|---|---|---:|---:|---:|---:|']
    for (task, method), rows in sorted(groups.items()):
        for name, sub in (('gated', [r for r in rows if r['gated']]),
                          ('improved, rejected', [r for r in rows if not r['gated']])):
            lines.append(f'| {task} | {method} | {name} | ' + ' | '.join(map(str, summarize(sub, args.alpha))) + ' |')
    lines += ['', f'## Reference: power of the one-sided exact sign test (α={args.alpha}, no ties)', '',
              'Depends only on the per-instance win rate; Wilcoxon power also depends on gain sizes.', '',
              '| per-instance win rate | ' + ' | '.join(f'n={n}' for n in (16, 32, 64, 128)) + ' |',
              '|---|' + '---:|' * 4]
    for q in (0.6, 0.65, 0.7, 0.75, 0.8, 0.9):
        lines.append(f'| {q} | ' + ' | '.join(f'{sign_test_power(n, q, args.alpha):.2f}'
                                               for n in (16, 32, 64, 128)) + ' |')
    report = '\n'.join(lines) + '\n'
    (root / 'diagnostics' / 'GATE_REPLAY.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
