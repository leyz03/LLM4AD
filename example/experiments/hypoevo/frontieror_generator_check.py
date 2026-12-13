"""Acceptance check of an instance generator before any search uses it (docs/frontieror/README.md §20). No LLM calls.

A generator is the base of every later step: what the search scores, what the gates reject, which program is chosen.
It passes only if all of these hold, with thresholds fixed before any result was seen:
  C1 reproducible   the same seed gives byte-identical instances;
  C2 valid          every instance has the schema's fields, and every solution it was built around is accepted by the
                    problem's checker;
  C3 like public    at most 20% of the public instances' features fall outside the generator's 1%-99% range;
  C4 calibrated     instances the reference solver (frontieror/reference_solvers/<slug>.py) cannot solve in
                    --reference-limit s are dropped; the share dropped and the share no panel program solves at 60 s
                    ("dead") are reported;
  C5 stable         two batches from independent seeds rank a fixed panel of programs alike: no pair of programs whose
                    mean scores differ significantly (95% bootstrap interval excludes 0) in both batches with opposite
                    signs; Spearman correlation of the panel's mean scores at least 0.6; no program's failure rate
                    differs by more than 0.15 between the batches.
An instance's reference is the best objective of the panel, the built solution and the reference solver.

    python frontieror_generator_check.py --task hoffman1993 --extra hoffman1993_gen/hypoevo_hard/2024:37
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'
import numpy as np

from frontieror_generators import PUBLIC, compare, missing_fields, sample_certified
from frontieror_prepare import reference_solver
from frontieror_task import FrontierORTask


def panel(slug, runs, extra):
    programs = {f'seed{i}': s['code'] for i, s in enumerate(json.loads((HERE / f'seeds/frontieror_{slug}_2024.json').read_text()))}
    # <task>/<method>/<seed>:<id or "best">, under runs. The task's suffix names the arm: none A, _gen B, _gen2 B2, and any
    # other suffix itself (hoffman1993_size: size), so two arms of one seed never share a name.
    for item in extra:
        folder, cid = item.rsplit(':', 1)
        best = (runs / folder / 'best.py').read_text().strip() if cid == 'best' else None
        cand = next(c for c in map(json.loads, (runs / folder / 'candidates.jsonl').open())
                    if (c['code'].strip() == best if best is not None else c['id'] == int(cid)))
        cid = cand['id']
        task, seed = Path(folder).parts[-3], Path(folder).parts[-1]
        suffix = task[len(slug):]
        arm = 'B' + suffix[len('_gen'):] if suffix.startswith('_gen') else suffix.lstrip('_') or 'A'
        programs[f"{arm}/{seed}#{cid}"] = cand['code']
    return programs


def bootstrap(diff, rng, n=4000):
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True)
    parser.add_argument('--seeds', type=int, nargs=2, default=[3001, 3002], help='one generator seed per batch')
    parser.add_argument('--pool', type=int, default=50, help='instances generated per batch before the filter')
    parser.add_argument('--count', type=int, default=30, help='instances kept per batch after the filter')
    parser.add_argument('--reference-limit', type=int, default=600)
    parser.add_argument('--time-limit', type=int, default=60, help="the panel's limit; lower only for a smoke test")
    parser.add_argument('--extra', nargs='*', default=[], help='panel programs besides the seeds: run folder:candidate id')
    parser.add_argument('--runs', type=Path, default=HERE / 'outputs/frontieror_gen')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--jobs', type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    args = parser.parse_args()
    slug, out = args.task, args.out or HERE / f'outputs/frontieror_generator_check/{args.task}'
    out.mkdir(parents=True, exist_ok=True)
    verdict = {}

    # C1
    digests = [hashlib.sha256(json.dumps([sample_certified(slug, np.random.default_rng(args.seeds[0]), i)[1:]
                                          for i in range(12)]).encode()).hexdigest() for _ in range(2)]
    verdict['C1 reproducible'] = digests[0] == digests[1]
    # C3
    outside = total = 0
    for path in sorted((PUBLIC / slug / 'instances').glob('*_instance*.json')):
        o, t = compare(slug, json.loads(path.read_text()), 60 if path.stat().st_size > 10 ** 6 else 500)
        outside, total = outside + len(o), total + t
    verdict['C3 like public'] = outside <= 0.2 * total
    print(f'C1 same seed twice: {digests[0][:12]} {digests[1][:12]}; C3 {outside}/{total} public features outside', flush=True)

    task = copy.copy(FrontierORTask(slug, {'kind': 'frontieror', 'slug': slug, 'reference': f'frontieror/references/{slug}.json'}))
    solver = reference_solver(slug, limit=args.reference_limit)
    # Without a reference solver (every problem but hoffman1993) nothing is filtered and C4 is not checked: the panel
    # still compares programs on fresh instances, which is what frontieror_size_report.py needs.
    if solver is None:
        print(f'{slug} has no reference solver (frontieror/reference_solvers/{slug}.py): every instance is kept and '
              'C4 is not checked', flush=True)
    solver_code = task.validate(solver['code']) if solver else None
    programs = {k: task.validate(v) for k, v in panel(slug, args.runs, args.extra).items()}
    unique, aliases = {}, {}
    for k, v in programs.items():  # a run's best.py can be a seed: keep one copy
        kept_as = unique.setdefault(hashlib.sha256(v.encode()).hexdigest(), (k, v))[0]
        if kept_as != k:
            aliases[k] = kept_as
    programs = dict(unique.values())
    print(f'panel: {sorted(programs)}; same code as a program listed: {aliases}', flush=True)

    # Batches: generate, check C2, filter with the reference solver (C4), then run the panel.
    batches, invalid, rejected_built = [], 0, 0
    for b, seed in enumerate(args.seeds):
        rng, made = np.random.default_rng(seed), []
        for i in range(args.pool):
            label, instance, certificate = sample_certified(slug, rng, i)
            name = f'b{b}_{i:03d}'
            path = out / f'{name}.json'
            path.write_text(json.dumps(instance, separators=(',', ':')))
            invalid += bool(missing_fields(slug, instance))
            built = None
            if certificate is not None:
                with tempfile.TemporaryDirectory() as d:
                    (Path(d) / 's.json').write_text(json.dumps(certificate))
                    status, _, built = task.check(Path(d), path, Path(d) / 's.json')
                rejected_built += status != 'ok'
            made.append({'name': name, 'path': path, 'label': label, 'kind': 'small' if i % 4 == 3 else label.split(',')[0],
                         'built': built})
        batches.append(made)
    verdict['C2 valid'] = invalid == 0 and rejected_built == 0
    print(f'C2: {invalid} instances missing schema fields, {rejected_built} built solutions rejected', flush=True)
    task.references = {m['name']: 1.0 for made in batches for m in made}
    work = [(m, '_solver', solver_code, args.reference_limit) for made in batches for m in made] if solver else []
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(lambda w: task.run_instance(w[2], w[0]['name'], w[0]['path'], w[3]), work))
    for (m, *_), r in zip(work, runs):
        m['solver'] = {'status': r['status'], 'objective': r['objective'], 'wall_s': r['wall_s']}
    for made in batches if solver is None else []:
        for m in made:
            m['solver'] = {'status': 'ok', 'objective': None, 'wall_s': 0.0, 'skipped': True}
    kept = [[m for m in made if m['solver']['status'] == 'ok'][:args.count] for made in batches]
    work = [(m, label, code, args.time_limit) for part in kept for m in part for label, code in programs.items()]
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(lambda w: task.run_instance(w[2], w[0]['name'], w[0]['path'], w[3]), work))
    rows = [{'instance': m['name'], 'batch': m['name'][:2], 'kind': m['kind'], 'label': m['label'], 'program': label,
             **{k: r[k] for k in ('status', 'objective', 'wall_s')}, 'message': (r['message'] or '')[-200:]}
            for (m, label, *_), r in zip(work, runs)]
    better = max if task.direction == 'maximize' else min
    for part in kept:
        for m in part:
            values = [v for v in (m['built'], m['solver']['objective']) if v is not None]
            values += [r['objective'] for r in rows if r['instance'] == m['name'] and r['status'] == 'ok']
            m['reference'] = better(values)
    ref = {m['name']: m['reference'] for part in kept for m in part}
    for r in rows:
        o, x = r['objective'], ref[r['instance']]
        r['score'] = 0.0 if r['status'] != 'ok' else (min(2.0, x / o) if task.direction == 'minimize' and o > 0 else
                                                       min(2.0, o / x) if x > 0 else 1.0)

    # C4 and C5
    names = list(programs)
    report = {'seeds': args.seeds, 'pool': args.pool, 'count': args.count, 'reference_limit': args.reference_limit,
              'aliases': aliases}
    means, rates, scores = [], [], []
    for b, part in enumerate(kept):
        pass_rate = sum(m['solver']['status'] == 'ok' for m in batches[b]) / len(batches[b])
        dead = [m['name'] for m in part if not any(r['status'] == 'ok' for r in rows if r['instance'] == m['name'])]
        table = {p: {r['instance']: r for r in rows if r['program'] == p and r['instance'][:2] == f'b{b}'} for p in names}
        means.append([fmean(r['score'] for r in table[p].values()) for p in names])
        rates.append([fmean(r['status'] != 'ok' for r in table[p].values()) for p in names])
        scores.append({p: np.array([table[p][m['name']]['score'] for m in part]) for p in names})
        report[f'batch{b}'] = {'kept': len(part), 'solver_pass_rate': pass_rate, 'dead': dead,
                               'programs': {p: {'mean': means[b][i], 'failure_rate': rates[b][i]} for i, p in enumerate(names)}}
        print(f'\nbatch {b} (seed {args.seeds[b]}): reference solver solved {pass_rate:.0%} of {len(batches[b])}; '
              f'{len(part)} kept; {len(dead)} dead (no panel program solves them)')
        for i, p in enumerate(names):
            print(f'  {p:>14} mean {means[b][i]:.4f}  failures {rates[b][i]:.0%}')
    rng, reversals, agreeing = np.random.default_rng(0), [], []
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            cis = [bootstrap(scores[b][p] - scores[b][q], rng) for b in range(2)]
            signs = [1 if lo > 0 else -1 if hi < 0 else 0 for lo, hi in cis]
            if signs[0] * signs[1] < 0:
                reversals.append((p, q, cis))
            if signs[0] == signs[1] != 0:
                agreeing.append((p, q))
    rho = spearman(means[0], means[1]) if len(names) > 2 else float('nan')
    drift = max(abs(a - b) for a, b in zip(*rates))
    verdict['C5 stable'] = not reversals and rho >= 0.6 and drift <= 0.15
    report.update(spearman=rho, failure_rate_drift=drift, reversals=reversals, agreeing_significant=agreeing,
                  verdict=verdict, rows=rows,
                  instances=[{k: v for k, v in m.items() if k != 'path'} for made in batches for m in made])
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=str))
    print(f'\nC5: Spearman {rho:.2f} (>= 0.6), largest failure-rate drift {drift:.2f} (<= 0.15), '
          f'{len(reversals)} significant reversals (0), {len(agreeing)} pairs significant the same way in both batches')
    print('C4: reported above (share the reference solver keeps, dead instances)')
    for k, v in verdict.items():
        print(f'{k}: {"PASS" if v else "FAIL"}')


if __name__ == '__main__':
    main()
