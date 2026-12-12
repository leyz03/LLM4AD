"""Generated instances for a FrontierOR task, for HypoEvo's hard constraints (docs/frontieror/README.md §15-16).

An instance is used only if it passes three checks:
  1. it has every field of the problem's instance schema;
  2. some program's solution to it, or the solution the generator built it around (hoffman1993's planted partition), is
     accepted by the challenge's checker (the checker judges solutions, not instances; without this an unsolvable
     instance would count as a program's failure). A built solution is checked like a program's and never written into
     the instance; without it every instance the seeds all fail on would be dropped, the very ones that matter;
  3. the generator passed the statistical comparison with the public instances (frontieror_generators.compare);
  4. where the problem has a reference solver (frontieror/reference_solvers/<slug>.py), it found a feasible solution
     within --reference-limit seconds on 2 cores. The organisers keep only instances Gurobi solves; without this
     filter hoffman1993's set was full of instances no program and no solver could solve in 60 s (README §19-20). The
     solver's objective may become the reference; its solution is never stored, so it is never shown to the model.
Of those, the ones a seed fails on and another solves come first (at most half of a split), the rest is spread over the
layouts and sizes. Known bias: an instance every program fails on is dropped, solvable or not; only exact models can tell.
The best accepted solution is the instance's reference and, for small instances, the counterexample shown to the model.
Programs come from seed files written by the model (frontieror_seeds.py, with --exact for exact models of small
instances); nothing hand-written enters.

    python frontieror_prepare.py --task cordeau2006 --seed 2026        # -> outputs/frontieror_generated/cordeau2006_2026
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

import numpy as np

from frontieror_generators import PUBLIC, compare, missing_fields, sample_certified
from frontieror_task import FrontierORTask


def prepare(slug, seed, search, confirm, programs, out, jobs, time_limit, reference, pool=0, exact=(), solver=None):
    """solver: None, or {'code': a reference solver's program, 'limit': seconds} (condition 4)."""
    exact = list(exact)
    if (out / 'index.json').exists():
        raise ValueError(f'{out} exists; choose another --seed or --out')
    out.mkdir(parents=True, exist_ok=True)
    # Check 3, on the public instances' own sizes.
    checks = {}
    for path in sorted((PUBLIC / slug / 'instances').glob('*_instance*.json')):
        outside, total = compare(slug, json.loads(path.read_text()), 60 if path.stat().st_size > 10 ** 6 else 500)
        checks[path.stem] = {'outside': outside, 'features': total}
    if not checks:
        raise ValueError(f'no public instances of {slug} to compare the generator with')
    outside, total = sum(len(c['outside']) for c in checks.values()), sum(c['features'] for c in checks.values())
    print(f'{slug}: {outside} of {total} features of the public instances outside the generator\'s 1%-99% range', flush=True)
    if outside > 0.2 * total:
        raise ValueError(f'the generator does not match the public instances: {checks}')

    wanted = search + confirm
    rng, made, built = np.random.default_rng(seed), [], {}
    for i in range(max(pool, wanted)):
        label, instance, certificate = sample_certified(slug, rng, i)
        if missing_fields(slug, instance):
            raise ValueError(f'instance {i} lacks {missing_fields(slug, instance)[:5]}')
        name, small = f'gen_{i:03d}', i % 4 == 3
        (out / f'{name}.json').write_text(json.dumps(instance, separators=(',', ':')))
        if certificate is not None:
            built[name] = certificate
        made.append({'name': name, 'file': f'{name}.json', 'label': label, 'time_limit_s': time_limit,
                     'kind': 'small' if small else label.split(',')[0]})

    task = copy.copy(FrontierORTask(slug, {'kind': 'frontieror', 'slug': slug, 'reference': reference}))
    for p in programs + exact:
        p['code'] = task.validate(p['code'])
        p['sha256'] = hashlib.sha256(p['code'].encode()).hexdigest()
    # The public instances too: their reference is an objective only, and a counterexample needs a solution.
    tiny = min(task.instances, key=lambda i: i[1].stat().st_size)[0]
    public = [{'name': n, 'path': path, 'time_limit_s': limit, 'kind': 'small' if n == tiny else 'public'}
              for n, path, limit in task.instances]
    jobs_for = [{**m, 'path': out / m['file']} for m in made] + public
    task.keep_solutions, task.references = True, {m['name']: 1.0 for m in jobs_for}
    work = [(m, p) for m in jobs_for for p in programs + (exact if m['kind'] == 'small' else [])]
    calibration = []
    if solver:
        solver = {**solver, 'code': task.validate(solver['code'])}
        calibration = [({**m, 'time_limit_s': solver['limit']}, solver) for m in jobs_for if m['kind'] != 'public'
                       and m['name'] in {x['name'] for x in made}]
    with ThreadPoolExecutor(jobs) as executor:
        # The long reference-solver runs first, so they do not finish last on few cores.
        runs = list(executor.map(lambda w: task.run_instance(w[1]['code'], w[0]['name'], w[0]['path'],
                                                             w[0]['time_limit_s']), calibration + work))
    solved_by_solver = {w[0]['name']: r for w, r in zip(calibration, runs)}
    runs = runs[len(calibration):]
    better = max if task.direction == 'maximize' else min
    planted = {}
    for name, certificate in built.items():
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'solution.json').write_text(json.dumps(certificate))
            status, message, objective = task.check(Path(d), out / f'{name}.json', Path(d) / 'solution.json')
        if status != 'ok':
            raise ValueError(f'the solution {name} was built around is not accepted: {message[:300]}')
        planted[name] = {'status': 'ok', 'objective': objective, 'solution': certificate}
    solutions, statuses, names = {}, {}, {p['source'] for p in programs}
    for m in jobs_for:
        mine = [(r, p) for (w, p), r in zip(work, runs) if w is m]
        solved = [(r, p) for r, p in mine if r['status'] == 'ok']
        if m['name'] in planted:
            solved.append((planted[m['name']], {'source': 'planted', 'sha256': None}))
        statuses[m['name']] = {p['source']: r['status'] for r, p in mine}
        if solved:
            r, p = better(solved, key=lambda x: x[0]['objective'])
            solutions[m['name']] = {'objective': r['objective'], 'solution': r['solution'], 'source': p['source'],
                                    'program': p['sha256']}
    for m in made:
        m['statuses'] = statuses[m['name']]
        if m['name'] in planted:
            m['planted_objective'] = planted[m['name']]['objective']
        # Hard: a program failed on it and another shows it is solvable. Failures cluster on such instances (§16.2).
        m['hard'] = m['name'] in solutions and any(v != 'ok' for k, v in m['statuses'].items() if k in names)
        if m['name'] in solutions:
            m.update(reference=solutions[m['name']]['objective'], source=solutions[m['name']]['source'])
        if solver:
            r = solved_by_solver[m['name']]
            m['calibration'] = {'status': r['status'], 'objective': r['objective'], 'wall_s': r['wall_s']}
            m['calibrated'] = r['status'] == 'ok'
            if m['calibrated'] and 'reference' in m and better(r['objective'], m['reference']) != m['reference']:
                m.update(reference=r['objective'], source='reference_solver')
    kept = split(made, search, confirm, np.random.default_rng(seed + 1))
    dropped = [m for m in made if m['name'] not in solutions or not m.get('calibrated', True)]
    chosen = {m['name'] for m in kept} | {m['name'] for m in public}
    (out / 'solutions.json').write_text(json.dumps({n: s for n, s in solutions.items() if n in chosen}, separators=(',', ':')))
    for m in made:
        if m['name'] not in chosen and m not in dropped:
            (out / m['file']).unlink()
    (out / 'index.json').write_text(json.dumps({
        'slug': slug, 'seed': seed, 'instances': kept, 'dropped': dropped, 'pool': len(made),
        'hard_in_pool': sum(m['hard'] for m in made), 'public_statuses': {m['name']: statuses[m['name']] for m in public},
        'generator_check': checks,
        'generator_sha256': hashlib.sha256((HERE / 'frontieror_generators.py').read_bytes()).hexdigest(),
        'programs': {p['source']: p['sha256'] for p in programs}, 'exact': {p['source']: p['sha256'] for p in exact},
        'reference_solver': {'sha256': hashlib.sha256(solver['code'].encode()).hexdigest(), 'limit_s': solver['limit'],
                             'kept': sum(m.get('calibrated', False) for m in made), 'of': len(made)} if solver else None},
        indent=1))
    if solver:
        print(f"{slug}: the reference solver found a solution for {sum(m['calibrated'] for m in made)} of {len(made)} "
              f"in {solver['limit']} s", flush=True)
    print(f"{slug}: {len(made)} generated, {len(dropped)} without an accepted solution (dropped), "
          f"{sum(m['hard'] for m in made)} hard; {search} search + {confirm} confirm "
          f"({sum(m['hard'] for m in kept if m['split'] == 'search')} + "
          f"{sum(m['hard'] for m in kept if m['split'] == 'confirm')} hard) -> {out}", flush=True)


def spread(items, rng):
    """The items in an order that takes their kinds (layouts, sizes) in turn, random within a kind."""
    groups = {}
    for i in rng.permutation(len(items)):
        groups.setdefault(items[i]['kind'], []).append(items[i])
    queues = [groups[k] for k in sorted(groups)]
    queues = [queues[i] for i in rng.permutation(len(queues))]
    return [q[r] for r in range(max(map(len, queues), default=0)) for q in queues if r < len(q)]


def split(made, search, confirm, rng):
    """The instances used, with m['split'] set: up to half of each split hard ones, the search split first, because every
    program meets it; the rest spread over the kinds. A plain random split left the search without two of five layouts."""
    solved = [m for m in made if 'reference' in m and m.get('calibrated', True)]
    if len(solved) < search + confirm:
        raise ValueError(f'only {len(solved)} of {len(made)} instances have an accepted solution, {search + confirm} wanted')
    hard, rest = spread([m for m in solved if m['hard']], rng), spread([m for m in solved if not m['hard']], rng)
    kept = []
    for name, size in (('search', search), ('confirm', confirm)):
        take = min(size // 2, len(hard))
        take = max(take, size - len(rest))
        part, hard, rest = hard[:take] + rest[:size - take], hard[take:], rest[size - take:]
        kept += [{**m, 'split': name} for m in part]
    return kept


def load_programs(files):
    return [{'source': f'{Path(f).stem}#{i}', 'code': s['code']} for f in files
            for i, s in enumerate(json.loads((HERE / f).read_text()))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--search', type=int, default=10, help='instances added to the public ones in every evaluation')
    parser.add_argument('--confirm', type=int, default=24, help='instances only a challenge for champion uses')
    parser.add_argument('--programs', nargs='+', help='seed files (default: seeds/frontieror_<task>_2024.json)')
    parser.add_argument('--exact', nargs='+', default=[], help='files of exact models (frontieror_seeds.py --exact), '
                        'run on the small instances only')
    parser.add_argument('--pool', type=int, help='instances to generate and choose from (default: 3 x those used)')
    parser.add_argument('--time-limit', type=int, default=60)
    parser.add_argument('--reference-solver', type=Path,
                        help='default: frontieror/reference_solvers/<task>.py if it exists; "none" turns the filter off')
    parser.add_argument('--reference-limit', type=int, default=600)
    parser.add_argument('--jobs', type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    files = args.programs or [f'seeds/frontieror_{args.task}_2024.json']
    prepare(args.task, args.seed, args.search, args.confirm, load_programs(files),
            args.out or HERE / f'outputs/frontieror_generated/{args.task}_{args.seed}', args.jobs, args.time_limit,
            f'frontieror/references/{args.task}.json', args.pool or 3 * (args.search + args.confirm),
            load_programs(args.exact), reference_solver(args.task, args.reference_solver, args.reference_limit))


def reference_solver(slug, path=None, limit=600):
    """{'code', 'limit'} of the problem's reference solver, or None (condition 4 off)."""
    if path is not None and str(path) == 'none':
        return None
    path = path or HERE / f'frontieror/reference_solvers/{slug}.py'
    return {'code': Path(path).read_text(), 'limit': limit} if Path(path).is_file() else None


if __name__ == '__main__':
    main()
