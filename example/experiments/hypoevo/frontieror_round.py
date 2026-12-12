"""Prepare every problem of the current FrontierOR round for the harness (docs/frontieror/README.md, §10).

For each problem `frontieror init` downloaded into <starter>/data/problems:
  1. reference objectives for its public instances, which the local score divides by. With --fetch-hf they are taken
     from the public FrontierOR dataset (huggingface.co/datasets/frontieror/FrontierOR): only for an instance whose
     file there is byte-identical to the local one, from the Gurobi solution re-checked by the problem's own checker.
     Kept in frontieror/references/<slug>.json; an existing file is kept unless --refresh.
  2. a task spec in the config written (default config_frontieror_round.json), with the run settings of --base-config;
     a problem without a reference for every public instance or without a checker is left out and reported. A spec
     names its seed population when seeds/frontieror_<slug>_<seed>.json exists for every run seed.

Downloads are data only: instance files are hashed, solutions are read by the checker; nothing downloaded is run.

    python frontieror_round.py --fetch-hf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from frontieror_task import DEFAULT_STARTER, algorithm_python, finite_number, run_checker

HF = 'https://huggingface.co/datasets/frontieror/FrontierOR/resolve/main/tasks/{slug}/{path}'


def fetch(url, target, timeout=120):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, target.open('wb') as out:
            shutil.copyfileobj(response, out)
        return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def hf_references(slug, problem_dir, python, log=print):
    """{instance name: {objective, source}} for the public instances the dataset has, verified as described above."""
    meta = json.loads((problem_dir / 'problem.json').read_text())
    if not meta.get('checker'):
        return {}
    checker = (problem_dir / meta['checker']).resolve()
    found = {}
    with tempfile.TemporaryDirectory(prefix=f'frontieror-ref-{slug}-') as tmp:
        tmp = Path(tmp)
        for item in json.loads((problem_dir / 'instances/index.json').read_text()):
            name, local = item['name'], problem_dir / 'instances' / item['file']
            remote = tmp / f'{name}.instance.json'
            if not fetch(HF.format(slug=slug, path=f'instance/{item["file"]}'), remote):
                log(f'  {slug}/{name}: not in the dataset')
                continue
            if hashlib.sha256(remote.read_bytes()).digest() != hashlib.sha256(local.read_bytes()).digest():
                log(f'  {slug}/{name}: the dataset\'s file differs from the local one; no reference')
                continue
            solution = tmp / f'{name}.solution.json'
            if not fetch(HF.format(slug=slug, path=f'gurobi_solution/{name.replace("instance", "solution")}.json'),
                         solution):
                log(f'  {slug}/{name}: no Gurobi solution in the dataset')
                continue
            status, message, objective = run_checker(python, checker, tmp / f'check-{name}', local, solution)
            if status != 'ok':
                log(f'  {slug}/{name}: the Gurobi solution fails the checker ({status}: {message[:120]})')
                continue
            try:
                gurobi = json.loads(solution.read_text())
            except ValueError:
                gurobi = {}
            found[name] = {'objective': objective, 'gurobi_status': gurobi.get('status'),
                           'mip_gap': gurobi.get('mip_gap')}
            log(f'  {slug}/{name}: reference {objective:g} (Gurobi {gurobi.get("status")}, gap {gurobi.get("mip_gap")})')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--starter', type=Path, default=Path(os.environ.get('FRONTIEROR_STARTER') or DEFAULT_STARTER))
    parser.add_argument('--base-config', type=Path, default=HERE / 'config_frontieror.json',
                        help='run settings (methods, budget, llm) copied into the written config')
    parser.add_argument('--config-out', type=Path, default=HERE / 'config_frontieror_round.json')
    parser.add_argument('--refs-dir', default='frontieror/references', help='relative to this directory')
    parser.add_argument('--fetch-hf', action='store_true', help='look up missing references in the FrontierOR dataset')
    parser.add_argument('--refresh', action='store_true', help='look up references again even if a file exists')
    parser.add_argument('--time-scale', type=float, default=1.0, help='time_scale of every written spec')
    args = parser.parse_args()

    problems_dir = args.starter / 'data/problems'
    if not problems_dir.is_dir():
        raise ValueError(f'no problems in {problems_dir}: run `uv run frontieror init` in {args.starter}')
    python = algorithm_python(args.starter)
    base = json.loads(args.base_config.read_text())
    specs, missing = {}, {}
    for problem_dir in sorted(p.parent for p in problems_dir.glob('*/problem.json')):
        slug = problem_dir.name
        meta = json.loads((problem_dir / 'problem.json').read_text())
        names = [i['name'] for i in json.loads((problem_dir / 'instances/index.json').read_text())]
        if not meta.get('checker'):
            missing[slug] = 'no published checker'
            continue
        ref_file = HERE / args.refs_dir / f'{slug}.json'
        refs = json.loads(ref_file.read_text())['references'] if ref_file.is_file() else {}
        if args.fetch_hf and (args.refresh or set(names) - set(refs)):
            print(f'{slug}: looking up references in the FrontierOR dataset')
            fetched = hf_references(slug, problem_dir, python)
            if fetched:
                refs = {**refs, **{n: r['objective'] for n, r in fetched.items()}}
                ref_file.parent.mkdir(parents=True, exist_ok=True)
                ref_file.write_text(json.dumps({
                    'slug': slug,
                    'source': 'Gurobi solutions of the public instances in the FrontierOR dataset '
                              f'(huggingface.co/datasets/frontieror/FrontierOR, tasks/{slug}/gurobi_solution), for '
                              'instance files byte-identical to the local ones; objectives re-computed by the '
                              "problem's checker. A local stand-in for the challenge's unpublished frozen reference.",
                    'references': refs,
                    'gurobi': {n: {k: v for k, v in r.items() if k != 'objective'} for n, r in fetched.items()},
                }, indent=2))
        lacking = [n for n in names if not finite_number(refs.get(n))]
        if lacking:
            missing[slug] = f'no reference for {lacking}'
            continue
        spec = {'kind': 'frontieror', 'slug': slug, 'reference': f'{args.refs_dir}/{slug}.json',
                'time_scale': args.time_scale, 'smoke': {'time_scale': 0.1}}
        old = base.get('task_specs', {}).get(slug, {})
        if old.get('smoke', {}).get('baseline'):
            spec['smoke']['baseline'] = old['smoke']['baseline']
        pattern = f'seeds/frontieror_{slug}_{{seed}}.json'
        if all((HERE / pattern.format(seed=s)).is_file() for s in base['seeds']):
            spec['seed_population'] = pattern
        specs[slug] = spec
    config = {**base, 'tasks': sorted(specs), 'task_specs': specs}
    args.config_out.write_text(json.dumps(config, indent=2) + '\n')
    print(f'\n{len(specs)} problem(s) ready -> {args.config_out}')
    for slug, spec in specs.items():
        print(f'  {slug}: {"seeds " + spec["seed_population"] if "seed_population" in spec else "no seeds yet (frontieror_seeds.py)"}')
    for slug, why in missing.items():
        print(f'  {slug}: left out, {why}')


if __name__ == '__main__':
    main()
