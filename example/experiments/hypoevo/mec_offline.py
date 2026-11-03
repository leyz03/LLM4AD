"""PLAN_niching.md §5 step 2, offline (no LLM): human baselines and seed algorithms on the MEC task.

For every algorithm x split x instance x run, records best-so-far q, evaluations, feasibility and
wall time to runs.jsonl, then writes summary.json with the strongest human baseline per instance
(q_base,i), each seed's gap to it, and per-run timing for setting R_s, R_t and the timeout.
"""
import argparse
import ast
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

# One BLAS thread per worker; the pool already uses every core.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

import mec_human_algo as human
from mec import (DEFAULT_SEEDS, INSTANCE_FILE, REFERENCE_FILE, MAX_EVALS, POP_SIZE, SEARCH_PARAMS, TEST_PARAMS, MECEvaluation,
                 MECInstance, feasibility_witness, run_algorithm)
from llm4ad.method.hypoevo.hypoevo import validate_program

# GWO's default max_iter=100 spends only 5,000 evaluations; give it the same 30,000 as the others.
BASELINES = {
    'GWO': partial(human.GWO, max_iter=MAX_EVALS // POP_SIZE),
    'GSPSO': human.GSPSO, 'LNS': human.LNS, 'SBAGO': human.SBAGO, 'PSO': human.PSO,
    'DE': human.DE, 'GA': human.GA, 'DE_optimized': human.DE_optimized, 'GA_optimized': human.GA_optimized,
}


def compile_seed(code, template):
    code = validate_program(code, template)
    scope = {}
    exec(code, scope)
    return scope[next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))]


def run_job(job, evaluations, seeds):
    kind, name, split, i, r = job
    ev = evaluations[split]
    row = {'kind': kind, 'name': name, 'split': split, 'instance': i, 'S': ev.params[i][0], 'run': r,
           'seed': ev.run_seeds(i)[r]}
    started = time.monotonic()
    try:
        algo = BASELINES[name] if kind == 'human' else compile_seed(seeds[name]['code'], ev.template_program)
        row.update(run_algorithm(algo, ev.instances[i], row['seed']))
    except Exception as exc:
        row.update(q=None, error=f'{type(exc).__name__}: {exc}')
    row['seconds'] = time.monotonic() - started
    return row


def witness_job(job):
    seed, i, k, params = job
    return k, feasibility_witness(MECInstance(*params, seed=(seed, i, k)), seed)


def select_instances(pool, workers, seeds, max_k=512):
    """Smallest instance seed k with a feasibility witness, per instance; batches of k run in parallel,
    and the smallest success is the same whatever the batch size."""
    selected = {}
    for split, params in [('search', SEARCH_PARAMS), ('test', TEST_PARAMS)]:
        seed, keys = seeds[split], []
        for i, p in enumerate(params):
            for start in range(0, max_k, workers):
                found = [k for k, ok in pool.map(witness_job, [(seed, i, k, p) for k in range(start, start + workers)]) if ok]
                if found:
                    break
            else:
                raise RuntimeError(f'no feasible instance for {split}#{i} {p} within k < {max_k}')
            keys.append(min(found))
            print(f'[select] {split}#{i} {p}: k={keys[-1]}', flush=True)
        selected[split] = {str(seed): keys}
    return selected


def reference_from(summary, evaluations):
    """q_base per instance (strongest human baseline), read by the harness to score MEC candidates."""
    return {split: {str(ev.seed): {'q_base': summary[split]['q_base'], 'strongest': summary[split]['strongest_human'],
                                   'runs': ev.runs, 'instance_keys': ev.instance_keys}}
            for split, ev in evaluations.items()}


def gmean_gap(ratios):
    return float(np.exp(np.mean(np.log(ratios))) - 1)


def summarize(rows, evaluations):
    out = {}
    for split, ev in evaluations.items():
        table = {}  # (kind, name) -> per-instance list of q
        failed = {}
        for row in rows:
            if row['split'] != split:
                continue
            key = (row['kind'], row['name'])
            if row['q'] is None:
                failed.setdefault(f'{row["kind"]}:{row["name"]}', row['error'])
                continue
            table.setdefault(key, [[] for _ in ev.params])[row['instance']].append(row)
        means = {k: [float(np.mean([x['q'] for x in runs])) if runs else None for runs in v] for k, v in table.items()}
        humans = {k[1]: v for k, v in means.items() if k[0] == 'human' and None not in v}
        q_base = [min(v[i] for v in humans.values()) for i in range(len(ev.params))]
        strongest = [min(humans, key=lambda n: humans[n][i]) for i in range(len(ev.params))]
        algos = {}
        for (kind, name), qs in means.items():
            if None in qs:
                continue
            runs = [x for per in table[(kind, name)] for x in per]
            algos[f'{kind}:{name}'] = {
                'q': qs,
                'gap': [q / b - 1 for q, b in zip(qs, q_base)],
                'task_gap': gmean_gap(np.array(qs) / q_base),
                'task_gap_vs_GSPSO': gmean_gap(np.array(qs) / humans['GSPSO']),
                'feasible_rate': float(np.mean([x['feasible'] for x in runs])),
                'exceeded_rate': float(np.mean([x['exceeded'] for x in runs])),
            }
        seeds = {k: v for k, v in algos.items() if k.startswith('seed:')}
        best_seed = [min(seeds, key=lambda k: seeds[k]['q'][i]) for i in range(len(ev.params))]
        seconds = {}
        for row in rows:
            if row['split'] == split:
                seconds.setdefault(row['S'], []).append(row['seconds'])
        out[split] = {
            'params': ev.params, 'q_base': q_base, 'strongest_human': strongest,
            'best_seed_per_instance': best_seed,
            'best_seed_q_over_q_base': [seeds[k]['q'][i] / q_base[i] for i, k in enumerate(best_seed)],
            'algorithms': dict(sorted(algos.items(), key=lambda kv: kv[1]['task_gap'])),
            'failed': failed,
            'seconds_per_run_by_S': {S: {'median': float(np.median(v)), 'max': float(np.max(v))}
                                     for S, v in sorted(seconds.items())},
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=str(HERE / 'outputs/mec_offline'))
    parser.add_argument('--runs-search', type=int, default=3)
    parser.add_argument('--runs-test', type=int, default=10)
    parser.add_argument('--search-seed', type=int, default=DEFAULT_SEEDS['search'])
    parser.add_argument('--test-seed', type=int, default=DEFAULT_SEEDS['test'])
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--smoke', action='store_true', help='1 run, first instance, 2 baselines, 2 seeds')
    parser.add_argument('--select-instances', action='store_true',
                        help=f'certify feasible instance seeds first and write {INSTANCE_FILE.name}')
    args = parser.parse_args()

    if args.select_instances:
        with Pool(args.workers) as pool:
            selected = select_instances(pool, args.workers, {'search': args.search_seed, 'test': args.test_seed})
        INSTANCE_FILE.write_text(json.dumps(selected, indent=1) + '\n')

    evaluations = {'search': MECEvaluation('search', seed=args.search_seed, runs=args.runs_search),
                   'test': MECEvaluation('test', seed=args.test_seed, runs=args.runs_test)}
    seeds = json.load(open(HERE / 'seeds/mec_task_offloading_2.json'))
    names = [('human', n) for n in BASELINES] + [('seed', i) for i in range(len(seeds))]
    if args.smoke:
        names = [('human', 'GSPSO'), ('human', 'DE'), ('seed', 0), ('seed', 1)]
        for ev in evaluations.values():
            ev.params, ev.instances, ev.runs = ev.params[:1], ev.instances[:1], 1
    jobs = [(kind, name, split, i, r) for kind, name in names for split, ev in evaluations.items()
            for i in range(len(ev.params)) for r in range(ev.runs)]
    # Longest first (largest S), so the pool does not end on a few slow stragglers.
    jobs.sort(key=lambda j: -evaluations[j[2]].params[j[3]][0])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = []
    with Pool(args.workers) as pool, open(out / 'runs.jsonl', 'w') as f:
        for row in pool.imap_unordered(partial(run_job, evaluations=evaluations, seeds=seeds), jobs):
            rows.append(row)
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(f'[{len(rows)}/{len(jobs)} {time.monotonic() - started:.0f}s] {row["kind"]}:{row["name"]} '
                  f'{row["split"]}#{row["instance"]} r{row["run"]} q={row["q"]} {row["seconds"]:.1f}s', flush=True)

    summary = summarize(rows, evaluations)
    summary['config'] = {**vars(args), 'max_evals': MAX_EVALS, 'pop_size': POP_SIZE,
                         'protocol_ids': {k: v.protocol_id for k, v in evaluations.items()},
                         'wall_seconds': time.monotonic() - started}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    if not args.smoke:
        REFERENCE_FILE.write_text(json.dumps(reference_from(summary, evaluations), indent=1) + '\n')
    for split in evaluations:
        s = summary[split]
        print(f'\n== {split}: q_base {np.round(s["q_base"], 1).tolist()}, strongest {s["strongest_human"]}')
        print(f'best seed / q_base per instance: {np.round(s["best_seed_q_over_q_base"], 3).tolist()}')
        for name, a in s['algorithms'].items():
            print(f'  {name:18s} task_gap {a["task_gap"]:+.3f}  vs GSPSO {a["task_gap_vs_GSPSO"]:+.3f}  '
                  f'feasible {a["feasible_rate"]:.2f}  capped {a["exceeded_rate"]:.2f}')
        for name, err in s['failed'].items():
            print(f'  FAILED {name}: {err}')


if __name__ == '__main__':
    main()
