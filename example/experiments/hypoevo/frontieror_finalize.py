"""Choose a FrontierOR task's algorithm from finished runs and put it where the toolkit submits it (docs/frontieror/
README.md, T13).

A search score comes from one evaluation, often at a shortened time limit, and an anytime algorithm's result moves
with load and time: the best search score is partly luck. So the top candidates of the given runs are evaluated again,
several times, at the challenge's own time limits (time_scale 1, pinned to 2 cores), and the best mean wins.
--write puts it in <project>/algorithms/<slug>/solve.py with the toolkit's data loader, as tools.save does;
--test then runs `frontieror test <slug>` in the project. The report goes to --output-dir, never into the algorithm
folder, whose every file is submitted. --pick skips the choice and takes one program decided beforehand, e.g. by a
held-out test (README §21); it is still re-evaluated, for the report.

    python frontieror_finalize.py --task fischetti1998 --runs outputs/x/fischetti1998/*/* --write --test
    python frontieror_finalize.py --config config_frontieror_gen.json --task hoffman1993 \
        --pick outputs/frontieror_gen2/hoffman1993_gen2/hypoevo_hard/2025:24 --write --force --test
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from frontieror_task import FrontierORTask


def from_fake_llm(run_dir):
    """Whether a run (or a seed generation) used the offline fake LLM: its programs are plumbing, never algorithms."""
    for path in (run_dir.parents[2] / 'resolved_config.json', run_dir / 'meta.json'):
        if path.is_file():
            data = json.loads(path.read_text())
            return data.get('backend') == 'fake' or data.get('model') == 'fake' or bool(data.get('smoke'))
    return True  # unknown provenance counts as fake


def candidates(run_dirs):
    """Every scored program of the runs, one entry per distinct code, with its best search score."""
    found = {}

    def add(code, score, source):
        if not code or score is None:
            return
        key = hashlib.sha256(code.strip().encode()).hexdigest()
        if key not in found or score > found[key]['search_score']:
            found[key] = {'id': key[:12], 'code': code.strip() + '\n', 'search_score': score, 'source': source}

    for run in run_dirs:
        log = run / 'candidates.jsonl'
        if log.is_file():
            for line in log.open():
                row = json.loads(line)
                score = row['score'] if 'score' in row else (row.get('result') or {}).get('score')
                add(row.get('code'), score, f'{run}#{row.get("id")}')
        seeds = run / 'seeds.json'
        if seeds.is_file():
            for i, s in enumerate(json.loads(seeds.read_text())):
                add(s['code'], s.get('search_score'), f'{seeds}#{i}')
        result = run / 'result.json'
        if (run / 'best.py').is_file() and result.is_file():
            add((run / 'best.py').read_text(), json.loads(result.read_text()).get('search_score'), f'{run}/best.py')
    return sorted(found.values(), key=lambda c: -c['search_score'])


def picked(item):
    """The one program named by --pick, <run folder>:<candidate id or "best">, as a pool entry."""
    folder, cid = item.rsplit(':', 1)
    run = Path(folder)
    if from_fake_llm(run):
        raise ValueError(f'{run} is a fake-LLM (smoke) run or of unknown provenance')
    best = (run / 'best.py').read_text().strip() if cid == 'best' else None
    row = next(r for r in map(json.loads, (run / 'candidates.jsonl').open())
               if (r['code'].strip() == best if best is not None else r['id'] == int(cid)))
    code = row['code'].strip()
    score = row['score'] if 'score' in row else (row.get('result') or {}).get('score')
    return {'id': hashlib.sha256(code.encode()).hexdigest()[:12], 'code': code + '\n', 'search_score': score,
            'source': f'{run}#{row["id"]}'}


def reevaluate(task, pool, repeats, log=print):
    for c in pool:
        runs = [task.evaluate_program(c['code']) for _ in range(repeats)]
        scores = [r['score'] if r['score'] is not None else 0.0 for r in runs]
        # A failure on any instance, small ones included (they may carry no weight in the score), ranks first.
        failed = sum(r['score'] is None or sum(x['status'] != 'ok' for x in r.get('instances', {}).values())
                     for r in runs)
        c.update(mean=statistics.fmean(scores), low=min(scores), scores=scores, failures=failed,
                 statuses=[{n: x['status'] for n, x in r.get('instances', {}).items()} for r in runs],
                 objectives=[{n: x['objective'] for n, x in r.get('instances', {}).items()} for r in runs])
        log(f"  {c['id']}: search {c['search_score']:.4f} -> re-evaluated {', '.join(f'{s:.4f}' for s in scores)}")
    return max(pool, key=lambda c: (-c['failures'], c['mean'], c['low']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=HERE / 'config_frontieror.json')
    parser.add_argument('--task', required=True)
    parser.add_argument('--runs', nargs='+',
                        help='run folders (outputs/<dir>/<task>/<method>/<seed>) or seed-generation folders; globs ok')
    parser.add_argument('--pick', help='take this program, chosen beforehand: <run folder>:<candidate id or best>')
    parser.add_argument('--top', type=int, default=3, help='candidates re-evaluated')
    parser.add_argument('--repeats', type=int, default=2, help='evaluations per candidate')
    parser.add_argument('--time-scale', type=float, default=1.0, help='1 = the challenge\'s time limits')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'outputs/frontieror_final')
    parser.add_argument('--project', type=Path, help='the starter project to write into (default: the task\'s starter)')
    parser.add_argument('--write', action='store_true', help='write algorithms/<slug>/solve.py')
    parser.add_argument('--force', action='store_true', help='replace an existing solve.py')
    parser.add_argument('--test', action='store_true', help='run `frontieror test <slug>` in the project')
    parser.add_argument('--allow-fake', action='store_true', help='accept fake-LLM runs (tests only)')
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())['task_specs'][args.task]
    if spec.get('kind') != 'frontieror':
        raise ValueError(f'{args.task} is not a FrontierOR task spec')
    if bool(args.runs) == bool(args.pick):
        raise ValueError('give either --runs or --pick')
    if args.pick:
        pool = [picked(args.pick)]
        run_dirs = [Path(args.pick.rsplit(':', 1)[0])]
    else:
        run_dirs = [Path(p) for pattern in args.runs for p in sorted(glob.glob(pattern)) if Path(p).is_dir()]
        if not run_dirs:
            raise ValueError('no run folders match --runs')
        fake = [str(r) for r in run_dirs if from_fake_llm(r)]
        if fake and not args.allow_fake:
            raise ValueError(f'fake-LLM (smoke) runs hold plumbing fixtures, not algorithms: {fake}')
        pool = candidates(run_dirs)[:args.top]
    task = FrontierORTask(args.task, {**spec, 'time_scale': args.time_scale})
    if not pool:
        raise ValueError('the runs hold no scored program')
    print(f'{args.task}: re-evaluating {len(pool)} candidate(s) x {args.repeats} at time scale {args.time_scale}')
    chosen = reevaluate(task, pool, args.repeats)
    print(f"chosen {chosen['id']} ({chosen['source']}): mean {chosen['mean']:.4f}, lowest {chosen['low']:.4f}")

    report = {'task': args.task, 'slug': task.slug, 'protocol_id': task.protocol_id, 'time_scale': args.time_scale,
              'repeats': args.repeats, 'runs': [str(r) for r in run_dirs], 'pick': args.pick, 'chosen': chosen['id'],
              'source': chosen['source'],
              'candidates': [{k: v for k, v in c.items() if k != 'code'} for c in pool]}
    if chosen['mean'] <= 0:
        print('the chosen program solves nothing at these time limits; nothing written')
        args.write = args.test = False
    project = (args.project or task.starter).resolve()
    if args.write:
        target = project / 'algorithms' / task.slug / 'solve.py'
        if target.exists() and not args.force:
            raise ValueError(f'{target} exists; pass --force to replace it')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((chosen['code'].rstrip() + task.data_loader).rstrip() + '\n')
        report['written'] = str(target)
        print(f'wrote {target}')
    if args.test:
        tool = task.starter / '.venv/bin/frontieror'
        done = subprocess.run([str(tool), 'test', task.slug], cwd=project, capture_output=True, text=True,
                              errors='replace')
        report['toolkit_test'] = {'exit_code': done.returncode, 'output': (done.stdout + done.stderr)[-4000:]}
        print(done.stdout[-2000:] + done.stderr[-1000:])
        print(f'frontieror test exit code {done.returncode}')
    out = args.output_dir / args.task
    out.mkdir(parents=True, exist_ok=True)
    (out / 'chosen.py').write_text(chosen['code'])
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(f'report: {out / "report.json"}')
    return 0 if not args.test or report['toolkit_test']['exit_code'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
