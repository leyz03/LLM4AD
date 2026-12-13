"""Failures and scores by instance size, to measure what size classes (frontieror_task.py: size_weights, size_prompt)
change. No LLM calls, no evaluations: it reads what other scripts wrote.

  report.json of frontieror_generator_check.py   the panel's runs on fresh instances, held out from every search:
                                                 the measurement to trust. Put the runs to compare in the panel with
                                                 --extra <run dir>:best
  run directories of run_experiment.py           the run's result program on its test split, or on its search
                                                 instances when it has none (then the comparison is biased: the search
                                                 chose the program on these instances)

A generated instance is small when its kind is 'small' (every fourth one); a public one when its name starts with tiny.

    python frontieror_size_report.py --check outputs/generator_check/hoffman1993/report.json
    python frontieror_size_report.py --runs 'outputs/size_ab/hoffman1993/*/*'
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def size_of(name, kind=None, size=None):
    if size in ('small', 'large'):
        return size
    if kind is not None:
        return 'small' if kind == 'small' else 'large'
    return 'small' if name.startswith('tiny') else 'large'


def summarize(rows):
    """rows: dicts with program, size, status, score. {program: {size: {instances, failures, mean}}}."""
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        table[r['program']][r['size']].append(r)
    return {p: {s: {'instances': len(rs), 'failures': sum(r['status'] != 'ok' for r in rs),
                    'mean': fmean(r['score'] for r in rs)} for s, rs in sorted(by.items())}
            for p, by in table.items()}


def from_check(path):
    report = json.loads(Path(path).read_text())
    return [{'program': r['program'], 'size': size_of(r['instance'], r.get('kind')), 'status': r['status'],
             'score': r['score']} for r in report['rows']]


def from_runs(patterns):
    rows, notes = [], []
    for pattern in patterns:
        for folder in sorted(glob.glob(pattern)):
            path = Path(folder) / 'result.json'
            if not path.is_file():
                continue
            result = json.loads(path.read_text())
            tested = result.get('test') or {}
            if not result.get('held_out'):
                notes.append(folder)
            for name, run in (tested.get('instances') or {}).items():
                rows.append({'program': folder, 'size': size_of(name, size=run.get('size')), 'status': run['status'],
                             'score': run['score']})
    return rows, notes


def show(summary):
    print(f"{'program':<60} {'size':<6} {'n':>4} {'failed':>7} {'mean score':>11}")
    for program, by in summary.items():
        for size, s in by.items():
            print(f"{program[-60:]:<60} {size:<6} {s['instances']:>4} {s['failures']:>7} {s['mean']:>11.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', help="report.json of frontieror_generator_check.py")
    parser.add_argument('--runs', nargs='+', help='run directories (glob patterns) of run_experiment.py')
    parser.add_argument('--json', help='also write the summary here')
    args = parser.parse_args()
    if not args.check and not args.runs:
        parser.error('give --check or --runs')
    summary = {}
    if args.check:
        summary.update(summarize(from_check(args.check)))
    if args.runs:
        rows, notes = from_runs(args.runs)
        summary.update(summarize(rows))
        if notes:
            print(f'{len(notes)} run(s) have no held-out split: their rows are search instances, which favour them')
    show(summary)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
