#!/bin/bash
#SBATCH --job-name=hypoevo-b150-partevo
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# Fixed PartEvo (commit 1d3f2ed + init interrupt guard) under the budget150 protocol: same config,
# tasks, seeds, data, and model. The harness source hash changed (PartEvo added), so results go to a
# separate output directory. Budget: 10 runs x 150 calls = at most 1,500 LLM calls plus API-error reruns.
# Rerun rules are those of submit_budget150_resume2.sh: api_error runs are set aside (never deleted)
# and rerun with the same seed, at most 3 times per cell; a run whose search finished but whose
# held-out test evaluation failed is set aside once and stays the primary result for its cell;
# any other incomplete run stops the loop for manual review.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY=.venv-hypoevo/bin/python
OUT=example/experiments/hypoevo/outputs/budget150_partevo
MAX_RERUNS_PER_CELL=3
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "partevo start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

set_aside_api_failures() {
    # Prints the number of runs moved; returns 1 if a non-API incomplete run exists.
    [ -f "$OUT/resolved_config.json" ] || { echo 0; return 0; }
    $PY - "$OUT" "$MAX_RERUNS_PER_CELL" <<'EOF'
import json, sys, time
from pathlib import Path
out, limit = Path(sys.argv[1]), int(sys.argv[2])
max_calls = json.loads((out / 'resolved_config.json').read_text())['max_calls']
moved, blocked = 0, []
for result in sorted(out.glob('*/*/*/result.json')):
    run = result.parent
    if run.parts[-3].startswith('_'):
        continue
    r = json.loads(result.read_text())
    if r.get('status') == 'completed':
        continue
    cell = '-'.join(run.parts[-3:])
    previous = len(list((out / '_api_failed').glob(cell + '-*')))
    test_failed = len(list((out / '_test_eval_failed').glob(cell + '-*')))
    search_done = (r.get('status') == 'incomplete' and r.get('stop_reason') == 'budget_exhausted'
                   and r.get('llm_calls') == max_calls and not r.get('failed_calls')
                   and (r.get('test') or {}).get('score') is None)
    if r.get('stop_reason') == 'api_error' and previous < limit:
        dest = out / '_api_failed' / f'{cell}-{previous + 1}-{time.strftime("%Y%m%dT%H%M%S")}'
        dest.parent.mkdir(exist_ok=True)
        run.rename(dest)
        moved += 1
        print(f'set aside {run} -> {dest} (calls={r.get("llm_calls")})', file=sys.stderr)
    elif search_done and test_failed < 1:
        dest = out / '_test_eval_failed' / f'{cell}-{test_failed + 1}-{time.strftime("%Y%m%dT%H%M%S")}'
        dest.parent.mkdir(exist_ok=True)
        run.rename(dest)
        moved += 1
        print(f'set aside (test eval failed) {run} -> {dest}', file=sys.stderr)
    else:
        blocked.append(f'{cell}: status={r.get("status")} stop={r.get("stop_reason")} reruns={previous}')
# A worker killed before writing result.json also blocks (needs manual review).
for run in out.glob('*/*/*'):
    if run.is_dir() and not run.parts[-3].startswith('_') and any(run.iterdir()) \
            and not (run / 'result.json').exists():
        blocked.append(f'{"-".join(run.parts[-3:])}: no result.json')
print(moved)
if blocked:
    print('BLOCKED: ' + '; '.join(blocked), file=sys.stderr)
    sys.exit(1)
EOF
}

status=1
for attempt in 1 2 3 4 5 6 7 8; do
    moved=$(set_aside_api_failures) || { echo "non-API incomplete run; stopping for manual review"; break; }
    echo "attempt $attempt: set aside $moved runs at $(date -Is)"
    if [ "$attempt" -gt 1 ] && [ "$moved" = 0 ]; then
        echo "runner failed without api_error runs; stopping"; break
    fi
    [ "$moved" != 0 ] && sleep 300
    $PY example/experiments/hypoevo/run_experiment.py --run \
        --config example/experiments/hypoevo/config_budget150.json \
        --methods partevo --output-dir "$OUT" --jobs 10
    status=$?
    echo "runner exit $status at $(date -Is)"
    [ "$status" = 0 ] && break
done
# Diagnostics are offline (no LLM calls); test timeout is scaled by instance count as in budget150.
$PY example/experiments/hypoevo/diagnose.py "$OUT" --jobs 14
echo "diagnostics exit $? at $(date -Is)"
exit $status
