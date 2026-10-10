#!/bin/bash
#SBATCH --job-name=hypoevo-b150r
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# Resume the budget150 matrix with the SAME protocol (same config and hashed sources).
# Only runs that stopped on stop_reason=api_error are set aside (preserved, never deleted)
# under $OUT/_api_failed/ and rerun; the rerun is triggered by provider failure, never by
# score. Any other incomplete status (timeout, crash) stops the loop for manual review.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY=.venv-hypoevo/bin/python
OUT=example/experiments/hypoevo/outputs/budget150
MAX_RERUNS_PER_CELL=3
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "resume start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

set_aside_api_failures() {
    # Prints the number of runs moved; returns 1 if a non-API incomplete run exists.
    $PY - "$OUT" "$MAX_RERUNS_PER_CELL" <<'EOF'
import json, sys, time
from pathlib import Path
out, limit = Path(sys.argv[1]), int(sys.argv[2])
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
    if r.get('stop_reason') == 'api_error' and previous < limit:
        dest = out / '_api_failed' / f'{cell}-{previous + 1}-{time.strftime("%Y%m%dT%H%M%S")}'
        dest.parent.mkdir(exist_ok=True)
        run.rename(dest)
        moved += 1
        print(f'set aside {run} -> {dest} (calls={r.get("llm_calls")})', file=sys.stderr)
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
    echo "attempt $attempt: set aside $moved api_error runs at $(date -Is)"
    if [ "$attempt" -gt 1 ] && [ "$moved" = 0 ]; then
        echo "runner failed without api_error runs; stopping"; break
    fi
    [ "$moved" != 0 ] && sleep 300
    $PY example/experiments/hypoevo/run_experiment.py --run \
        --config example/experiments/hypoevo/config_budget150.json \
        --output-dir "$OUT" --jobs 10
    status=$?
    echo "runner exit $status at $(date -Is)"
    [ "$status" = 0 ] && break
done
$PY example/experiments/hypoevo/diagnose.py "$OUT" --jobs 14
echo "diagnostics exit $? at $(date -Is)"
exit $status
