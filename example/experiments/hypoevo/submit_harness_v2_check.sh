#!/bin/bash
#SBATCH --job-name=harness-v2-check
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/global/home/users/zjl0512/LLM4AD/example/experiments/hypoevo/outputs/slurm-%x-%j.out
# Validation of the harness interface fixes (commit a67e406), pre-registered in PLAN_budget150.md
# (2026-10-11): CVRP, eoh + partevo, seeds 2024 2025, budget150 config. At most 600 LLM calls plus
# API-error reruns. Code runs from a clean worktree pinned to that commit so uncommitted edits in the
# main checkout cannot enter the run; outputs, venv and .env stay in the main checkout.
# Rerun rules are those of submit_budget150_resume2.sh.
set -uo pipefail
REPO=/global/home/users/zjl0512/LLM4AD
CODE=/global/home/users/zjl0512/LLM4AD-harness-v2
cd "$CODE"
PY=$REPO/.venv-hypoevo/bin/python
OUT=$REPO/example/experiments/hypoevo/outputs/harness_v2_check
MAX_RERUNS_PER_CELL=3
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "harness-v2 check start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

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
        --methods eoh partevo --tasks cvrp --seeds 2024 2025 \
        --dotenv "$REPO/.env" --output-dir "$OUT" --jobs 4
    status=$?
    echo "runner exit $status at $(date -Is)"
    [ "$status" = 0 ] && break
done
# Diagnostics are offline (no LLM calls); test timeout is scaled by instance count as in budget150.
$PY example/experiments/hypoevo/diagnose.py "$OUT" --jobs 8
echo "diagnostics exit $? at $(date -Is)"
exit $status
