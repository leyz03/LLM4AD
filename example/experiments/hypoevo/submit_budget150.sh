#!/bin/bash
#SBATCH --job-name=hypoevo-b150
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# Submit from the repository root. Budget: 40 runs x 150 calls = at most 6,000 LLM calls.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY=.venv-hypoevo/bin/python
OUT=example/experiments/hypoevo/outputs/budget150
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
$PY example/experiments/hypoevo/run_experiment.py --run \
    --config example/experiments/hypoevo/config_budget150.json \
    --output-dir "$OUT" --jobs 10
status=$?
echo "experiment exit $status at $(date -Is)"
# Diagnostics are offline (no LLM calls) and also cover partial logs of incomplete runs.
$PY example/experiments/hypoevo/diagnose.py "$OUT" --jobs 14
echo "diagnostics exit $? at $(date -Is)"
exit $status
