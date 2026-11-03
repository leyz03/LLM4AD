#!/bin/bash
#SBATCH --job-name=mec-offline
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# PLAN_niching.md §5 step 2, no LLM calls: 9 human baselines + 16 seed algorithms on the MEC task,
# search 2 instances x 3 runs and test 6 instances x 10 runs, 30,000 evaluations per run.
# First certifies a feasible instance seed per instance (writes seeds/mec_instances.json); the
# earlier unselected-instance results are kept in outputs/mec_offline_v1_unselected.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "mec-offline start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
.venv-hypoevo/bin/python example/experiments/hypoevo/mec_offline.py --select-instances --workers "$SLURM_CPUS_PER_TASK"
echo "mec-offline end $(date -Is)"
