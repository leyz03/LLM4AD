#!/bin/bash
#SBATCH --job-name=tsp-pilot
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# PLAN_niching.md §5 step 4 on EoH-S TSP (§4.8): EoH and PartEvo x 3 seeds, 300k tokens per run (max_calls 2000 is only a
# runaway guard), LLM-initialized populations as in EoH-S, PartEvo niche log on. Real LLM calls.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "tsp-pilot start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
.venv-hypoevo/bin/python example/experiments/hypoevo/run_experiment.py --run \
    --config example/experiments/hypoevo/config_tsp_eohs.json \
    --output-dir example/experiments/hypoevo/outputs/tsp_eohs_pilot --jobs 6
echo "tsp-pilot end $(date -Is)"
