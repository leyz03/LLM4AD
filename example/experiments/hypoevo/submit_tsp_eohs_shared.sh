#!/bin/bash
#SBATCH --job-name=tsp-shared
#SBATCH --account=fc_evnetwork
#SBATCH --partition=savio3_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=example/experiments/hypoevo/outputs/slurm-%x-%j.out
# PLAN_niching.md §4.9: EoH and PartEvo x 3 seeds on EoH-S TSP, both starting from the same 16-program
# population per seed (seeds/tsp_eohs_init_<seed>.json, from shared_init.py), 300 LLM calls of evolution per run,
# no token cap. PartEvo niche log on. Real LLM calls.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPYCACHEPREFIX=/tmp/hypoevo-pycache-$SLURM_JOB_ID
echo "tsp-shared start $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
.venv-hypoevo/bin/python example/experiments/hypoevo/run_experiment.py --run \
    --config example/experiments/hypoevo/config_tsp_eohs_shared.json \
    --output-dir example/experiments/hypoevo/outputs/tsp_eohs_shared300 --jobs 6
echo "tsp-shared end $(date -Is)"
