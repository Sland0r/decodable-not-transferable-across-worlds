#!/usr/bin/env bash
# Template for running one stage of the pipeline as a SLURM job. Adapt the
# resources and the environment activation to your cluster, then e.g.
#
#   sbatch --export=ALL,TARGET=all,STAGE=extract,ENV=lam examples/slurm/job.sbatch
#   sbatch --export=ALL,TARGET=table-3,STAGE=analyse examples/slurm/job.sbatch
#
#SBATCH --job-name=atomic-action
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

TARGET="${TARGET:-all}"          # an artifact (table-N, fig-N), a step name, or all
STAGE="${STAGE:-analyse render}"  # data, extract, analyse, render
ENV="${ENV:-}"                    # retro, lam, videoflextok, analysis (optional filter)

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# Activate the environment for this stage here, e.g.:
#   source /path/to/venv/bin/activate

python -m atomic_action.reproduce "$TARGET" --stage $STAGE ${ENV:+--env $ENV} --keep-going
