#!/bin/bash
# Distillation data on Farmshare CPUs: one generate.py worker per array task (tools/kevinz_distill/generate.py).
#
#   INTERFACE=runs/init/riders_final_4m.cleanrl_model OUT=runs/distill_data/riders_selfplay GAMES=50 \
#       sbatch --array=100-139 cluster/kevinz_distill_generate.sbatch
#
# The array index is the worker id, and the worker id sets the seeds (seed base + worker * 1e6 + game), so use ids
# no one else has used for the same OUT (Devin's Mac data used workers 0-3). Extra generate.py flags go in ARGS,
# e.g. ARGS="--mode student --student runs/distill/X.cleanrl_model --student-sampled" for a DAgger round.
# Needs kevinz917's clone and venv (docs/kevinz-bot.md); their code and weights stay out of git.
#SBATCH --job-name=kz_distill_gen
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${INTERFACE:?set INTERFACE to the checkpoint whose interface the data is encoded with}"
: "${OUT:?set OUT, a directory under runs/}"
GAMES=${GAMES:-50}
WORKER=${SLURM_ARRAY_TASK_ID:?submit as an array: --array=100-139}
export PATH=$HOME/polyAI/.runtime/jdk-11.0.22+7/bin:$PATH
export KEVINZ_BOT_SRC=${KEVINZ_BOT_SRC:-$HOME/kevinz-bot/src} KEVINZ_BOT_PYTHON=${KEVINZ_BOT_PYTHON:-$HOME/kevinz-bot/.venv/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
echo "[GEN] host=$(hostname) worker=$WORKER games=$GAMES interface=$INTERFACE out=$OUT args=${ARGS:-} commit=$(git rev-parse --short HEAD)"
exec .venv/bin/python tools/kevinz_distill/generate.py --out "$OUT" --interface "$INTERFACE" --games "$GAMES" \
    --worker "$WORKER" ${ARGS:-}
