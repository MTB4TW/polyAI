#!/bin/bash
# Kevinz diagnostic of one checkpoint on Farmshare CPUs: argmax against kevinz917's raw champion (and the rush bot)
# on their engine, map seeds 1..SEEDS in both seats (tools/evaluate_polybots.py --engine kevinz).
#
#   MODEL_PATH=runs/init/d332k_sp.cleanrl_model EVAL_ID=kevinz_diag_d332k_sp_200 SEEDS=200 \
#       BASELINE=outputs/evaluations/kevinz_diag_riders8m_vs_champion_raw_11 sbatch cluster/kevinz_eval.sbatch
#
# A W&B artifact instead of a path: ARTIFACT=distill_d332k_sp:latest (downloaded to runs/wandb_eval/NAME).
# These are diagnostics, not canonical results (CLAUDE.md rule 2). Commit the evaluation folder afterwards.
#SBATCH --job-name=kz_eval
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${EVAL_ID:?set EVAL_ID}"
if [ -n "${ARTIFACT:-}" ]; then
    DEST=runs/wandb_eval/${ARTIFACT%%:*}
    .venv/bin/python tools/wandb_checkpoint.py --entity polyai-stanford download "$ARTIFACT" --dest "$DEST"
    MODEL_PATH=$(ls "$DEST"/*.cleanrl_model | head -1)
fi
: "${MODEL_PATH:?set MODEL_PATH or ARTIFACT}"
export PATH=$HOME/polyAI/.runtime/jdk-11.0.22+7/bin:$PATH
export KEVINZ_BOT_SRC=${KEVINZ_BOT_SRC:-$HOME/kevinz-bot/src} KEVINZ_BOT_PYTHON=${KEVINZ_BOT_PYTHON:-$HOME/kevinz-bot/.venv/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
echo "[KZ_EVAL] host=$(hostname) model=$MODEL_PATH seeds=${SEEDS:-200} commit=$(git rev-parse --short HEAD)"
exec .venv/bin/python tools/evaluate_polybots.py --engine kevinz --model-path "$MODEL_PATH" \
    --opponents ${OPPONENTS:-kevinz:champion rush} --seeds "${SEEDS:-200}" --max-turns "${MAX_TURNS:-30}" \
    --max-rounds "${MAX_ROUNDS:-30}" --eval-id "$EVAL_ID" ${BASELINE:+--baseline "$BASELINE"}
