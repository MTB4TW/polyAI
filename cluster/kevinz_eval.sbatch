#!/bin/bash
# Kevinz diagnostic of one checkpoint on Farmshare CPUs: argmax against kevinz917's raw champion (and the rush bot)
# on their engine, map seeds 1..SEEDS in both seats (tools/evaluate_polybots.py --engine kevinz).
#
#   MODEL_PATH=runs/init/d332k_sp.cleanrl_model EVAL_ID=kevinz_diag_d332k_sp_200 SEEDS=200 \
#       BASELINE=outputs/evaluations/kevinz_diag_riders8m_vs_champion_raw_11 sbatch cluster/kevinz_eval.sbatch
#
# On polybots-engine as Oumaji against the champion ported to numpy (the setup Devin's runs train in):
#
#   ENGINE=polybots LEARNER_TRIBE=oumaji MODEL_PATH=... EVAL_ID=polybots_diag_X_oumaji_vs_champion_s200 \
#       sbatch -A operator cluster/kevinz_eval.sbatch
#
# (opponents default to `champion_polybots rush` there, and the turn limit to the checkpoint's horizon, 20).
# POLICY=sampled samples our moves as training does (default argmax).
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
ENGINE=${ENGINE:-kevinz}
if [ "$ENGINE" = kevinz ]; then
    ENGINE_ARGS=(--max-turns "${MAX_TURNS:-30}" --max-rounds "${MAX_ROUNDS:-30}")
    OPPONENTS=${OPPONENTS:-kevinz:champion rush}
else
    ENGINE_ARGS=(--learner-tribe "${LEARNER_TRIBE:-oumaji}" ${MAX_TURNS:+--max-turns "$MAX_TURNS"})
    OPPONENTS=${OPPONENTS:-champion_polybots rush}
fi
echo "[KZ_EVAL] host=$(hostname) engine=$ENGINE model=$MODEL_PATH seeds=${SEEDS:-200} commit=$(git rev-parse --short HEAD)"
exec .venv/bin/python tools/evaluate_polybots.py --engine "$ENGINE" --model-path "$MODEL_PATH" \
    --opponents $OPPONENTS --seeds "${SEEDS:-200}" "${ENGINE_ARGS[@]}" \
    ${POLICY:+--policy "$POLICY"} --eval-id "$EVAL_ID" ${BASELINE:+--baseline "$BASELINE"}
