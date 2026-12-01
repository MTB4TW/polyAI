#!/bin/bash
# Distil the teacher's labels into our network on a Farmshare GPU (tools/kevinz_distill/train.py).
#
#   DATA="runs/distill_data/riders_selfplay" INTERFACE=runs/init/riders_final_4m.cleanrl_model \
#       OUT=runs/distill/riders_sp INIT_FROM=runs/init/riders_final_4m.cleanrl_model \
#       sbatch -A operator cluster/kevinz_distill_train.sbatch
#
# INIT_FROM is optional (same architecture only). Extra train.py flags go in ARGS (e.g. "--epochs 4").
#SBATCH --job-name=kz_distill_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${DATA:?set DATA (one or more shard folders, space-separated)}" "${INTERFACE:?set INTERFACE}" "${OUT:?set OUT}"
export PYTHONUNBUFFERED=1
echo "[TRAIN] host=$(hostname) data=$DATA out=$OUT init=${INIT_FROM:-none} args=${ARGS:-} commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
exec .venv/bin/python tools/kevinz_distill/train.py --data $DATA --out "$OUT" --interface "$INTERFACE" \
    --device cuda --threads 8 ${INIT_FROM:+--init-from "$INIT_FROM"} ${ARGS:-}
