#!/usr/bin/env bash
# Evaluator (mission): B1 = B0 + sampled-world search K=32 W=4, DEV seeds, both seats, traced, as 8 workers in tmux
# on polyai-eval. Merge with tools/merge_polybots_evals.py afterwards.
#   FIRST=1 LAST=50 OPPS="champion_polybots rush snapshot:B0" TAG=mission_b1 bash cluster/cloud/eval_b1_grid.sh
# OPPS may say snapshot:B0 for the B0 checkpoint.
set -euo pipefail
cd ~/polyAI
B0=$HOME/polyAI/runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model
CRITIC=$HOME/polyAI/fog_critic_oumaji_s1.pt
FIRST=${FIRST:-1}; LAST=${LAST:-50}; TAG=${TAG:-mission_b1}; WORKERS=${WORKERS:-8}
OPPS=${OPPS:-"champion_polybots rush snapshot:B0"}; OPPS=${OPPS//snapshot:B0/snapshot:$B0}
total=$((LAST - FIRST + 1)); s=$FIRST
for ((i = 0; i < WORKERS; i++)); do
  n=$(( total / WORKERS + (i < total % WORKERS ? 1 : 0) )); [ "$n" -gt 0 ] || continue
  tmux new -d -s ${TAG}_w$i "cd ~/polyAI && KEVINZ_BOT_SRC=\$HOME/kevinz-bot/src OMP_NUM_THREADS=1 .venv/bin/python tools/search_polybots.py \
    --model-path $B0 --learner-tribe oumaji --map 1 --seats 1 2 --opponents $OPPS \
    --first-seed $s --seeds $n --k 32 --worlds 4 --reply --reply-model champion --fog-critic $CRITIC --trace \
    --eval-id ${TAG}_w$i --output-root ~/evalw > ~/${TAG}_w$i.log 2>&1"
  s=$((s + n))
done
tmux ls
