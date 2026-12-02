#!/usr/bin/env bash
# Evaluator (mission): B1 = B0 + sampled-world search K=32 W=4 against champion, rush and snapshot:B0, DEV seeds 1-50,
# both seats, traced, as 8 workers in tmux on polyai-eval. Merge with tools/merge_polybots_evals.py afterwards.
set -euo pipefail
cd ~/polyAI
B0=$HOME/polyAI/runs/PolybotsCombat-v0__polybots_az_cpu_oumaji_s1__1__1796109974/model_checkpoint_6832896.cleanrl_model
CRITIC=$HOME/polyAI/fog_critic_oumaji_s1.pt
STARTS=(1 8 15 21 27 33 39 45); COUNTS=(7 7 6 6 6 6 6 6)
for i in "${!STARTS[@]}"; do
  s=${STARTS[$i]}; n=${COUNTS[$i]}
  tmux new -d -s b1w$i "cd ~/polyAI && KEVINZ_BOT_SRC=\$HOME/kevinz-bot/src OMP_NUM_THREADS=1 .venv/bin/python tools/search_polybots.py \
    --model-path $B0 --learner-tribe oumaji --map 1 --seats 1 2 --opponents champion_polybots rush snapshot:$B0 \
    --first-seed $s --seeds $n --k 32 --worlds 4 --reply --reply-model champion --fog-critic $CRITIC --trace \
    --eval-id mission_b1_w$i --output-root ~/evalw > ~/b1w$i.log 2>&1"
done
tmux ls
