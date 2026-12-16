#!/usr/bin/env bash
# Phase 1 fair-search evaluations: wait for the training run to exit, then run every evaluation in parallel.
cd "$HOME/polyAI-search" || exit 1
export KEVINZ_BOT_SRC=$HOME/kevinz-bot/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "cleanrl/ppo.py" >/dev/null; do sleep 60; done
echo "training exited at $(date -u +%H:%M)"
M=runs/oumaji_s1/model_checkpoint_6832896.cleanrl_model
F=$HOME/polyAI-search/fog_critic_oumaji_s1.pt
P=.venv/bin/python
O=fair/out; mkdir -p $O
run() { local id=$1; shift; $P tools/search_polybots.py --model-path $M --learner-tribe oumaji --seeds 50 --eval-id $id --output-root $O "$@" > fair/$id.log 2>&1 & }
run fair_reply_k32_vs_champion      --k 32 --reply --reply-model champion --fog-critic $F --opponents champion_polybots
run fair_reply_k32_vs_sample        --k 32 --reply --reply-model champion --fog-critic $F --opponents champion_polybots:sample
run fair_reply_k32_vs_rush          --k 32 --reply --reply-model champion --fog-critic $F --opponents rush
run fogcritic_exactreply_k32_vs_champion --k 32 --reply --reply-model exact --fog-critic $F --opponents champion_polybots
run oracle_modelreply_k32_vs_sample --k 32 --reply --reply-model champion --opponents champion_polybots:sample
run plain_k1_vs_sample              --k 1 --opponents champion_polybots:sample
run fair_reply_k64_vs_champion      --k 64 --reply --reply-model champion --fog-critic $F --opponents champion_polybots
wait
echo "all done at $(date -u +%H:%M)"
