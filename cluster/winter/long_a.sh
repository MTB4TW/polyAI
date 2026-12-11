#!/usr/bin/env bash
# Winter-break overnight run A (Dec 11, 2026): coach_s11_1500k continued for the whole night with the s11 recipe
# (cluster/combat_coach_v1.env, no anchor) plus the existing economy / giant knobs. No contract change: same
# interface as s11, so its checkpoints drop straight into the live bot. Question it answers: does more time help?
#
#   bash cluster/winter/long_a.sh            (TOTAL_TIMESTEPS, NUM_ENVS, EXP_NAME overridable)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="${PYTHONPATH:-/Users/kevinlai/engine-fast-patched}"
export KEVINZ_BOT_SRC="${KEVINZ_BOT_SRC:-/Users/kevinlai/repos/kevinz-bot/src}"
export INIT_FROM="${INIT_FROM:-runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model}"
export LEAGUE_GLOB="${LEAGUE_GLOB-$INIT_FROM}"
export COACH_ANCHOR=0              # the anchor froze behaviour in every coach-v1 run (handback)
export CRITIC_WARMUP="${CRITIC_WARMUP:-50000}"   # new reward terms: short critic-only warm-up
# economy: pay city levels (Devin's LEVEL_UP, s15 raised levels by t15) and charge stars carried past 8 at END_TURN
export POLYVISION_COMBAT_REWARD_LEVEL_UP="${POLYVISION_COMBAT_REWARD_LEVEL_UP:-1.0}"
export POLYVISION_COMBAT_REWARD_STAR_HOARD="${POLYVISION_COMBAT_REWARD_STAR_HOARD:-0.05}"
export POLYVISION_COMBAT_REWARD_STAR_HOARD_THRESHOLD="${POLYVISION_COMBAT_REWARD_STAR_HOARD_THRESHOLD:-8}"
# giants: the coach recipe re-exports its own GIANT after every source, so set it through its variable
export POLYVISION_COMBAT_REWARD_GIANT="${POLYVISION_COMBAT_REWARD_GIANT:-5}"
export RECIPE=cluster/combat_coach_v1.env
export EXP_NAME="${EXP_NAME:-kevin_winter_longA}"
export TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
export NUM_ENVS="${NUM_ENVS:-8}" TORCH_THREADS="${TORCH_THREADS:-3}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}"
# Mac GPU (MPS): the PPO update takes ~10 s per 1024 steps there vs 30-50 s on CPU; GPU maths needs the looser
# old-logprob recompute tolerance (coach v1 handback: >= 0.05).
export DEVICE="${DEVICE:-mps}" RECOMPUTE_TOL="${RECOMPUTE_TOL:-0.05}"
export SAVE_EVERY="${SAVE_EVERY:-250000}" TRACK="${TRACK:-1}"
exec caffeinate -i -s bash cluster/cloud/train.sh
