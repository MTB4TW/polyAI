#!/usr/bin/env bash
# Winter-break run C (Dec 11, 2026): run A's recipe (coach_s11_1500k, combat_coach_v1.env, no anchor, LEVEL_UP,
# STAR_HOARD, GIANT 5) with no turn cap (POLYVISION_POLYBOTS_GAME_TURNS=off: 200-turn safety stop; the encoder
# horizon stays 20, so its checkpoints drop into the live bot) and per-game metrics on (game turns, truncation
# reasons, stars by stage). Question: do longer games, with fewer timeouts, help?
#
#   bash cluster/winter/long_c.sh            (TOTAL_TIMESTEPS, NUM_ENVS, EXP_NAME overridable)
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
export POLYVISION_POLYBOTS_GAME_TURNS="${POLYVISION_POLYBOTS_GAME_TURNS:-off}"
export POLYVISION_POLYBOTS_METRICS="${POLYVISION_POLYBOTS_METRICS:-1}"
export RECIPE=cluster/combat_coach_v1.env
export EXP_NAME="${EXP_NAME:-kevin_winter_longC}"
export TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
export NUM_ENVS="${NUM_ENVS:-8}" TORCH_THREADS="${TORCH_THREADS:-3}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}"
# Mac GPU (MPS): the PPO update takes ~10 s per 1024 steps there vs 30-50 s on CPU; GPU maths needs the looser
# old-logprob recompute tolerance (coach v1 handback: >= 0.05).
export DEVICE="${DEVICE:-mps}" RECOMPUTE_TOL="${RECOMPUTE_TOL:-0.05}"
export SAVE_EVERY="${SAVE_EVERY:-250000}" TRACK="${TRACK:-1}"
# Runs for days: after a crash, train.sh resumes from the newest *.resume.pt of this EXP_NAME (up to 20 times).
for attempt in $(seq 1 "${MAX_RESTARTS:-20}"); do
  caffeinate -i -s bash cluster/cloud/train.sh && exit 0
  echo "[long_c] train.sh stopped (attempt $attempt); resuming in 60 s" >&2
  sleep 60
done
exit 1
