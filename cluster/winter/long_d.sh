#!/usr/bin/env bash
# Winter-break run D (Dec 11, 2026): run B continued (--init-from its 1M checkpoint) with B's whole winter recipe and
# no turn cap: POLYVISION_POLYBOTS_GAME_TURNS=off (200-turn safety stop; the encoder horizon stays 20, so its
# checkpoints still load in the live bot), per-game metrics on (game turns, truncation reasons, stars by stage).
# League: the s11 snapshot as in B, plus D's own snapshots. Restarts itself after a crash (resumes the newest
# *.resume.pt of this EXP_NAME). Run B's recipe, for reference:
#   run B (Dec 11, 2026): coach_s11_1500k continued with Kevin's winter behaviour list switched
# on. Same recipe as run A (cluster/combat_coach_v1.env, no anchor, level_up + star_hoard + giant 5), plus:
#   monuments  POLYVISION_POLYBOTS_MONUMENTS=1 (CHANGELOG 123; --init-from widens s11, the critic is kept) and a
#              monument reward that grows with the level of the city holding it (winter_rewards.py)
#   giants     GIANT 5 per giant owned (run A) + GIANT_USE per HP a giant removes + GIANT_KILL
#   variety    UNIT_DIVERSITY (first unit of each non-warrior/rider type per game) + UNIT_TYPES potential
#   economy    STAR_SPEND per star spent, on top of STAR_HOARD above 8 stars and LEVEL_UP; FRONTLINE_ROAD
#   explorers  EXPLORER_WASTE penalty for an explorer once 85% of the map is revealed
#   movement   UNIT_EXPOSED 1.5 / EXPOSED_LOSS 1.0 (coach v1: 1.0 / 0.5): parking units where they die costs more
#   metrics    POLYVISION_POLYBOTS_METRICS=1: attack matrix, giants, unit mix, stars, monuments... in W&B (metrics/...)
# Checkpoints carry +monuments_v1, so the live bot loads them with monuments on automatically.
#   bash cluster/winter/long_d.sh            (every setting overridable from the environment)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="${PYTHONPATH:-/Users/kevinlai/engine-fast-patched}"
export KEVINZ_BOT_SRC="${KEVINZ_BOT_SRC:-/Users/kevinlai/repos/kevinz-bot/src}"
export INIT_FROM="${INIT_FROM:-runs/init/winterB_1000k/model_checkpoint_1000000.cleanrl_model}"
export LEAGUE_GLOB="${LEAGUE_GLOB-runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model}"
export COACH_ANCHOR=0
export CRITIC_WARMUP="${CRITIC_WARMUP:-50000}"
export POLYVISION_POLYBOTS_MONUMENTS="${POLYVISION_POLYBOTS_MONUMENTS:-1}"
export POLYVISION_POLYBOTS_METRICS="${POLYVISION_POLYBOTS_METRICS:-1}"
R=POLYVISION_COMBAT_REWARD
export ${R}_LEVEL_UP="${POLYVISION_COMBAT_REWARD_LEVEL_UP:-1.0}"
export ${R}_STAR_HOARD="${POLYVISION_COMBAT_REWARD_STAR_HOARD:-0.05}"
export ${R}_STAR_HOARD_THRESHOLD="${POLYVISION_COMBAT_REWARD_STAR_HOARD_THRESHOLD:-8}"
export ${R}_GIANT="${POLYVISION_COMBAT_REWARD_GIANT:-5}"
export ${R}_MONUMENT="${POLYVISION_COMBAT_REWARD_MONUMENT:-2.0}"
export ${R}_MONUMENT_CITY_LEVEL="${POLYVISION_COMBAT_REWARD_MONUMENT_CITY_LEVEL:-0.5}"
export ${R}_EXPLORER_WASTE="${POLYVISION_COMBAT_REWARD_EXPLORER_WASTE:-1.0}"
export ${R}_UNIT_DIVERSITY="${POLYVISION_COMBAT_REWARD_UNIT_DIVERSITY:-0.5}"
export ${R}_UNIT_TYPES="${POLYVISION_COMBAT_REWARD_UNIT_TYPES:-0.2}"
export ${R}_GIANT_USE="${POLYVISION_COMBAT_REWARD_GIANT_USE:-0.05}"
export ${R}_GIANT_KILL="${POLYVISION_COMBAT_REWARD_GIANT_KILL:-0.5}"
export ${R}_STAR_SPEND="${POLYVISION_COMBAT_REWARD_STAR_SPEND:-0.015}"
export ${R}_FRONTLINE_ROAD="${POLYVISION_COMBAT_REWARD_FRONTLINE_ROAD:-0.1}"
export ${R}_UNIT_EXPOSED="${POLYVISION_COMBAT_REWARD_UNIT_EXPOSED:-1.5}"
export ${R}_EXPOSED_LOSS="${POLYVISION_COMBAT_REWARD_EXPOSED_LOSS:-1.0}"
export POLYVISION_POLYBOTS_GAME_TURNS="${POLYVISION_POLYBOTS_GAME_TURNS:-off}"
export RECIPE=cluster/combat_coach_v1.env
export EXP_NAME="${EXP_NAME:-kevin_winter_longD}"
export TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20000000}"
export NUM_ENVS="${NUM_ENVS:-8}" TORCH_THREADS="${TORCH_THREADS:-3}" MINIBATCH_SIZE="${MINIBATCH_SIZE:-256}"
# Mac GPU (MPS), as run A: GPU maths needs the looser old-logprob recompute tolerance (coach v1 handback: >= 0.05).
export DEVICE="${DEVICE:-mps}" RECOMPUTE_TOL="${RECOMPUTE_TOL:-0.05}"
export SAVE_EVERY="${SAVE_EVERY:-250000}" TRACK="${TRACK:-1}"
for attempt in $(seq 1 "${MAX_RESTARTS:-20}"); do
  caffeinate -i -s bash cluster/cloud/train.sh && exit 0
  echo "[long_d] train.sh stopped (attempt $attempt); resuming in 60 s" >&2
  sleep 60
done
exit 1
