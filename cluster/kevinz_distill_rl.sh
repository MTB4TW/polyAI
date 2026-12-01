#!/usr/bin/env bash
# RL from a checkpoint distilled from kevinz917's champion (docs/distillation.md), on their engine.
#
#   INIT=runs/init/d332k_sp.cleanrl_model TOTAL=2000000 NUM_ENVS=8 bash cluster/kevinz_distill_rl.sh
#
# What it does:
#   - starts from INIT (policy and its distilled privileged critic, X.cleanrl_model.privileged_critic.pt), with the
#     network architecture recorded in INIT's sidecar (spatial_resnet_composed or spatial_resnet_composed_wide);
#   - keeps the policy near INIT early on: --teacher checkpoint:INIT adds TEACHER_COEF * KL(INIT || policy) to the
#     PPO loss, decaying linearly to 0 over TEACHER_DECAY of training (py_rl/cleanrl/cleanrl/anchor_kl.py);
#   - opponents: CHAMPION_PROB of the games kevinz917's raw champion, the rest league snapshots (INIT frozen, plus
#     this run's own snapshots); both seats, 11x11 Drylands, Bardur mirror, their engine (rules 123);
#   - REWARD=outcome (default): win +1, loss -1, nothing else. The distilled critic was fitted to the teacher's
#     value and the game outcome on that scale, so no critic warm-up is needed. REWARD=shaped uses the league recipe's
#     shaped reward (cluster/combat_selfplay_v2.env) instead; then set CRITIC_WARMUP (the critic's scale is wrong).
# Needs their clone and virtualenv (KEVINZ_BOT_SRC, KEVINZ_BOT_PYTHON) and their engine wheel in this repo's venv.
# CPU env workers; the learner takes DEVICE (cuda on a GPU node). Each env worker runs one champion server.
set -euo pipefail
cd "$(dirname "$0")/.."
INIT=${INIT:?set INIT to the distilled .cleanrl_model}
TOTAL=${TOTAL:-2000000}
NUM_ENVS=${NUM_ENVS:-8}
TORCH_THREADS=${TORCH_THREADS:-2}
SAVE_EVERY=${SAVE_EVERY:-100000}
SEED=${SEED:-1}
EXP_NAME=${EXP_NAME:-kevinz_distill_rl}
CHAMPION=${CHAMPION:-kevinz:champion}
CHAMPION_PROB=${CHAMPION_PROB:-0.5}
TEACHER_COEF=${TEACHER_COEF:-1.0}
TEACHER_DECAY=${TEACHER_DECAY:-0.5}
REWARD=${REWARD:-outcome}
CRITIC_WARMUP=${CRITIC_WARMUP:-0}
DEVICE_ARGS=${DEVICE_ARGS:-}            # e.g. "--cuda" on a GPU node, per ppo.py's device flags
LOGPROB_TOL=${LOGPROB_TOL:-1e-3}
PY=${PYTHON:-.venv/bin/python}
[ -x "$PY" ] || PY="$(git rev-parse --git-common-dir)/../.venv/bin/python"
JDK="$(find -L .runtime "$(git rev-parse --git-common-dir)/../.runtime" -maxdepth 4 -name javac 2>/dev/null | head -n 1 || true)"
[ -n "$JDK" ] && export PATH="$(dirname "$JDK"):$PATH"

source cluster/combat_selfplay_v2.env   # reward weights and league defaults (overridden below)
if [ "$REWARD" = outcome ]; then
  export POLYVISION_COMBAT_REWARD_WIN=1 POLYVISION_COMBAT_REWARD_LOSS=-1 POLYVISION_COMBAT_REWARD_TIMEOUT=0
  export POLYVISION_COMBAT_REWARD_EARLY_WIN=0 POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL=0
  export POLYVISION_COMBAT_REWARD_TURN_PENALTY=0 POLYVISION_COMBAT_REWARD_SHAPING_SCALE=0
fi
ARCH=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]+'.action_interface.json'))['network_arch'])" "$INIT")
export POLYVISION_ENGINE=polybots POLYVISION_POLYBOTS_ENGINE_MODULE=tools.kevinz_bot.engine
export POLYVISION_PHASE=2 POLYVISION_COMBAT_MODE=1 POLYVISION_RULES=polytopia_2_15 POLYVISION_MAX_TURNS=20
export POLYVISION_INFO_MODE=fast POLYVISION_POLYBOTS_LEARNER_TRIBES=4 POLYVISION_POLYBOTS_OPPONENT_TRIBES=4
export KEVINZ_BOT_MAX_ROUNDS=${KEVINZ_BOT_MAX_ROUNDS:-60}
export POLYVISION_COMBAT_LEAGUE=1 POLYVISION_COMBAT_LEAGUE_SELF=1
export POLYVISION_COMBAT_LEAGUE_GLOB="$(cd "$(dirname "$INIT")" && pwd)/$(basename "$INIT")"
export POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB=0 POLYVISION_COMBAT_LEAGUE_SWAP_PROB=0.5
export POLYVISION_COMBAT_LEAGUE_MAX_SELF=${MAX_SELF:-8}
export POLYVISION_COMBAT_LEAGUE_SCRIPTED="$CHAMPION" POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB="$CHAMPION_PROB"
export OMP_NUM_THREADS=1
echo "[KEVINZ_DISTILL_RL] init=$INIT arch=$ARCH total=$TOTAL envs=$NUM_ENVS champion=$CHAMPION p=$CHAMPION_PROB reward=$REWARD teacher=$TEACHER_COEF/$TEACHER_DECAY"
exec "$PY" py_rl/cleanrl/cleanrl/ppo.py --total-timesteps "$TOTAL" --num-envs "$NUM_ENVS" --num-steps 128 --seed "$SEED" \
    --gamma 0.99 --gamma-per-turn --no-clip-vloss --learning-rate 1e-4 --update-epochs 4 --target-kl 0.02 \
    --ent-coef 0.005 --no-anneal-lr --torch-threads "$TORCH_THREADS" --network-arch "$ARCH" \
    --actor-mode legal_features --max-legal-actions 512 --privileged-critic --critic-warmup-steps "$CRITIC_WARMUP" \
    --init-from "$INIT" --teacher "checkpoint:$INIT" --teacher-coef "$TEACHER_COEF" --teacher-decay-frac "$TEACHER_DECAY" \
    --old-logprob-recompute-tol "$LOGPROB_TOL" --save-model --save-frequency "$SAVE_EVERY" \
    --exp-name "$EXP_NAME" $DEVICE_ARGS ${EXTRA_PPO_ARGS_APPEND:-}
