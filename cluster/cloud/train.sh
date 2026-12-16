#!/usr/bin/env bash
# ==============================================================================
# Combat (Phase 2) PPO on polybots-engine on one cloud machine (docs/azure.md). Runs in the foreground; use
# cluster/cloud/launch.sh to run it in tmux with automatic resume. Re-running it with the same EXP_NAME resumes the
# newest checkpoint of that run (Spot eviction, reboot, STOP file).
#
#   EXP_NAME=polybots_az_1b TOTAL_TIMESTEPS=1000000000 bash cluster/cloud/train.sh
#
# Settings (environment variables; defaults are the long-run recipe, docs/azure.md "Recipe"):
#   EXP_NAME (required)  TOTAL_TIMESTEPS (required)
#   INIT_FROM=runs/init/combat_pcritic_t1_league_swap_4m.cleanrl_model   warm start (sidecar and, ideally, its
#                        .privileged_critic.pt beside it); INIT_FROM=none trains from scratch
#   CRITIC_WARMUP        steps of critic-only training with the policy frozen; default 0 when INIT_FROM has a saved
#                        privileged critic, else 500000
#   LEAGUE=1             self-play league: the scripted bot in LEAGUE_SIMPLE_PROB (0.5) of the games, otherwise a
#                        snapshot: the fixed LEAGUE_GLOB opponents (default: INIT_FROM itself) and the newest
#                        LEAGUE_MAX_SELF (16) of this run's own checkpoints, saved every SAVE_EVERY (2M) steps
#   POLYBOTS_OPPONENT=rush POLYBOTS_SWAP_PROB=0.5 POLYBOTS_MAP=1
#   LEARNER_TRIBES / OPPONENT_TRIBES  game tribe ids drawn per game (POLYVISION_POLYBOTS_LEARNER_TRIBES /
#                        _OPPONENT_TRIBES; default 4 / 7,13,10), e.g. LEARNER_TRIBES=10 for Oumaji
#   TRIBE_INPUTS=1       our tribe, the opponent's (from first contact), a met bit and its score in the observation
#                        (POLYVISION_TRIBE_INPUTS, CHANGELOG 123); a warm start without them grows at zero weight
#   TRIBE_GUESS=0.1      with TRIBE_INPUTS=1: the opponent-tribe guess head, trained with this weight
#                        (--opponent-tribe-aux-coef; 0 or unset: none)
#   NUM_ENVS             default: CPU count - 2 (the trainer's main thread and learner thread need a core each);
#                        three quarters of the CPUs on a machine without a GPU (the CPU learner needs the rest)
#   MINIBATCH_SIZE=512   as in the 4M league run (16 envs x 128 steps / 4 minibatches)
#   PRECISION=fp32       PPO update precision: fp32 | bf16 | fp16
#   DEVICE=mps           on a Mac: the learner on the Apple GPU (default: CUDA when nvidia-smi sees a GPU, else CPU)
#   ASYNC=1 TRIM=1 SHM=1 the speed options (CHANGELOG 104); 0 turns one off
#   TRACK=1 (W&B, after `wandb login`)  SEED=1  EXTRA_PPO_ARGS="..." (appended last, so it overrides)
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${EXP_NAME:?set EXP_NAME}"
: "${TOTAL_TIMESTEPS:?set TOTAL_TIMESTEPS}"
mkdir -p logs runs
# RECIPE=file.env: a recipe's settings (INIT_FROM, LEAGUE_GLOB, EXTRA_PPO_ARGS, ...) sourced before the defaults.
if [ -n "${RECIPE:-}" ]; then
    # shellcheck disable=SC1090
    source "$RECIPE"
fi
source .venv/bin/activate
# JDK 11 for the Tribes wrapper each env worker starts (bootstrap.sh installs it; on the Mac, .runtime/).
J11=$(ls -d /usr/lib/jvm/java-11-openjdk-*/bin "$PWD"/.runtime/jdk-11*/Contents/Home/bin 2>/dev/null | head -n 1 || true)
[ -n "$J11" ] && export PATH="$J11:$PATH"

export POLYVISION_ENGINE="polybots" POLYVISION_PHASE="2" POLYVISION_COMBAT_MODE="1"
export POLYVISION_SOLO_NO_OPPONENT_MODE="0" POLYVISION_INFO_MODE="fast"
export POLYVISION_MAX_TURNS="${POLYVISION_MAX_TURNS:-20}"
export POLYVISION_LEVEL_POOL_GLOB="levels/phase2_pool_1v1/train/*.csv"
export POLYVISION_POLYBOTS_OPPONENT="${POLYBOTS_OPPONENT:-rush}"
export POLYVISION_POLYBOTS_SWAP_PROB="${POLYBOTS_SWAP_PROB:-0.5}"
export POLYVISION_POLYBOTS_MAP="${POLYBOTS_MAP:-1}"
export POLYVISION_TRIBE_INPUTS="${TRIBE_INPUTS:-${POLYVISION_TRIBE_INPUTS:-0}}"
[ -n "${LEARNER_TRIBES:-}" ] && export POLYVISION_POLYBOTS_LEARNER_TRIBES="$LEARNER_TRIBES"
[ -n "${OPPONENT_TRIBES:-}" ] && export POLYVISION_POLYBOTS_OPPONENT_TRIBES="$OPPONENT_TRIBES"
export OMP_NUM_THREADS="1" MKL_NUM_THREADS="1" PYTHONUNBUFFERED="1"

USER_NUM_ENVS="${NUM_ENVS:-}"  # before the env files below, which default NUM_ENVS to 16
INIT_FROM="${INIT_FROM:-runs/init/combat_pcritic_t1_league_swap_4m.cleanrl_model}"
[ "$INIT_FROM" = "none" ] && INIT_FROM=""
SAVE_EVERY="${SAVE_EVERY:-2000000}"
LEAGUE="${LEAGUE:-1}"
if [ "$LEAGUE" = "1" ]; then
    # The scripted bot replaces SimpleAgent in the league's "simple" games.
    LEAGUE_GLOB="${LEAGUE_GLOB-$INIT_FROM}" LEAGUE_SNAPSHOT_EVERY="$SAVE_EVERY" \
        LEAGUE_MAX_SELF="${LEAGUE_MAX_SELF:-16}" source cluster/combat_selfplay_v2.env
else
    source cluster/combat_cap_all_v2.env
fi
# combat_cap_all_v2.env turned INIT_FROM into --init-from in EXTRA_PPO_ARGS; a resume must not pass it.
EXTRA_PPO_ARGS="$(echo "${EXTRA_PPO_ARGS:-}" | sed -E 's/--init-from [^ ]+//g')"

NPROC=$(nproc --all 2>/dev/null || sysctl -n hw.ncpu)
NUM_ENVS="${USER_NUM_ENVS:-$(( NPROC > 4 ? NPROC - 2 : 2 ))}"
NUM_STEPS="${NUM_STEPS:-128}"
MINIBATCH_SIZE="${MINIBATCH_SIZE:-512}"
NUM_MINIBATCHES=$(( NUM_ENVS * NUM_STEPS / MINIBATCH_SIZE ))
[ "$NUM_MINIBATCHES" -ge 1 ] || NUM_MINIBATCHES=1
SEED="${SEED:-1}"

if [ "${DEVICE:-}" = "mps" ]; then
    DEVICE_ARGS=(--no-cuda --mps --torch-threads "${TORCH_THREADS:-4}")  # Apple silicon (a Mac test of the recipe)
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    DEVICE_ARGS=(--cuda --torch-threads "${TORCH_THREADS:-4}")
else
    # CPU-only machine: the learner gets a quarter of the cores (the env workers the rest).
    DEVICE_ARGS=(--no-cuda --torch-threads "${TORCH_THREADS:-$(( NPROC / 4 > 4 ? NPROC / 4 : 4 ))}")
    NUM_ENVS="${USER_NUM_ENVS:-$(( NPROC * 3 / 4 > 2 ? NPROC * 3 / 4 : 2 ))}"
    NUM_MINIBATCHES=$(( NUM_ENVS * NUM_STEPS / MINIBATCH_SIZE )); [ "$NUM_MINIBATCHES" -ge 1 ] || NUM_MINIBATCHES=1
fi
SPEED_ARGS=(--update-precision "${PRECISION:-fp32}")
[ -n "${TRIBE_GUESS:-}" ] && [ "${TRIBE_GUESS}" != "0" ] && SPEED_ARGS+=(--opponent-tribe-aux-coef "$TRIBE_GUESS")
[ "${ASYNC:-1}" = "1" ] && SPEED_ARGS+=(--async-update)
[ "${TRIM:-1}" = "1" ] && SPEED_ARGS+=(--trim-legal-padding)
[ "${SHM:-1}" = "1" ] && SPEED_ARGS+=(--shm-privileged-obs)

# Resume the newest checkpoint of this run if there is one (resume.py restores weights, optimizer, schedule,
# step count, return scale and random state; the run keeps writing into the same directory).
RUN_DIR=$(ls -d runs/PolybotsCombat-v0__"${EXP_NAME}"__"${SEED}"__* 2>/dev/null | sort | tail -n 1 || true)
START_ARGS=()
if [ -n "$RUN_DIR" ] && ls "$RUN_DIR"/*.resume.pt >/dev/null 2>&1; then
    echo "[CLOUD] resuming $RUN_DIR"
    START_ARGS=(--resume "$RUN_DIR")
elif [ -n "$INIT_FROM" ]; then
    [ -f "$INIT_FROM" ] && [ -f "$INIT_FROM.action_interface.json" ] \
        || { echo "INIT_FROM=$INIT_FROM or its .action_interface.json is missing (docs/azure.md, step 4)" >&2; exit 1; }
    WARMUP="${CRITIC_WARMUP:-}"
    if [ -z "$WARMUP" ]; then
        WARMUP=0
        [ -f "$INIT_FROM.privileged_critic.pt" ] || WARMUP=500000
    fi
    echo "[CLOUD] warm start from $INIT_FROM (critic warm-up with the policy frozen: $WARMUP steps)"
    START_ARGS=(--init-from "$INIT_FROM" --critic-warmup-steps "$WARMUP")
fi
if [ -n "$INIT_FROM" ] || [ -n "$RUN_DIR" ]; then
    TUNE_ARGS=(--learning-rate "${LR:-2.5e-4}" --target-kl 0.02 --ent-coef 0.01)
else
    TUNE_ARGS=(--learning-rate "${LR:-5e-4}" --target-kl 0.03 --ent-coef 0.02)
fi
TRACK_ARGS=()
[ "${TRACK:-1}" = "1" ] && TRACK_ARGS=(--track --wandb-project-name "${WANDB_PROJECT:-polyAI}" --wandb-entity "${WANDB_ENTITY:-polyai-stanford}")
read -r -a EXTRA_ARGS <<< "${EXTRA_PPO_ARGS:-}"

echo "[CLOUD] $(date -u +%FT%TZ) host=$(hostname) cpus=$NPROC envs=$NUM_ENVS minibatches=$NUM_MINIBATCHES"
env | grep -E '^POLYVISION_(POLYBOTS|ENGINE|COMBAT_LEAGUE|TRIBE_INPUTS)' | sort
# exec: signals (SIGTERM from spot_watch.sh, launch.sh stop-now or benchmark.sh's timeout) reach ppo.py directly.
exec python py_rl/cleanrl/cleanrl/ppo.py \
    --total-timesteps "$TOTAL_TIMESTEPS" \
    --num-envs "$NUM_ENVS" \
    --num-steps "$NUM_STEPS" \
    --num-minibatches "$NUM_MINIBATCHES" \
    --seed "$SEED" \
    --gamma 0.99 \
    --gamma-per-turn \
    --no-clip-vloss \
    --update-epochs 8 \
    --save-model \
    --save-frequency "$SAVE_EVERY" \
    --exp-name "$EXP_NAME" \
    --network-arch "${NETWORK_ARCH:-spatial_resnet_composed}" \
    --actor-mode legal_features \
    --max-legal-actions 512 \
    --privileged-critic \
    --old-logprob-recompute-tol "${RECOMPUTE_TOL:-1e-3}" \
    "${DEVICE_ARGS[@]}" "${SPEED_ARGS[@]}" "${TUNE_ARGS[@]}" \
    ${START_ARGS[@]+"${START_ARGS[@]}"} ${TRACK_ARGS[@]+"${TRACK_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
