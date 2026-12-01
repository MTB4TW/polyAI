#!/usr/bin/env bash
#SBATCH --job-name=polybots_combat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G

# ==============================================================================
# Stanford Farmshare SLURM job: combat (Phase 2) PPO on polybots-engine, the real Polytopia rules (version 124).
# docs/polybots-engine.md covers building engine_fast and getting the rule data.
#
# Usage (from the repo root; engine_fast 0.2.0+ in .venv, which carries the rules):
#   EXP_NAME=polybots_smoke TOTAL_TIMESTEPS=20000 NUM_ENVS=4 \
#       sbatch --time=01:00:00 --cpus-per-task=8 --mem=16G cluster/train_polybots_combat.sbatch
#   EXP_NAME=polybots_ft_riders8m_4m TOTAL_TIMESTEPS=4000000 \
#       INIT_FROM=runs/riders8m/riders_final_4m.cleanrl_model \
#       sbatch --time=36:00:00 cluster/train_polybots_combat.sbatch
#   EXP_NAME=polybots_scratch_2m TOTAL_TIMESTEPS=2000000 \
#       sbatch cluster/train_polybots_combat.sbatch
#
# Settings (environment variables):
#   INIT_FROM                 fine-tune this checkpoint (its .action_interface.json beside it; the env takes its
#                             interface); unset = from scratch
#   POLYBOTS_OPPONENT=rush    scripted opponent: rush | heuristic | random
#   POLYBOTS_SWAP_PROB=0.5    share of games where the learner moves second (the 4M model trained with 0.5)
#   POLYBOTS_MAP=1            map preset(s), e.g. "1" drylands or "1,6" drylands and pangea
#   LEAGUE=1                  self-play league (cluster/combat_selfplay_v2.env settings: LEAGUE_GLOB,
#                             LEAGUE_SIMPLE_PROB, LEAGUE_SWAP_PROB, ...); the scripted bot replaces SimpleAgent
#   NUM_ENVS=16 TORCH_THREADS=8 SEED=1 TRACK=1 EXTRA_PPO_ARGS="..." (appended last, so it overrides)
# The reward is the Tribes combat reward of cluster/combat_cap_all_v2.env (the one our combat checkpoints trained
# with); POLYVISION_COMBAT_REWARD_* overrides it as usual.
# ==============================================================================

set -euo pipefail
if [ ! -f py_rl/cleanrl/cleanrl/ppo.py ]; then
    echo "Submit this job from the repository root." >&2
    exit 1
fi
# engine_fast 0.2.0+ carries the rules (version 124). ENGINE_FAST_RULES is optional: another rule file, kept outside
# the repository (Midjiwan's rule values are never committed).
if [ -n "${ENGINE_FAST_RULES:-}" ]; then
    [ -f "${ENGINE_FAST_RULES}" ] || { echo "ENGINE_FAST_RULES=${ENGINE_FAST_RULES} is not a file" >&2; exit 1; }
    case "$(cd "$(dirname "$ENGINE_FAST_RULES")" && pwd)/" in
        "$PWD"/*) echo "ENGINE_FAST_RULES is inside the repository: move it out." >&2; exit 1;;
    esac
fi
mkdir -p logs runs
echo "Job ID: ${SLURM_JOB_ID:-local}  node: $(hostname)  started: $(date)"

LOCAL_JDK_BIN=$(find -L "$PWD/.runtime" -maxdepth 6 -name "javac" -exec dirname {} \; 2>/dev/null | head -n 1 || true)
if [ -n "$LOCAL_JDK_BIN" ]; then
    export PATH="$LOCAL_JDK_BIN:$PATH"
    export JAVA_HOME="$(dirname "$LOCAL_JDK_BIN")"
fi
source .venv/bin/activate
python -c "import os, engine_fast as e; e.Batch(games=1, size=11, rules=os.environ.get('ENGINE_FAST_RULES') or None); print('engine_fast', e.RULES, e.RULES_SHA256[:12])" \
    || { echo "engine_fast 0.2.0+ is not installed in .venv (docs/polybots-engine.md)" >&2; exit 1; }

# The reward, rules layout and network of our combat runs (and INIT_FROM -> --init-from).
if [ "${LEAGUE:-0}" = "1" ]; then
    source cluster/combat_selfplay_v2.env
else
    source cluster/combat_cap_all_v2.env
fi

export POLYVISION_ENGINE="polybots"
export POLYVISION_PHASE="2"
export POLYVISION_COMBAT_MODE="1"
export POLYVISION_SOLO_NO_OPPONENT_MODE="0"
export POLYVISION_INFO_MODE="fast"
export POLYVISION_MAX_TURNS="${POLYVISION_MAX_TURNS:-20}"
# The Tribes wrapper loads one training level once, for its catalog; it plays no game.
export POLYVISION_LEVEL_POOL_GLOB="levels/phase2_pool_1v1/train/*.csv"
export POLYVISION_POLYBOTS_OPPONENT="${POLYBOTS_OPPONENT:-rush}"
export POLYVISION_POLYBOTS_SWAP_PROB="${POLYBOTS_SWAP_PROB:-0.5}"
export POLYVISION_POLYBOTS_MAP="${POLYBOTS_MAP:-1}"
export OMP_NUM_THREADS="1" MKL_NUM_THREADS="1" PYTHONUNBUFFERED="1"
env | grep -E '^POLYVISION_(POLYBOTS|ENGINE|RULES|COMBAT_LEAGUE)' | sort
env | grep '^POLYVISION_COMBAT_REWARD_' || echo "Combat reward: defaults"

NUM_ENVS=${NUM_ENVS:-16}
TOTAL_TIMESTEPS=${TOTAL_TIMESTEPS:-2000000}
EXP_NAME=${EXP_NAME:-"polybots_combat"}
SEED=${SEED:-1}
TORCH_THREADS=${TORCH_THREADS:-8}
if [ -n "${INIT_FROM:-}" ]; then
    # Fine-tuning: the 4M league run's settings (docs/experiments.md, 2026-11-17). A checkpoint without a saved
    # privileged critic (e.g. Kevin's riders 8M) starts a fresh critic: give it 20k steps before the policy moves.
    # The env takes the checkpoint's interface (unit status, wrapper rules off, extra actions) from its sidecar.
    WARMUP=0
    [ -f "${INIT_FROM}.privileged_critic.pt" ] || WARMUP=20000
    TUNE_ARGS=(--learning-rate 2.5e-4 --target-kl 0.02 --ent-coef 0.01 --critic-warmup-steps "$WARMUP")
else
    TUNE_ARGS=(--learning-rate 5e-4 --target-kl 0.03 --ent-coef 0.02)
fi
TRACK_ARGS=()
if [ "${TRACK:-1}" = "1" ]; then
    TRACK_ARGS=(--track --wandb-project-name "${WANDB_PROJECT:-polyAI}")
fi
read -r -a EXTRA_ARGS <<< "${EXTRA_PPO_ARGS:-}"

python py_rl/cleanrl/cleanrl/ppo.py \
    --total-timesteps "$TOTAL_TIMESTEPS" \
    --num-envs "$NUM_ENVS" \
    --num-steps 128 \
    --seed "$SEED" \
    --gamma 0.99 \
    --gamma-per-turn \
    --no-clip-vloss \
    --update-epochs 8 \
    --torch-threads "$TORCH_THREADS" \
    --save-model \
    --save-frequency 250000 \
    --exp-name "$EXP_NAME" \
    --network-arch "${NETWORK_ARCH:-spatial_resnet_composed}" \
    --actor-mode legal_features \
    --max-legal-actions 512 \
    --privileged-critic \
    "${TUNE_ARGS[@]}" \
    ${TRACK_ARGS[@]+"${TRACK_ARGS[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "polybots combat training finished at: $(date)"
