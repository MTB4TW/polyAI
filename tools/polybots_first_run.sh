#!/usr/bin/env bash
# First run on polybots-engine (docs/polybots-engine.md, "First run"). engine_fast 0.2.0+ carries the rules:
#
#   bash tools/polybots_first_run.sh path/to/combat_pcritic_t1_league_swap_4m.cleanrl_model
#
# Optional: POLYVISION_POLYBOTS_RULES_JSON=~/repos/polybots-engine-src/rules/rules-124.json (a rule file for step 2's
# id check), ENGINE_FAST_RULES (another rule file for the engine itself).
# 1. checks the engine and its rules load; 2. compares the arena adapter's ids with the rule file;
# 3. runs the rule-data tests (real engine games, then a short real rollout of the training env);
# 4. a 4,096-step fine-tuning smoke run of the checkpoint (2 envs) on the real rules;
# 5. a 10-game diagnostic of the checkpoint against the rush bot (seeds 1-5, both seats).
# Everything is written under runs/polybots_first_run/ (git-ignored); nothing here is a result.
# Takes a few minutes on a Mac. Stops at the first failing step. (The Mac fails PPO's 1e-5 log-prob recompute
# check by float noise, CHANGELOG 080/094, hence --old-logprob-recompute-tol 1e-3 in step 4.)

set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?usage: bash tools/polybots_first_run.sh MODEL.cleanrl_model}"
OUT="runs/polybots_first_run"
mkdir -p "$OUT"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="$(git rev-parse --git-common-dir)/../.venv/bin/python"
JDK="$(find -L .runtime "$(git rev-parse --git-common-dir)/../.runtime" -maxdepth 6 -name javac 2>/dev/null | head -n 1 || true)"
[ -n "$JDK" ] && export PATH="$(dirname "$JDK"):$PATH"

if [ -n "${ENGINE_FAST_RULES:-}" ] && [ ! -f "$ENGINE_FAST_RULES" ]; then
    echo "ENGINE_FAST_RULES=$ENGINE_FAST_RULES is not a file (unset it to use the rules engine_fast carries)." >&2
    exit 1
fi
[ -f "$MODEL.action_interface.json" ] || { echo "missing $MODEL.action_interface.json" >&2; exit 1; }

echo "== 1. engine and rules"
"$PY" -c "import os, engine_fast as e; b = e.Batch(games=1, size=11, rules=os.environ.get('ENGINE_FAST_RULES') or None); print('engine_fast ok, rules version', e.RULES, 'sha256', b.rules_sha256)"

echo "== 2. ids: adapter vs rule file"
if [ -n "${ENGINE_FAST_RULES:-}${POLYVISION_POLYBOTS_RULES_JSON:-}" ]; then
    "$PY" tools/check_polybots_ids.py | tee "$OUT/ids.txt"
else
    echo "skipped: set POLYVISION_POLYBOTS_RULES_JSON to the engine clone's rules/rules-124.json to check"
fi

echo "== 3. rule-data tests"
POLYVISION_RUN_JAVA_TESTS=1 "$PY" -m unittest -v tools.tests.test_polybots_env.RealEngineTest 2>&1 | tee "$OUT/tests.txt"
grep -q "^OK" "$OUT/tests.txt"

echo "== 4. fine-tuning smoke run (4,096 steps)"
POLYVISION_ENGINE=polybots POLYVISION_PHASE=2 POLYVISION_COMBAT_MODE=1 POLYVISION_RULES=polytopia_2_15 \
POLYVISION_MAX_TURNS=20 POLYVISION_INFO_MODE=fast POLYVISION_POLYBOTS_SWAP_PROB=0.5 OMP_NUM_THREADS=1 \
    "$PY" py_rl/cleanrl/cleanrl/ppo.py --total-timesteps 4096 --num-envs 2 --num-steps 128 --num-minibatches 4 \
    --update-epochs 2 --gamma-per-turn --no-clip-vloss --network-arch spatial_resnet_composed \
    --actor-mode legal_features --max-legal-actions 512 --privileged-critic --critic-warmup-steps 0 \
    --learning-rate 2.5e-4 --init-from "$MODEL" --exp-name polybots_first_run --save-model --seed 1 \
    --old-logprob-recompute-tol 1e-3 \
    2>&1 | tee "$OUT/train.txt"

echo "== 5. diagnostic: the checkpoint vs the rush bot, seeds 1-5, both seats"
"$PY" tools/evaluate_polybots.py --model-path "$MODEL" --opponents rush --seeds 5 \
    --output-root "$OUT" --eval-id "eval_$(date +%Y%m%dT%H%M%S)" 2>&1 | tail -30 | tee "$OUT/eval.txt"

echo "Done. Logs in $OUT/. Next: the Farmshare commands in docs/polybots-engine.md."
