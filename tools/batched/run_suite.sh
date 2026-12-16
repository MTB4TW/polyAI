#!/usr/bin/env bash
# Run the batched-pipeline test suite with the right environment (docs/batched-pipeline/README.md, "Running the gates").
#
#   tools/batched/run_suite.sh [all|combat|phase1] [extra pytest args...]
#
# Two groups, each in its own pytest process, because they need different environments:
#
#   combat  The batched / combat suite: POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots, JVM tests and the
#           trainer equivalence gates (T0/T1, M5h T1, ragged trainer, ragged --async-update and decoupled) on. Champion tests run when the champion
#           weights are found (KEVINZ_CHAMPION_WEIGHTS, default ~/repos/kevinz-bot/src/weights/champion/final.npz).
#   phase1  Phase 1 tests that the selection above also matches, run WITHOUT the combat variables. They build a
#           Phase 1 TribesGymWrapper, which refuses a Phase 1 map pool when POLYVISION_COMBAT_MODE=1 is set in the
#           process ("Combat training requires a two-player map pool"). Exporting the combat variables for the
#           whole run is the mistake this script avoids.
#
# Known pre-existing failures (also on the base branch claude/coach-v1) are deselected:
#   tools/tests/test_polybots_env.py::EnvTest::test_league_snapshot_plays_the_opponent_seat
#   tools/tests/test_polybots_env.py::CheckpointInterfaceTest::test_default_interface
#
# Environment knobs:
#   PYTHON           interpreter (default: <repo>/.venv/bin/python)
#   JDK11_HOME       a JDK 11 home (default: the first <repo>/.runtime/jdk-11*/Contents/Home, then ~/repos/polyAI's)
#   RUN_EQUIV=0      skip the trainer equivalence gates (POLYVISION_RUN_BATCHED_EQUIV; they take most of the time)
#   RUN_JAVA=0       skip the JVM tests (POLYVISION_RUN_JAVA_TESTS)
#
# Never recompiles pol_env/Tribes/out (unlike tools/run_core_ci_checks.py). The full run takes about 10 minutes on
# an M-series Mac with nothing else running.

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 2

GROUP="${1:-all}"
case "$GROUP" in
  all|combat|phase1) shift || true ;;
  -*) GROUP=all ;;
  *) echo "usage: $0 [all|combat|phase1] [pytest args...]" >&2; exit 2 ;;
esac

PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

if [ -z "${JDK11_HOME:-}" ]; then
  for cand in "$REPO"/.runtime/jdk-11*/Contents/Home "$HOME"/repos/polyAI/.runtime/jdk-11*/Contents/Home; do
    if [ -x "$cand/bin/java" ]; then JDK11_HOME="$cand"; break; fi
  done
fi
if [ -n "${JDK11_HOME:-}" ]; then
  export JAVA_HOME="$JDK11_HOME" PATH="$JDK11_HOME/bin:$PATH"
else
  echo "[run_suite] warning: no JDK 11 found (set JDK11_HOME); JVM tests may fail or skip" >&2
fi

if [ -z "${KEVINZ_CHAMPION_WEIGHTS:-}" ] && [ -f "$HOME/repos/kevinz-bot/src/weights/champion/final.npz" ]; then
  export KEVINZ_CHAMPION_WEIGHTS="$HOME/repos/kevinz-bot/src/weights/champion/final.npz"
fi

JAVA_FLAG=1; [ "${RUN_JAVA:-1}" = "0" ] && JAVA_FLAG=0
EQUIV_FLAG=1; [ "${RUN_EQUIV:-1}" = "0" ] && EQUIV_FLAG=0

SELECT="batched or multigame or equivalence or ppo_update or fast_encoder or resume or combat_shaping or polybots_env or gae or rollout_store or ragged or vtrace or learner_speed or m5h or champion"
KNOWN_FAILURES=(
  --deselect tools/tests/test_polybots_env.py::EnvTest::test_league_snapshot_plays_the_opponent_seat
  --deselect tools/tests/test_polybots_env.py::CheckpointInterfaceTest::test_default_interface
)
# Phase 1 test files the selection matches: run in the phase1 group, ignored in the combat group.
PHASE1_FILES=(
  tools/tests/test_vectorized_legal_features.py
  tools/tests/test_py4j_metadata_equivalence.py
)
PHASE1_IGNORES=()
for f in "${PHASE1_FILES[@]}"; do PHASE1_IGNORES+=(--ignore "$f"); done

# Variables that put a process in combat mode or change the combat interface: cleared for the phase1 group.
COMBAT_VARS=(POLYVISION_COMBAT_MODE POLYVISION_PHASE POLYVISION_ENGINE POLYVISION_POLYBOTS_EXTRA
             POLYVISION_COMBAT_EXTRA_ACTIONS POLYVISION_PRIVILEGED_OBS POLYVISION_BATCHED_KERNELS
             POLYVISION_FAST_ENCODER_EXTRA)

status=0

run_combat() {
  echo "[run_suite] combat group (POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots," \
       "RUN_JAVA_TESTS=$JAVA_FLAG RUN_BATCHED_EQUIV=$EQUIV_FLAG, champion weights: ${KEVINZ_CHAMPION_WEIGHTS:-unset})"
  POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \
  POLYVISION_RUN_JAVA_TESTS=$JAVA_FLAG POLYVISION_RUN_BATCHED_EQUIV=$EQUIV_FLAG \
    "$PYTHON" -m pytest -q -rs pol_env/Tribes/py/tests tools/tests -k "$SELECT" \
      "${KNOWN_FAILURES[@]}" "${PHASE1_IGNORES[@]}" "$@" || status=1
}

run_phase1() {
  echo "[run_suite] phase1 group (combat variables cleared, RUN_JAVA_TESTS=$JAVA_FLAG)"
  local unset_args=()
  for v in "${COMBAT_VARS[@]}"; do unset_args+=(-u "$v"); done
  env "${unset_args[@]}" POLYVISION_RUN_JAVA_TESTS=$JAVA_FLAG \
    "$PYTHON" -m pytest -q -rs "${PHASE1_FILES[@]}" "$@" || status=1
}

case "$GROUP" in
  combat) run_combat "$@" ;;
  phase1) run_phase1 "$@" ;;
  all) run_combat "$@"; run_phase1 "$@" ;;
esac

if [ $status -eq 0 ]; then echo "[run_suite] OK"; else echo "[run_suite] FAILED" >&2; fi
exit $status
