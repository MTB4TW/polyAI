#!/usr/bin/env bash
# Generate one round of policy-distillation data with N workers in parallel (one background job; waits for all).
#
#   tools/policy_distill/run_generate.sh ROUND GAMES_PER_WORKER SEED_BASE [generate.py args...]
#
#   ROUND             data goes to runs/policy_distill/data/ROUND, logs to runs/policy_distill/logs/gen_ROUND_wW.log
#   SEED_BASE         >= 1,000,000 (training seeds); worker W plays SEED_BASE + W * 100,000 + g
#
# Environment: TEACHER (default: the coach-v1 s11 1.5M checkpoint, tools/batched/record_traces.S11_DEFAULT),
# OVERWRITE=1 (delete every earlier shard and stats file of the round first; default: refuse a folder that holds shards),
# WORKERS (default 4), PYTHON (default <repo>/.venv, then ~/repos/polyAI/.venv), JDK11_HOME (default: the first
# .runtime/jdk-11* found), KEVINZ_CHAMPION_WEIGHTS (default ~/repos/kevinz-bot/.../final.npz; never copy them).
# Example, DAgger round 1 (the student plays sampled, the teacher labels):
#   tools/policy_distill/run_generate.sh r1 150 4000000 --mode student --student runs/policy_distill/models/r0.cleanrl_model --student-sampled
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 2
if [ $# -lt 3 ]; then
  echo "usage: $0 ROUND GAMES_PER_WORKER SEED_BASE [generate.py args...]" >&2
  exit 2
fi
ROUND="$1"; GAMES="$2"; SEED_BASE="$3"; shift 3
WORKERS="${WORKERS:-4}"
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  for cand in "$REPO/.venv/bin/python" "$HOME/repos/polyAI/.venv/bin/python"; do
    if [ -x "$cand" ]; then PYTHON="$cand"; break; fi
  done
fi
if [ -z "${JDK11_HOME:-}" ]; then
  for cand in "$REPO"/.runtime/jdk-11*/Contents/Home "$HOME"/repos/polyAI/.runtime/jdk-11*/Contents/Home; do
    if [ -x "$cand/bin/java" ]; then JDK11_HOME="$cand"; break; fi
  done
fi
[ -n "${JDK11_HOME:-}" ] && export JAVA_HOME="$JDK11_HOME" PATH="$JDK11_HOME/bin:$PATH"
if [ -z "${KEVINZ_CHAMPION_WEIGHTS:-}" ] && [ -f "$HOME/repos/kevinz-bot/src/weights/champion/final.npz" ]; then
  export KEVINZ_CHAMPION_WEIGHTS="$HOME/repos/kevinz-bot/src/weights/champion/final.npz"
fi
TEACHER="${TEACHER:-$("$PYTHON" -c 'import sys; sys.path.insert(0, "."); from tools.batched.record_traces import S11_DEFAULT; print(S11_DEFAULT)')}"
OUT="runs/policy_distill/data/$ROUND"
LOGS="runs/policy_distill/logs"
if ls "$OUT"/*.npz >/dev/null 2>&1 && [ "${OVERWRITE:-0}" != "1" ]; then
  echo "[run_generate] $OUT already holds shards: pick a new ROUND, or OVERWRITE=1 to delete the old shards first" >&2
  exit 2
fi
if [ "${OVERWRITE:-0}" = "1" ]; then  # every worker's old output, also of workers beyond this WORKERS
  rm -f "$OUT"/w*_s*.npz "$OUT"/w*_stats.json
fi
mkdir -p "$OUT" "$LOGS"
echo "[run_generate] round=$ROUND workers=$WORKERS games/worker=$GAMES seed_base=$SEED_BASE teacher=$TEACHER"
pids=()
for ((w = 0; w < WORKERS; w++)); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" -W ignore::RuntimeWarning tools/policy_distill/generate.py \
    --teacher "$TEACHER" --out "$OUT" --games "$GAMES" --worker "$w" --seed-base "$SEED_BASE" "$@" \
    > "$LOGS/gen_${ROUND}_w${w}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "[run_generate] done (status $status): $(ls "$OUT"/*.npz 2>/dev/null | wc -l | tr -d ' ') shards in $OUT"
exit $status
