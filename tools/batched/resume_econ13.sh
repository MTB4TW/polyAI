#!/usr/bin/env bash
# Resume econ13 (devin_lev_econ13_3, W&B run p2v3npu3) on any computer, from the bundle that
# tools/wandb_run_bundle.py restores (see docs/experiments.md, econ13). Same settings as the Mac run at its last save
# (step 8,561,975): econ preset 5 + focus 1, every econ_rules mask, reward preset --devin 2 (safe_heal 1.0 per HP,
# CHANGELOG 184), training truncation of positions over 512 legal actions (183), and the learning rate set back to
# about 2.5e-4 at 8.56M (base 1.75e-3 on the linear anneal to 0 at 10M). The trainer is restarted from its newest
# checkpoint whenever it stops before "[RAGGED] done"; when it finishes, the final checkpoint gets the S0 diagnostic
# (dev seeds 5001-5200 x 2 seats) paired against econ12 5M.
#
# Needs: this branch, the Python env (PY, default .venv/bin/python) with the polybots engine_fast build, Java 11 on
# PATH, and Kevin's champion bot for the champion league opponent and the evaluation:
#   KEVINZ_BOT_SRC=/path/to/kevinz-bot/src KEVINZ_CHAMPION_WEIGHTS=/path/to/kevinz-bot/src/weights/champion/final.npz
# Run it in the background (nohup / tmux / sbatch); it trains about 1.4M steps.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
: "${KEVINZ_BOT_SRC:?set KEVINZ_BOT_SRC to the kevinz-bot src folder}" "${KEVINZ_CHAMPION_WEIGHTS:?set KEVINZ_CHAMPION_WEIGHTS}"
export KEVINZ_BOT_SRC KEVINZ_CHAMPION_WEIGHTS PYTHONPATH=.
PY=${PY:-$REPO/.venv/bin/python}
RUN=runs/PolybotsCombat-v0__devin_lev_econ13_3__1__1797496520
E12=runs/PolybotsCombat-v0__kevin_lev_econ12_3__1__1797437898/model_checkpoint_5001634.cleanrl_model
BASE=outputs/evaluations/stats182_kevin_lev_econ12_3_5001634_s0_5001x200
LOG=runs/econ13_launch.log
LR=${LR:-1.75e-3}
MAX_RESTARTS=${MAX_RESTARTS:-50}
for f in "$RUN" "$E12" runs/init/winter_B_250k/model_checkpoint_250000.cleanrl_model; do
  [ -e "$f" ] || { echo "missing $f: python tools/wandb_run_bundle.py download devin_lev_econ13_3-resume:latest"; exit 1; }
done
FLAGS=(--arm 3 --steps 10000000 --tag econ13 --prefix devin_lev --init "$E12" --econ 5 --focus 1 --devin 2 --rules all
       --legal-truncate --critic-actor-pbx --boost-techs ROADS --boost-eps 0.2 --boost-families BUILD_ROAD
       --boost-family-eps 0.2 --teacher-from-init --teacher-decay-frac 1.0 --save 25000
       --elo-anchors "champion_polybots=1000,kevin_lev_econ12_3/model_checkpoint_5001634=1068,winter_B_250k/model_checkpoint_250000=856")
[ "$(uname)" = Darwin ] && FLAGS+=(--mps-watermark 0.5,0.4)  # a 24 GB Mac shares GPU memory with its UI
done_training() { grep -q "\[RAGGED\] done" "$LOG" 2>/dev/null; }
n=0
until done_training; do
  echo "[econ13] $(date) trainer start (restart $n, run $RUN)" >> "$LOG"
  nice -n 10 "$PY" tools/batched/launch_lever_run.py "${FLAGS[@]}" --resume "$RUN" -- --learning-rate "$LR" >> "$LOG" 2>&1
  echo "[econ13] $(date) trainer exit $?" >> "$LOG"
  done_training && break
  n=$((n + 1)); [ $n -gt "$MAX_RESTARTS" ] && { echo "[econ13] too many restarts" >> "$LOG"; exit 1; }
  sleep 60
done
last=$(ls "$RUN" | grep -E "^model_checkpoint_[0-9]+\.cleanrl_model$" | sed -E 's/[^0-9]//g' | sort -n | tail -1)
"$PY" tools/eval_protocol.py "$RUN/model_checkpoint_$last.cleanrl_model" --baseline "$BASE" --workers "${WORKERS:-2}" \
  > runs/econ13_eval_e13_final.log 2>&1
echo "[econ13] $(date) ALL_DONE (final S0: runs/econ13_eval_e13_final.log)" >> "$LOG"
