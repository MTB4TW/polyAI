#!/usr/bin/env bash
# One training attempt, as launch.sh runs it in tmux: train.sh (which resumes the run's newest checkpoint), the
# Spot-eviction watcher and checkpoint pruning beside it, then finish.sh if training completed. The tmux session
# ends with it, so `launch.sh resume` (at the next boot, or by hand) starts a fresh attempt.
set -o pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1090
source "$HOME/polyai-run.env"
mkdir -p logs
LOG="logs/${EXP_NAME}.log"
bash cluster/cloud/spot_watch.sh >> "logs/${EXP_NAME}_spot_watch.log" 2>&1 &
WATCH=$!
( while sleep 900; do .venv/bin/python tools/prune_checkpoints.py --exp-name "$EXP_NAME"; done ) >> "$LOG" 2>&1 &
PRUNE=$!
GUARD=""
if [ -n "${STOP_AT_USD:-}" ] && [ -n "${PRICE_PER_HOUR:-}" ]; then
    bash cluster/cloud/budget_guard.sh >> "$LOG" 2>&1 &
    GUARD=$!
fi
echo "[CLOUD] attempt started $(date -u +%FT%TZ)" | tee -a "$LOG"
bash cluster/cloud/train.sh 2>&1 | tee -a "$LOG"
rc=$?
kill "$WATCH" "$PRUNE" $GUARD 2>/dev/null
if [ "$rc" -eq 0 ] || [ -f "$HOME/polyai-budget-reached" ]; then
    # Finished, or stopped by the budget guard: evaluate and upload the newest checkpoint.
    bash cluster/cloud/finish.sh 2>&1 | tee -a "$LOG"
else
    echo "[CLOUD] train.sh exited with $rc (3 = stopped early, 143 = SIGTERM; both resumable: launch.sh resume)" | tee -a "$LOG"
fi
sleep 5
tmux kill-session -t polyai 2>/dev/null || true
