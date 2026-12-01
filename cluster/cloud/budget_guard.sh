#!/usr/bin/env bash
# Hard spending stop beside the trainer (run_once.sh starts it when STOP_AT_USD and PRICE_PER_HOUR are set).
# Every minute the trainer runs it adds that minute to ~/polyai-spend-seconds (kept across Spot restarts and
# reboots). Once seconds x price reaches STOP_AT_USD it asks the trainer to stop with a checkpoint (STOP file)
# and writes ~/polyai-budget-reached; run_once.sh then runs finish.sh on the newest checkpoint (evaluation,
# W&B upload, deallocation). Time outside training (bootstrap, benchmark, evaluation) is not counted: give it
# to budget_plan.py as --spent-usd and keep the reserve for the evaluation.
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${STOP_AT_USD:?}" "${PRICE_PER_HOUR:?}" "${EXP_NAME:?}"
F="$HOME/polyai-spend-seconds"
[ -f "$F" ] || echo 0 > "$F"
while sleep 60; do
    s=$(( $(cat "$F") + 60 )); echo "$s" > "$F"
    over=$(python3 -c "print(1 if $s / 3600 * $PRICE_PER_HOUR >= $STOP_AT_USD else 0)")
    if [ "$over" = "1" ] && [ ! -f "$HOME/polyai-budget-reached" ]; then
        echo "$(date -u +%FT%TZ) budget reached: $s s x \$$PRICE_PER_HOUR/h >= \$$STOP_AT_USD" | tee "$HOME/polyai-budget-reached"
        for d in runs/PolybotsCombat-v0__"${EXP_NAME}"__*; do [ -d "$d" ] && touch "$d/STOP"; done
    fi
done
