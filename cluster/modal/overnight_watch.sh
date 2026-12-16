#!/usr/bin/env bash
# Overnight driver for the three Modal coaching runs (Dec 4 2026): every 10 minutes
#  - stop every app if the workspace's metered cost reaches CAP_USD (default 29; Devin's cap is $30);
#  - pull new saves of each run from the Volume into runs/modal/<EXP_NAME>/ (the evaluator's watcher grades them);
#  - relaunch a run whose 5.75 h call has ended, for the hours left until STOP_UTC (default 19:45), if >= 0.5 h;
#  - at STOP_UTC, stop every app (ppo.py saves on SIGTERM) and exit.
# Run from the repo root: nohup bash cluster/modal/overnight_watch.sh > logs/modal_watch.log 2>&1 &
set -u
MODAL=${MODAL:-../polyAI/.venv/bin/modal}
CAP_USD=${CAP_USD:-29}
STOP_UTC=${STOP_UTC:-"2026-12-04 19:45"}
RUNS=(${RUNS_LIST:-1 8})
stop_epoch=$(date -u -j -f "%Y-%m-%d %H:%M" "$STOP_UTC" +%s)

cost() { "$MODAL" billing summary 2>/dev/null | awk '/Metered Cost/ {gsub(/[$,]/, "", $3); print $3}'; }
running_apps() { "$MODAL" app list --json 2>/dev/null | python3 -c "import json,sys; [print(a.get('App ID') or a.get('app_id')) for a in json.load(sys.stdin) if 'detached' in str(a.get('State') or a.get('state'))]"; }
stop_all() { for a in $(running_apps); do "$MODAL" app stop --yes "$a" >/dev/null 2>&1 && echo "$(date -u +%H:%M) stopped $a"; done; }
run_dir() { "$MODAL" volume ls polyai-coach-runs / 2>/dev/null | grep -oE "PolybotsCombat-v0__devin_coach_v1_modal_s$1__[0-9]+__[0-9]+" | sort | tail -1; }
ne_of() { case "$1" in 9|10|11|12|13|14|15) echo 32;; *) echo 16;; esac; }
init_of() { case "$1" in 14|15) echo "runs/PolybotsCombat-v0__devin_coach_v1_modal_s11__11__1796389101/model_checkpoint_1500000.cleanrl_model";; *) echo "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model";; esac; }  # start checkpoint per run
sets_of() { case "$1" in 10) echo "RECOMPUTE_TOL=0.02,COACH_ANCHOR_COEF=0.2";; 11) echo "RECOMPUTE_TOL=0.02,COACH_ANCHOR=0";; 12) echo "RECOMPUTE_TOL=0.02,COACH_ANCHOR=0,POLYVISION_COMBAT_REWARD_UNIT_EXPOSED=1.5,POLYVISION_COMBAT_REWARD_EXPOSED_LOSS=0.75";; 13|14) echo "RECOMPUTE_TOL=0.02,COACH_ANCHOR=0,POLYVISION_COMBAT_REWARD_LEVEL_UP=1.0";; 15) echo "RECOMPUTE_TOL=0.05,COACH_ANCHOR=0,POLYVISION_COMBAT_REWARD_LEVEL_UP=1.0";; *) echo "RECOMPUTE_TOL=0.02";; esac; }  # parallel games per run (fixed for a run: resume refuses a change)
LAUNCH_LOGS=${LAUNCH_LOGS:-/private/tmp/claude-501/-Users-devin-repos-polyAI/6d63d41b-cb1f-42e3-b802-08315d1e116a/scratchpad/modalruns}
app_of() {  # the newest Modal app id printed by run s$1's launches
    cat "$LAUNCH_LOGS/s$1.call1.log" "$LAUNCH_LOGS/s$1.gpu1.log" "logs/modal_s$1.relaunch.log" 2>/dev/null | grep -oE 'ap-[A-Za-z0-9]{20,}' | tail -1; }
live_runs() {  # runs whose newest app is still running on Modal (not just a live local client)
    local apps; apps=$(running_apps)
    for s in "${RUNS[@]}"; do a=$(app_of "$s"); [ -n "$a" ] && echo "$apps" | grep -qx "$a" && echo "$s"; done; }

while :; do
    now=$(date -u +%s)
    c=$(cost); c=${c:-0}
    echo "$(date -u +%H:%M) metered \$$c, live clients: $(live_runs | tr '\n' ' ')"
    if python3 -c "import sys; sys.exit(0 if float('$c') >= float('$CAP_USD') else 1)"; then
        echo "cap reached: stopping all apps"; stop_all; exit 0
    fi
    if [ "$now" -ge "$stop_epoch" ]; then echo "STOP_UTC reached"; stop_all; sleep 300; fi
    for s in "${RUNS[@]}"; do
        d=$(run_dir "$s"); [ -n "$d" ] || continue
        mkdir -p "runs/modal/devin_coach_v1_modal_s$s"
        "$MODAL" volume get --force polyai-coach-runs "/$d" "runs/modal/devin_coach_v1_modal_s$s/" >/dev/null 2>&1
    done
    [ "$now" -ge "$stop_epoch" ] && { echo "done"; exit 0; }
    left_h=$(python3 -c "print(round(min(5.75, ($stop_epoch - $now) / 3600 - 0.1), 2))")
    for s in "${RUNS[@]}"; do
        if ! live_runs | grep -qx "$s" && python3 -c "import sys; sys.exit(0 if $left_h >= 0.5 else 1)"; then
            echo "$(date -u +%H:%M) relaunching s$s for $left_h h (resume)"
            POLYAI_MODAL_CPU=16 POLYAI_MODAL_MEM_GIB=32 POLYAI_MODAL_GPU=${GPU:-L4} nohup bash cluster/modal/run.sh --detach launch \
                --exp-name "devin_coach_v1_modal_s$s" --seed "$s" --total-timesteps 6000000 \
                --recipe cluster/combat_coach_v1.env --num-envs "$(ne_of "$s")" --torch-threads 4 --sets "$(sets_of "$s")" --init-from "$(init_of "$s")" --hours "$left_h" \
                >> "logs/modal_s$s.relaunch.log" 2>&1 &
            sleep 60
        fi
    done
    sleep 600
done
