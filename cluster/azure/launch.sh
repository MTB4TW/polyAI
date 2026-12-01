#!/usr/bin/env bash
# ==============================================================================
# Run cluster/azure/train.sh in tmux, resume it automatically after a Spot eviction or reboot, then evaluate,
# upload and (optionally) deallocate the VM (docs/azure.md).
#
#   EXP_NAME=polybots_az_1b TOTAL_TIMESTEPS=1000000000 bash cluster/azure/launch.sh start
#   bash cluster/azure/launch.sh status | attach | stop | resume
#
# `start` saves the settings to ~/polyai-run.env (no secrets: W&B and Azure keep their logins in their own
# config) and enables the polyai-train systemd unit, which runs `resume` at every boot until the run is done.
# Settings beyond train.sh's: WANDB_UPLOAD=1 (upload the final checkpoint), AUTO_DEALLOCATE=1 (deallocate the VM
# when done; needs the VM's managed identity, which create_vm.sh sets up).
# ==============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_ENV="$HOME/polyai-run.env"
SESSION=polyai
cmd="${1:-status}"

save_settings() {
    : "${EXP_NAME:?set EXP_NAME}" "${TOTAL_TIMESTEPS:?set TOTAL_TIMESTEPS}"
    umask 077
    {
        echo "# written by cluster/azure/launch.sh start on $(date -u +%FT%TZ)"
        for v in EXP_NAME TOTAL_TIMESTEPS INIT_FROM CRITIC_WARMUP LEAGUE LEAGUE_GLOB LEAGUE_SIMPLE_PROB LEAGUE_MAX_SELF \
                 SAVE_EVERY POLYBOTS_OPPONENT POLYBOTS_SWAP_PROB POLYBOTS_MAP NUM_ENVS NUM_STEPS MINIBATCH_SIZE PRECISION \
                 ASYNC TRIM SHM TRACK SEED LR EXTRA_PPO_ARGS WANDB_PROJECT WANDB_ENTITY WANDB_UPLOAD AUTO_DEALLOCATE \
                 EVAL_OPPONENTS EVAL_BASELINE; do
            if [ -n "${!v+x}" ]; then printf 'export %s=%q\n' "$v" "${!v}"; fi
        done
    } > "$RUN_ENV"
    echo "settings saved to $RUN_ENV"
}

install_unit() {
    # Runs `launch.sh resume` at boot (a deallocated Spot VM that is started again picks up where it stopped).
    local unit=/etc/systemd/system/polyai-train.service
    sudo tee "$unit" >/dev/null <<EOF
[Unit]
Description=PolyAI training (cluster/azure/launch.sh resume)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
User=$USER
WorkingDirectory=$REPO
ExecStart=/bin/bash $REPO/cluster/azure/launch.sh resume
# Give ppo.py time to finish its in-flight update and save a checkpoint (SIGTERM handler) at shutdown.
ExecStop=/bin/bash $REPO/cluster/azure/launch.sh stop-now
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable polyai-train.service >/dev/null
}

run_in_tmux() {
    # shellcheck disable=SC1090
    source "$RUN_ENV"
    if [ -f "$HOME/polyai-run.done" ]; then echo "run $EXP_NAME is done ($HOME/polyai-run.done)"; return 0; fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then echo "already running: tmux attach -t $SESSION"; return 0; fi
    mkdir -p "$REPO/logs"
    local log="$REPO/logs/${EXP_NAME}.log"
    # One attempt (train, spot watcher, pruning, finish); run_once.sh ends the session when it is over.
    tmux new-session -d -s "$SESSION" -n train -c "$REPO" "bash $REPO/cluster/azure/run_once.sh"
    echo "started: tmux attach -t $SESSION   (log: $log)"
}

case "$cmd" in
    start)
        rm -f "$HOME/polyai-run.done"
        save_settings
        install_unit
        run_in_tmux
        ;;
    resume)
        [ -f "$RUN_ENV" ] || { echo "no $RUN_ENV: nothing to resume"; exit 0; }
        run_in_tmux
        ;;
    status)
        [ -f "$RUN_ENV" ] && grep -E '^export (EXP_NAME|TOTAL_TIMESTEPS)=' "$RUN_ENV" || echo "no run configured"
        [ -f "$HOME/polyai-run.done" ] && echo "done: $(cat "$HOME/polyai-run.done")"
        tmux has-session -t "$SESSION" 2>/dev/null && echo "tmux session '$SESSION' running" || echo "not running"
        if [ -f "$RUN_ENV" ]; then
            # shellcheck disable=SC1090
            source "$RUN_ENV"; grep "^SPS:" "$REPO/logs/${EXP_NAME}.log" 2>/dev/null | tail -n 1 || true
        fi
        command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader || true
        ;;
    attach)
        exec tmux attach -t "$SESSION"
        ;;
    stop)
        # Graceful: ppo.py saves a checkpoint at the end of the iteration and exits (resumable with `resume`).
        source "$RUN_ENV"
        for d in "$REPO"/runs/PolybotsCombat-v0__"${EXP_NAME}"__*; do [ -d "$d" ] && touch "$d/STOP"; done
        echo "asked the trainer to stop after this iteration (runs/*/STOP)"
        ;;
    stop-now)
        # At shutdown: SIGTERM makes ppo.py save immediately (after the in-flight update), then exit.
        pkill -TERM -f "py_rl/cleanrl/cleanrl/ppo.py" || true
        for _ in $(seq 1 100); do pgrep -f "py_rl/cleanrl/cleanrl/ppo.py" >/dev/null || break; sleep 1; done
        ;;
    *)
        echo "usage: $0 start|resume|status|attach|stop" >&2; exit 2;;
esac
