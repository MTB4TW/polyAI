#!/usr/bin/env bash
# ==============================================================================
# The Modal Volume that is runs/ inside the Modal container (cluster/modal/train_app.py). From the repo root:
#
#   bash cluster/modal/runs_volume.sh put-init [runs/init/allfeat_1m]   # the start checkpoint -> /init/allfeat_1m
#   bash cluster/modal/runs_volume.sh ls [/]                            # what is on it
#   bash cluster/modal/runs_volume.sh get PolybotsCombat-v0__NAME__2__...   # a run's saves -> runs/ on this Mac
#   bash cluster/modal/runs_volume.sh log NAME                          # newest train log of a run -> logs/
#   bash cluster/modal/runs_volume.sh rm PATH                           # delete a path on it (asks Modal, no undo)
#
# put-init refuses a directory with a rules / GameLogicData file in it (never upload one). MODAL=... picks the CLI
# (default: modal on PATH, else ../polyAI/.venv/bin/modal).
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
VOLUME="${VOLUME:-polyai-coach-runs}"
MODAL="${MODAL:-$(command -v modal || echo "$PWD/../polyAI/.venv/bin/modal")}"
cmd="${1:-}"; shift || true
case "$cmd" in
    put-init)
        SRC="${1:-runs/init/allfeat_1m}"
        [ -d "$SRC" ] || { echo "no directory $SRC" >&2; exit 1; }
        if find "$SRC" \( -iname 'rules*.json' -o -iname 'GameLogicData*' \) | grep -q .; then
            echo "$SRC holds a rules / GameLogicData file: refusing to upload" >&2; exit 1
        fi
        "$MODAL" volume create "$VOLUME" 2>/dev/null || true
        "$MODAL" volume put --force "$VOLUME" "$SRC" "/init/$(basename "$SRC")"
        "$MODAL" volume ls "$VOLUME" "/init/$(basename "$SRC")";;
    ls) "$MODAL" volume ls "$VOLUME" "${1:-/}";;
    get)
        RUN="${1:?give a run directory name (runs_volume.sh ls)}"
        mkdir -p runs
        "$MODAL" volume get --force "$VOLUME" "/$RUN" runs/
        ls -la "runs/$(basename "$RUN")";;
    log)
        NAME="${1:?give an EXP_NAME}"
        LAST=$("$MODAL" volume ls "$VOLUME" /modal_logs | grep -o "${NAME}_[0-9TZ]*\.log" | sort | tail -n 1)
        [ -n "$LAST" ] || { echo "no log of $NAME on $VOLUME" >&2; exit 1; }
        mkdir -p logs
        "$MODAL" volume get --force "$VOLUME" "/modal_logs/$LAST" logs/
        echo "logs/$LAST";;
    rm) "$MODAL" volume rm -r "$VOLUME" "${1:?give a path}";;
    *) sed -n 3,13p "$0"; exit 2;;
esac
