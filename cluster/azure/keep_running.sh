#!/usr/bin/env bash
# Restart a deallocated Spot VM until its run is done (docs/azure.md, "Spot"). Run on your Mac (or in Azure Cloud
# Shell) and leave it running; stop it with Ctrl-C. finish.sh tags the VM polyai=done when the run has finished.
#
#   bash cluster/azure/keep_running.sh [--subscription <id>] [--resource-group polyai-rg] [--name polyai-train] [--every 600]
set -uo pipefail
RG=polyai-rg NAME=polyai-train EVERY=600 SUB=""
while [ $# -gt 0 ]; do
    case "$1" in --subscription) SUB="$2"; shift 2;; --resource-group) RG="$2"; shift 2;; --name) NAME="$2"; shift 2;; --every) EVERY="$2"; shift 2;;
        *) echo "unknown option $1" >&2; exit 2;; esac
done
while true; do
    S=(); [ -n "$SUB" ] && S=(--subscription "$SUB")
    tag=$(az vm show ${S[@]+"${S[@]}"} -g "$RG" -n "$NAME" --query "tags.polyai" -o tsv 2>/dev/null)
    if [ "$tag" = "done" ]; then echo "$(date) run done; stopping"; exit 0; fi
    state=$(az vm get-instance-view ${S[@]+"${S[@]}"} -g "$RG" -n "$NAME" --query "instanceView.statuses[?starts_with(code,'PowerState/')].code" -o tsv 2>/dev/null)
    echo "$(date) $NAME: $state"
    if [ "$state" = "PowerState/deallocated" ] || [ "$state" = "PowerState/stopped" ]; then
        az vm start ${S[@]+"${S[@]}"} -g "$RG" -n "$NAME" --no-wait && echo "  start requested (training resumes at boot)"
    fi
    sleep "$EVERY"
done
