#!/usr/bin/env bash
# Watch Azure Scheduled Events (instance metadata service) for a Spot eviction ("Preempt", at least 30 s notice) or
# a planned reboot/redeploy, and send the trainer SIGTERM so it saves a checkpoint now (ppo.py's SIGTERM handler
# waits for the in-flight update, then saves weights, optimizer and resume bundle). launch.sh resume continues it.
# Started by launch.sh in the tmux window "spot-watch". No credentials needed: the metadata service is local.
set -uo pipefail
URL="http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01"
signalled=""
while true; do
    events=$(curl -s -m 5 -H Metadata:true "$URL" || true)
    if [ -n "$events" ] && echo "$events" | grep -Eq '"EventType": *"(Preempt|Reboot|Redeploy|Terminate)"'; then
        id=$(echo "$events" | grep -Eo '"EventId": *"[^"]+"' | head -n 1)
        if [ "$id" != "$signalled" ]; then
            echo "$(date -u +%FT%TZ) scheduled event: $events"
            pkill -TERM -f "py_rl/cleanrl/cleanrl/ppo.py" && echo "sent SIGTERM to the trainer (checkpoint now)"
            signalled="$id"
        fi
    fi
    sleep 5
done
