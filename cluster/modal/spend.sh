#!/usr/bin/env bash
# ==============================================================================
# Modal spend so far this month, the current rates, and what is still running (the budget is about $30,
# "FOR DEVIN'S CLAUDE.md" section 5b). One train call costs about $1.01/h (cpu=16, 32 GiB): at most ~$6 per 6-h call.
#
#   bash cluster/modal/spend.sh            # this month
#   bash cluster/modal/spend.sh 2026-11    # another month
#
# Stop a running call: modal app stop <app id from the list below> (ppo.py's last save stays on the Volume).
# ==============================================================================
set -euo pipefail
MODAL="${MODAL:-$(command -v modal || echo "$(cd "$(dirname "$0")/../.." && pwd)/../polyAI/.venv/bin/modal")}"
"$MODAL" billing summary --for "${1:-this month}"
"$MODAL" billing rates 2>/dev/null | grep -E "^ *(CPU|Memory|Volumes):" || true
"$MODAL" app list
