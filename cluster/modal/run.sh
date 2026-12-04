#!/usr/bin/env bash
# ==============================================================================
# `modal run` from a frozen copy of this working tree, so that files changing while the image builds (an editor, a
# test cache, another agent's edits) cannot abort the upload. Same arguments as `modal run`'s function part:
#
#   bash cluster/modal/run.sh smoke
#   bash cluster/modal/run.sh bench --num-envs 14
#   bash cluster/modal/run.sh --detach launch --exp-name devin_coach_v1_modal_s2 --seed 2 --total-timesteps 3000000 \
#       --recipe cluster/combat_coach_v1.env
#
# SNAPSHOT=git copies the committed tree (git HEAD) plus cluster/modal/ instead of the working tree.
# The copy skips what train_app.py never uploads anyway (runs/, outputs/, .venv, .git, rules files, ...).
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$PWD"
MODAL="${MODAL:-$(command -v modal || echo "$REPO/../polyAI/.venv/bin/modal")}"
SNAP=$(mktemp -d "${TMPDIR:-/tmp}/polyai-modal-src.XXXXXX")
trap 'rm -rf "$SNAP"' EXIT
if [ "${SNAPSHOT:-worktree}" = "git" ]; then
    git archive HEAD | tar -x -C "$SNAP"
    rsync -a cluster/modal/ "$SNAP/cluster/modal/"
else
    rsync -a --exclude .git --exclude .venv --exclude .runtime --exclude /runs --exclude /outputs --exclude /wandb \
        --exclude /logs --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'rules*.json' \
        --exclude 'GameLogicData*' --exclude 'pol_env/Tribes/out' ./ "$SNAP/"
fi
DETACH=()
[ "${1:-}" = "--detach" ] && { DETACH=(--detach); shift; }
ENTRY="${1:?give an entrypoint: smoke | bench | launch}"; shift
cd "$SNAP"
POLYAI_MODAL_SRC="$SNAP" "$MODAL" run ${DETACH[@]+"${DETACH[@]}"} "cluster/modal/train_app.py::$ENTRY" "$@"
