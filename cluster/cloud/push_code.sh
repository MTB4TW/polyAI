#!/usr/bin/env bash
# Copy this checkout's current branch to the VM as a git repository, without GitHub credentials on the VM
# (docs/azure.md, step 3). Run on your Mac from the repo (a worktree works too):
#
#   bash cluster/cloud/push_code.sh azureuser@<vm ip>
#
# It sends a git bundle of HEAD (committed work only) and clones or updates ~/polyAI on the VM. If the branch is on
# GitHub you can instead clone it there over `ssh -A` (your Mac's key, forwarded, nothing stored on the VM).
set -euo pipefail
HOST="${1:?usage: $0 user@host}"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "note: uncommitted changes are not sent (commit first)"
BUNDLE=$(mktemp -t polyai.XXXXXX).bundle
git bundle create "$BUNDLE" HEAD "$BRANCH" >/dev/null
scp -q "$BUNDLE" "$HOST:polyai.bundle"
rm -f "$BUNDLE"
ssh "$HOST" "set -e; if [ -d polyAI/.git ]; then cd polyAI && git fetch -q ../polyai.bundle '$BRANCH:refs/remotes/bundle/$BRANCH' \
    && git checkout -q -B '$BRANCH' 'refs/remotes/bundle/$BRANCH'; else git clone -q -b '$BRANCH' polyai.bundle polyAI; fi; \
    cd ~/polyAI && git log --oneline -1"
echo "code on $HOST:~/polyAI (branch $BRANCH)"
