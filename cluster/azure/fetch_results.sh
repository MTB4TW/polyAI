#!/usr/bin/env bash
# Copy a finished run's results from the VM to this checkout (docs/azure.md, step 7). Run on your Mac:
#
#   bash cluster/azure/fetch_results.sh azureuser@<vm ip> polybots_az_1b [--with-checkpoint]
#
# Brings back outputs/evaluations/polybots_diag_<EXP_NAME>_* (commit them, CLAUDE.md rule 3), the training log,
# league_stats.json, and with --with-checkpoint the final checkpoint's files into runs/<run dir>/ (git-ignored;
# W&B has a copy too when WANDB_UPLOAD=1). Then record the run in docs/experiments.md (rule 4).
set -euo pipefail
HOST="${1:?usage: $0 user@host EXP_NAME [--with-checkpoint]}"
EXP="${2:?usage: $0 user@host EXP_NAME [--with-checkpoint]}"
mkdir -p outputs/evaluations logs runs
rsync -az "$HOST:polyAI/outputs/evaluations/" --include="polybots_diag_${EXP}_*/***" --exclude="*" outputs/evaluations/
rsync -az "$HOST:polyAI/logs/${EXP}.log" logs/ || true
RUN=$(ssh "$HOST" "ls -d polyAI/runs/PolybotsCombat-v0__${EXP}__* | tail -n 1")
rsync -az "$HOST:$RUN/league_stats.json" "runs/$(basename "$RUN")/" 2>/dev/null || true
if [ "${3:-}" = "--with-checkpoint" ]; then
    rsync -az "$HOST:$RUN/${EXP}.cleanrl_model" "$HOST:$RUN/${EXP}.cleanrl_model.action_interface.json" \
        "$HOST:$RUN/${EXP}.cleanrl_model.privileged_critic.pt" "runs/$(basename "$RUN")/"
fi
ls -d outputs/evaluations/polybots_diag_"${EXP}"_* 2>/dev/null
echo "Next: git add outputs/evaluations/polybots_diag_${EXP}_* and add a docs/experiments.md row (labelled polybots diagnostic)."
