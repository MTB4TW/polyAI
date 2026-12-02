#!/usr/bin/env bash
# After a finished run (launch.sh calls this): polybots diagnostic evaluation, W&B upload of the final checkpoint,
# the done marker, and with AUTO_DEALLOCATE=1 the VM's deallocation (compute billing stops; the disk stays).
# The evaluation folder is written under outputs/evaluations/ for you to copy back and commit (CLAUDE.md rule 3;
# docs/azure.md "Results"). Settings come from ~/polyai-run.env.
set -uo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1090
source "$HOME/polyai-run.env"
source .venv/bin/activate
# JDK 11 for the Tribes wrapper each env worker starts (bootstrap.sh installs it; on the Mac, .runtime/).
J11=$(ls -d /usr/lib/jvm/java-11-openjdk-*/bin "$PWD"/.runtime/jdk-11*/Contents/Home/bin 2>/dev/null | head -n 1 || true)
[ -n "$J11" ] && export PATH="$J11:$PATH"
SEED="${SEED:-1}"
RUN_DIR=$(ls -d runs/PolybotsCombat-v0__"${EXP_NAME}"__"${SEED}"__* 2>/dev/null | sort | tail -n 1)
MODEL="$RUN_DIR/${EXP_NAME}.cleanrl_model"
if [ ! -f "$MODEL" ]; then
    # Stopped by the budget guard: the newest checkpoint (saved at the STOP) is the result.
    MODEL=$(ls -t "$RUN_DIR"/model_checkpoint_*.cleanrl_model 2>/dev/null | head -n 1)
fi
[ -n "$MODEL" ] && [ -f "$MODEL" ] || { echo "[FINISH] no model in $RUN_DIR" >&2; exit 1; }
EVAL_ID="polybots_diag_${EXP_NAME}_scripted_$(date -u +%Y%m%d)"
INIT_FROM="${INIT_FROM:-runs/init/combat_pcritic_t1_league_swap_4m.cleanrl_model}"
OPPONENTS=(${EVAL_OPPONENTS:-rush heuristic random})
# Paired with the starting checkpoint's own polybots diagnostic (same seeds, seats and opponents) when known.
case "$(basename "$INIT_FROM")" in
    combat_pcritic_t1_league_swap_4m.cleanrl_model) EVAL_BASELINE="${EVAL_BASELINE-outputs/evaluations/polybots_diag_league4m_scripted_20261123}";;
    riders_final_4m.cleanrl_model) EVAL_BASELINE="${EVAL_BASELINE-outputs/evaluations/polybots_diag_riders8m_scripted_20261123}";;
esac
BASELINE_ARGS=()
[ -n "${EVAL_BASELINE:-}" ] && BASELINE_ARGS=(--baseline "$EVAL_BASELINE")
# The learner's tribe from the recipe: an Oumaji run is evaluated as Oumaji (without a recipe: Bardur, as before).
TRIBE_ARGS=()
LEARNER_TRIBES=$( (if [ -n "${RECIPE:-}" ]; then source "$RECIPE"; fi; echo "${POLYVISION_POLYBOTS_LEARNER_TRIBES:-4}") 2>/dev/null | tail -n 1)
case "${LEARNER_TRIBES%%,*}" in
    7) TRIBE_ARGS=(--learner-tribe imperius);; 10) TRIBE_ARGS=(--learner-tribe oumaji);; 13) TRIBE_ARGS=(--learner-tribe xinxi);;
esac

echo "[FINISH] $(date -u +%FT%TZ) evaluating $MODEL as $EVAL_ID"
python tools/evaluate_polybots.py --model-path "$MODEL" --opponents "${OPPONENTS[@]}" ${TRIBE_ARGS[@]+"${TRIBE_ARGS[@]}"} \
    --eval-id "$EVAL_ID" ${BASELINE_ARGS[@]+"${BASELINE_ARGS[@]}"} || echo "[FINISH] evaluation failed (rerun it by hand)"
if [ -f "$INIT_FROM" ]; then
    # Head to head against the checkpoint it started from (both seats, 100 maps).
    python tools/evaluate_polybots.py --model-path "$MODEL" --opponents "snapshot:$INIT_FROM" ${TRIBE_ARGS[@]+"${TRIBE_ARGS[@]}"} \
        --eval-id "${EVAL_ID/_scripted_/_vs_init_}" || echo "[FINISH] head-to-head evaluation failed"
fi

if [ "${WANDB_UPLOAD:-1}" = "1" ]; then
    python tools/wandb_checkpoint.py --entity "${WANDB_ENTITY:-polyai-stanford}" --project "${WANDB_PROJECT:-polyAI}" \
        upload "$MODEL" --name "$EXP_NAME" --evaluation-id "$EVAL_ID" || echo "[FINISH] W&B upload failed (wandb login?)"
fi
echo "$(date -u +%FT%TZ) $MODEL $EVAL_ID" > "$HOME/polyai-run.done"
echo "[FINISH] done. On your Mac: bash cluster/cloud/fetch_results.sh <vm address> $EXP_NAME"

if [ "${AUTO_DEALLOCATE:-0}" = "1" ]; then
    # The VM's system-assigned identity (create_vm.sh gives it Virtual Machine Contributor on its resource group).
    VM_ID=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute/resourceId?api-version=2021-02-01&format=text")
    echo "[FINISH] deallocating $VM_ID in 10 minutes (touch ~/polyai-keep-vm to cancel)"
    sleep 600
    if [ -f "$HOME/polyai-keep-vm" ]; then echo "[FINISH] ~/polyai-keep-vm exists: not deallocating"; exit 0; fi
    az login --identity >/dev/null && az tag update --resource-id "$VM_ID" --operation merge --tags polyai=done >/dev/null
    az vm deallocate --ids "$VM_ID" --no-wait && echo "[FINISH] deallocation requested"
fi
