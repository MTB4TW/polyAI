#!/usr/bin/env bash
# Mission H3: grade a training run's checkpoints while it trains (polybots diagnostic, not canonical).
# Every checkpoint at a multiple of EVERY (1M) steps plays map seeds 1-50, both seats (100 games), against each of
# OPPONENTS (champion_polybots:sample rush), paired with the same games of the baseline (B0, played first).
# Run detached on the training VM, at low priority:
#   EXP_NAME=... BASE=runs/.../model_checkpoint_6832896.cleanrl_model nohup bash cluster/cloud/rl_quickcheck.sh &
# Results: outputs/evaluations/polybots_diag_qc_<EXP_NAME>_<steps>_<opponent>/ and one line each in
# logs/<EXP_NAME>_quickcheck.tsv (steps, opponent, win, loss, timeout, paired diff vs B0).
set -uo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
J11=$(ls -d /usr/lib/jvm/java-11-openjdk-*/bin 2>/dev/null | head -n 1 || true)
[ -n "$J11" ] && export PATH="$J11:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export KEVINZ_BOT_SRC="${KEVINZ_BOT_SRC:-$HOME/kevinz-bot/src}"
: "${EXP_NAME:?}" "${BASE:?}"
EVERY="${EVERY:-1000000}"
OPPONENTS=(${OPPONENTS:-champion_polybots:sample rush})
TSV="logs/${EXP_NAME}_quickcheck.tsv"
DATE=$(date -u +%Y%m%d)
slug() { echo "$1" | tr ':' '_'; }
evaluate() {  # model eval_id opponent [baseline]
    local base=()
    [ -n "${4:-}" ] && base=(--baseline "$4")
    rm -rf "outputs/evaluations/$2"  # a run that failed half way
    nice -n 10 python tools/evaluate_polybots.py --model-path "$1" --opponents "$3" --learner-tribe oumaji \
        --map 1 --size 11 --max-turns 20 --policy argmax --seats 1 2 --seeds 50 --eval-id "$2" "${base[@]}" \
        > "logs/${2}.out" 2>&1
}
for opp in "${OPPONENTS[@]}"; do
    id="polybots_diag_qc_B0_$(slug "$opp")"
    [ -f "outputs/evaluations/$id/summary.json" ] || evaluate "$BASE" "$id" "$opp"
done
while true; do
    RUN_DIR=$(ls -d runs/PolybotsCombat-v0__"${EXP_NAME}"__* 2>/dev/null | sort | tail -n 1)
    for m in $(ls "$RUN_DIR"/model_checkpoint_*.cleanrl_model 2>/dev/null | sort -t_ -k3 -n); do
        steps=$(basename "$m" .cleanrl_model | sed 's/model_checkpoint_//')
        [ $(( steps % EVERY )) -lt 20000 ] || continue   # checkpoints land a few k steps past the multiple
        [ -f "$m.action_interface.json" ] || continue
        for opp in "${OPPONENTS[@]}"; do
            id="polybots_diag_qc_${EXP_NAME}_${steps}_$(slug "$opp")"
            [ -f "outputs/evaluations/$id/summary.json" ] && continue
            evaluate "$m" "$id" "$opp" "outputs/evaluations/polybots_diag_qc_B0_$(slug "$opp")"
            python - "$id" "$steps" "$opp" >> "$TSV" <<'PY'
import json, sys
d = f"outputs/evaluations/{sys.argv[1]}"
s = json.load(open(f"{d}/summary.json"))["by_opponent"]
r = next(iter(s.values()))
try:
    p = json.load(open(f"{d}/paired.json"))
except Exception:
    p = {}
print("\t".join(map(str, [sys.argv[2], sys.argv[3], r.get("win_rate"), r.get("loss_rate"), r.get("timeout_rate"),
                          json.dumps(p.get("by_opponent", p))[:200]])))
PY
        done
    done
    [ -f "$HOME/polyai-run.done" ] && [ -n "$(ls "$RUN_DIR"/*.cleanrl_model 2>/dev/null)" ] && break
    sleep 600
done
