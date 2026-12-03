#!/bin/bash
# run_one.sh SEED SEAT OUTDIR CRITIC B0 [PYTHONPATH for patched engine]  (run from the frozen 5b81238 checkout)
SEED=$1; SEAT=$2; OUT=$3; CRITIC=$4; B0=$5; EXTRA=${6:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PLANLOG=$OUT/plans_s${SEED}_seat${SEAT}.jsonl EVAL_BRANCH=${EVAL_BRANCH:?} PYTHONPATH=$EXTRA OMP_NUM_THREADS=1 \
  ${PY:-.venv/bin/python} $HERE/traced_search.py --model-path $B0 --learner-tribe oumaji --map 1 --seats $SEAT \
  --opponents champion_polybots --first-seed $SEED --seeds 1 --k 32 --worlds 4 --reply --reply-model champion \
  --fog-critic $CRITIC --terminal critic --replay-missing stop --replan-on decisions --champion-value mix --two-ply \
  --eval-id loss_s${SEED}_seat${SEAT} --output-root $OUT > $OUT/loss_s${SEED}_seat${SEAT}.log 2>&1
