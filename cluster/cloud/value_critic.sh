#!/usr/bin/env bash
# H4 (value): collect plain-policy games for the fog critic on seeds 30000+, then fit shaped / mc / mix critics.
# Usage (from the repo root on a VM): cluster/cloud/value_critic.sh MODEL OUT [PROCS] [GAMES_PER_PROC_SEEDS]
#   MODEL  checkpoint (.cleanrl_model, with its .privileged_critic.pt)
#   OUT    folder for data/ and the fitted critics
# Records turn starts only (the positions the search scores). Each process plays seeds [base, base+n) against champion, champion:sample, rush and B0 itself, both seats.
set -u
MODEL=$1; OUT=$2; PROCS=${3:-8}; N=${4:-250}
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/data" "$OUT/logs"
for i in $(seq 0 $((PROCS - 1))); do
  a=$((30000 + i * N)); b=$((a + N - 1))
  $PY tools/fog_critic.py collect --model-path "$MODEL" --out "$OUT/data" --seeds "$a-$b" --seed "$i" --every 100000 \
      --opponents champion_polybots champion_polybots:sample rush "snapshot:$MODEL" > "$OUT/logs/collect_$i.log" 2>&1 &
done
wait
echo "collected $(ls "$OUT/data" | wc -l) games at $(date -u +%H:%M)"
export OMP_NUM_THREADS=$PROCS MKL_NUM_THREADS=$PROCS
for t in ${TARGETS:-mix mc shaped}; do  # one at a time: each holds every position in memory (~13 KB each)
  $PY tools/fog_critic.py fit --model-path "$MODEL" --data "$OUT/data" --target $t --mix 0.5 \
      --out "$OUT/fog_critic_$t.pt" > "$OUT/logs/fit_$t.log" 2>&1
  echo "fit $t done at $(date -u +%H:%M)"
done
echo "fitted at $(date -u +%H:%M)"
