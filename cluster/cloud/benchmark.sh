#!/usr/bin/env bash
# ==============================================================================
# 20-minute speed benchmark of the long-run recipe on this machine: real training (warm start, league, the speed
# options), nothing tracked or kept. Prints SPS by part and the dollars per million steps at the price you give
# (Azure's hourly price for this VM size and priority: docs/azure.md lists them, or cluster/azure/price.sh).
#
#   bash cluster/cloud/benchmark.sh --price-per-hour 0.32            # Spot NC36ds_xl_RTXPRO6000BSE_v6, West US 2
#   bash cluster/cloud/benchmark.sh --price-per-hour 3.67 --minutes 10 --num-envs 22 --precision fp16
#
# Any train.sh setting can be given as an environment variable (NUM_ENVS, PRECISION, ASYNC, TRIM, SHM, ...).
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
PRICE="" MINUTES=20
while [ $# -gt 0 ]; do
    case "$1" in
        --price-per-hour) PRICE="$2"; shift 2;;
        --minutes) MINUTES="$2"; shift 2;;
        --num-envs) export NUM_ENVS="$2"; shift 2;;
        --precision) export PRECISION="$2"; shift 2;;
        *) echo "unknown option $1" >&2; exit 2;;
    esac
done
[ -n "$PRICE" ] || { echo "give --price-per-hour (the VM's \$/h; docs/azure.md)" >&2; exit 2; }
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
# W&B logging runs as in a real run (it costs main-thread time) but offline: nothing is uploaded.
export EXP_NAME="bench_${STAMP}" TOTAL_TIMESTEPS=100000000000 TRACK="${TRACK:-1}" WANDB_MODE=offline SAVE_EVERY=100000000000
LOG="logs/benchmark_${STAMP}.log"
mkdir -p logs
echo "[BENCH] $MINUTES minutes; log $LOG"
( while sleep 30; do
      echo "[BENCH] $(date -u +%T) load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)" \
           "gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -n 1)"
  done ) >> "$LOG" 2>&1 &
SAMPLER=$!
# SIGTERM after the time limit; ppo.py exits (no checkpoint: the benchmark does not keep one).
timeout -s TERM "$(( MINUTES * 60 ))" bash cluster/cloud/train.sh >> "$LOG" 2>&1 || true
kill "$SAMPLER" 2>/dev/null || true
rm -rf runs/PolybotsCombat-v0__"${EXP_NAME}"__* wandb/offline-run-*bench_"${STAMP}"* 2>/dev/null || true
echo
grep -E "^\[AZURE\]" "$LOG" | head -n 3
grep "^\[BENCH\]" "$LOG" | tail -n 3
.venv/bin/python tools/speed_report.py "$LOG" --skip 5 --price-per-hour "$PRICE"
echo "(the first 5 iterations are left out: start-up, CUDA warm-up and the critic warm-up's cheaper updates)"
