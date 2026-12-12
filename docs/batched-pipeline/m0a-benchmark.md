# M0a knob benchmark (Mac): DIAGNOSTIC

**Label: diagnostic.** These are not canonical results and say nothing about model quality. Every number below is
a speed measurement.

- Machine: one MacBook (Apple silicon, 10 cores, 24 GB), measured 2026-12-12.
- Other agents were sharing the machine (load average about 3-4.5 during the runs).
- Each configuration was run once, so treat differences under about 15% as noise.

## 1. Update throughput (`tools/batched/bench_update.py`)

What was timed:
- `ppo_update.run_ppo_update`, i.e. the trainer's own update code.
- Network: `spatial_resnet_composed` loaded from allfeat 1M, plus the privileged critic with PopArt.
- Legal actions: 161 legal features, at most 512 legal slots.
- Coach geometry: batch 32 x 128 = 4096.
- 2 epochs per timed update with target_kl off, after one warm-up update.
- 4 torch threads.

The batch is synthetic, with the real shapes:
- Observations are sparse 0/1 vectors.
- Legal counts are log-normal: mean 20.1, p99 120, max 512.
- The median widest row in 512 samples is 240 slots. The s11 L4 run logged 224 for `charts/update_legal_width_max`.

The table reports two rates:
- **epoch loop**: samples/s inside the PPO epoch loop.
- **whole update**: samples/s over the whole call, including GAE, the legacy old-logprob recompute and the critic
  diagnostics.

Command (it is the same with `--devices cpu`):
`bench_update.py --devices mps cpu --minibatches 512 2048 --precisions fp32 bf16 --trim on off --epochs 2`

| device | minibatch | precision | trim | epoch loop (samples/s) | whole update (samples/s) |
|---|---|---|---|---|---|
| MPS | 512 | fp32 | on | 3481 | 2477 |
| MPS | 512 | fp32 | off | 2914 | 2162 |
| MPS | 512 | bf16 | on | **4341** | **2879** |
| MPS | 512 | bf16 | off | 3490 | 2472 |
| MPS | 2048 | fp32 | on | 2518 | 1911 |
| MPS | 2048 | fp32 | off | 1697 | 1317 |
| MPS | 2048 | bf16 | on | 1165 | 806 |
| MPS | 2048 | bf16 | off | 1387 | 665 |
| CPU | 512 | fp32 | on | 568 | 453 |
| CPU | 512 | fp32 | off | 491 | 403 |
| CPU | 512 | bf16 | on | 63 | 61 |
| CPU | 512 | bf16 | off | 60 | 59 |
| CPU | 2048 | fp32 | on | 418 | 342 |
| CPU | 2048 | fp32 | off | 404 | 335 |
| CPU | 2048 | bf16 | on | 71 | 69 |
| CPU | 2048 | bf16 | off | 68 | 66 |

What this shows on the Mac:
- **Best setting:** MPS, minibatch 512, bf16, trim on, at about 4.3k samples/s in the epoch loop. That is 1.25x
  fp32. Trimming adds about 1.2x.
- **Minibatch 2048 is slower than 512 on MPS** (0.3-0.7x). The likely cause is memory pressure, since a 2048 x
  512 x 161 float32 feature block alone is 675 MB. This was not investigated further. Do not carry minibatch 2048
  over to the Mac.
- **bf16 on CPU is unusable** (about 8x slower than fp32).
- The CPU learner manages 400-570 samples/s. MPS is 6-7x faster.
- **The fixed cost per update is large.** The epoch loop and the whole-update figures differ by about 30%. That gap
  is GAE plus the full-batch recompute plus critic diagnostics, i.e. about 1 s per 4096-sample update on MPS.
  `--recompute-sample-every` (grouped mode) is the knob that cuts the recompute part.

## 2. Epochs completed under target_kl 0.02 (real runs; `bench_update.py --epochs-from`)

Source: the TensorBoard logs of the coach Modal L4 runs (`runs/modal/devin_coach_v1_modal_*`, read only).

| run | updates | epochs completed: mean (median) | histogram {epochs: updates} | update_s median | SPS median |
|---|---|---|---|---|---|
| s11 | 752 | 2.57 (3) | {1: 201, 2: 151, 3: 269, 4: 102, 5: 5, 8: 24} | 1.21 | 233 |
| s12 | 562 | 2.45 (2) | {1: 195, 2: 113, 3: 161, 4: 66, 5: 3, 8: 24} | 0.93 | 233 |
| s15 | 263 | 2.56 (2) | {1: 83, 2: 81, 3: 64, 4: 11, 8: 24} | 0.93 | 235 |

- target_kl usually stops the update after 1-4 of the 8 epochs, about 2.5 on average.
- The 24 eight-epoch updates in each run are the critic warm-up updates, where approx_kl is 0.
- So the effective update cost is about 2.5 epochs, not 8. Projections that assumed 8 epochs overstate the learner
  cost by about 3x.
- On the Mac this means a 4096-sample rollout costs roughly 4096 x 2.5 / 4300 ≈ 2.4 s in the epoch loop at the best
  setting, plus about 1 s of fixed cost. That makes the learner cap at the coach geometry about 1.2k samples/s on
  MPS bf16 trim, and about 1.05k with fp32 trim. These replace the 3.3k / 375 caps for the Mac only. The L4 needs its
  own run of the same tool.
- In the same logs, legacy `old_logprob_recompute_max_abs_diff` had a median of 0.007 and a max of 0.027 on CUDA.
  That is the crash class that grouped mode removes.

## 3. End-to-end trainer, short (8 envs x 128 steps, 3 iterations)

Setup:
- Real `ppo.py`, legacy recompute, seed 30001.
- The T0 environment: polybots, rush opponent, no league or champion. This is cheaper than the coach mix, so env
  time here is optimistic.
- Learner on MPS or CPU (4 threads).
- The SPS column is cumulative over the whole run, so it includes start-up. The per-iteration columns are the
  ones to compare.

| device | config | final SPS | rollout_s per iteration | update_s per iteration | epochs per iteration |
|---|---|---|---|---|---|
| MPS | full width | 241 | 2.22 / 1.65 / 1.68 | 1.28 / 2.24 / 3.62 | 2 / 6 / 8 |
| MPS | `--overlap-rollout` | 223 | 2.98 / 2.23 / 2.15 | 1.15 / 1.76 / 3.42 | 2 / 4 / 8 |
| MPS | `--trim-legal-padding` | 314 | 1.99 / 1.56 / 1.51 | 0.73 / 1.41 / 2.53 | 2 / 5 / 8 |
| MPS | trim + `--async-update` | 495 | 1.72 / 2.29 / 2.15 | 0.94 / 0.78 / 2.48 (overlapped) | 2 / 2 / 8 |
| CPU | full width | 95 | 1.15 / 1.44 / 1.40 | 4.63 / 8.75 / 14.81 | 2 / 4 / 7 |
| CPU | `--overlap-rollout` | 91 | 1.12 / 1.41 / 1.37 | 4.84 / 8.63 / 16.35 | 2 / 4 / 8 |
| CPU | `--trim-legal-padding` | 95 | 1.01 / 1.10 / 1.31 | 4.02 / 9.73 / 14.95 | 2 / 5 / 8 |
| CPU | trim + `--async-update` | 209 | 1.01 / 1.73 / 1.93 | 4.89 / 8.74 / 13.36 (wait 3.2 / 6.8 s) | 2 / 4 / 7 |

What the end-to-end runs show:
- **`--overlap-rollout` does not help on the Mac in either learner setting.** Rollouts get slower, by 1.3x on MPS
  and 1.0x on CPU, because the main thread's CPU time doubles (0.5 to 1.0 s per rollout).
- With a CPU learner the Mac is learner-bound by a wide margin. Updates take 10x the rollout time.
- With MPS plus trim plus async, the update fits behind the rollout in these short runs.
- Epochs climb to 8 in the first iterations after a warm start, because approx_kl starts small. Steady state is
  about 2.5 (section 2). Short runs therefore overstate update time per iteration.

## Reproduce

```
source <coach polybots env>   # see docs/batched-pipeline/m0a.md
python tools/batched/bench_update.py --devices mps cpu --minibatches 512 2048 --precisions fp32 bf16 \
    --trim on off --num-envs 32 --num-steps 128 --epochs 2 --repeats 1 --torch-threads 4 \
    --epochs-from <run dirs> --json bench_update.json
```

Raw JSON and logs from this measurement were kept outside the repo, in the session scratchpad.
