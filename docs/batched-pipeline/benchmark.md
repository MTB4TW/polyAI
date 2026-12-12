# Combined gates and quiet-machine benchmark

Everything here is **diagnostic, not canonical** (CLAUDE.md rule 2). Seeds are 30000 and up, there are no test-pool
evaluations, and the P7 runs use DEV seeds 1-20.

The work had two parts:

1. Gate every batched switch **on together** (the "all-on" configuration) under both schedulers, with 1 and 2 shards.
2. Benchmark the coach-v1 recipe on a quiet Mac: today's `ppo.py` against batched lockstep all-on and ragged all-on.

**All-on** means `--kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool` with
`POLYVISION_FAST_ENCODER_EXTRA=1`.

Machine: an Apple M5 (4 performance and 6 efficiency cores) with JDK 11 and MPS. No other agent was running. The
1-minute load average was 0.65-2.44 before each run, and a run only started once the load had dropped below 2.5 (the
benchmark tool waits for this).

## 1. Combined gates

**No interaction bug was found.** Every gate passed on the first run, so no production code changed apart from one
read-only diagnostic: the shard `stats` command now also reports that process's opponent-path counters.

| gate | configuration | result |
|---|---|---|
| L3 lockstep, league (coach mix), N=8, 300 steps (`opponents_parity.py --kernels all=vec --snapshot-pool --shards 1`) | all-on, FE=1 | **OK**, no RNG leak. 68 episodes (snapshot 20, champion 34, rush 14). 2,847 champion states through pairsafe (2,813 stacked heads), 1,173 stacked snapshot decisions, 32/32 live verifications passed. Fallbacks 0 / 42,067 component slots |
| L3 lockstep, league, 2 shards | all-on, FE=1 | **OK**. 68 episodes. Pairsafe 1,077 + 1,770 states, stacked 746 + 427 decisions (counted inside the shard processes), 32 + 32 verifications. Fallbacks 0 / 22,810 + 19,257 |
| L3 lockstep, champion_shm (champion:sample, privileged rows in shared memory), 1 shard | all-on, FE=1 | **OK**. 146 episodes, 4,282 pairsafe states. Fallbacks 0 / 29,796 |
| L3 lockstep, champion_shm, 2 shards | all-on, FE=1 | **OK**. 146 episodes, 2,188 + 2,094 pairsafe states, 0 fallbacks |
| T3 ragged, league, 8 slots, 3 rollouts of 240 rows (`ragged_invariance.py ... --lock-plain --lock-kernels all=legacy`) | ragged side all-on; the lockstep side is the **reference** (legacy kernels, exact champion, batch-1 snapshots, no pool) | **PASS**. 736 rows compared field by field (obs, privileged obs, CSR legal ids and features, action, logprob, value, reward, flags) and 179 GAE rows checked. Games: snapshot 4, champion 4, rush 2. 27 drain ticks, 0 fallbacks |
| T3 ragged, league, 2 shards | same | **PASS**. 738 rows, 140 GAE rows, 22 drain ticks, 0 fallbacks |
| T3 ragged, champion:sample, 1 / 2 shards | same | **PASS**. 729 / 735 rows, 514 / 503 GAE rows, 33 / 34 games, 0 fallbacks |
| P7 `eval_slots.py --kernels all=vec`, DEV seeds 1-20, both seats, rush + champion_polybots, 8 slots, FE=1 (exact evaluation modes, rule E1) | allfeat 1M | **80/80** `episodes.jsonl` rows identical, 8,167 learner observations, 0 fallbacks |
| P7, same | coach s11 1.5M (`polyAI-coach/runs/modal/devin_coach_v1_modal_s11/.../model_checkpoint_1500000`) | **80/80** identical, 7,017 observations, 0 fallbacks |
| committed `tools/tests/test_batched_combined.py` (opt-in) | L3 league / champion_shm x 1 / 2 shards (150 steps); T3 league / champion x 1 / 2 shards (ragged all-on vs the reference lockstep); T1 `ppo.py` (async) vs `ppo_batched.py` all-on, `--async-update`, N=4, bitwise (checkpoints, resume bundle, sidecar, scalars), with the snapshot-only league (the M5h setting) and with champion:sample, each x 1 / 2 shards | **12 passed** (98 s). Every vec run had every slot on the pipeline and 0 fallbacks |
| regression after the tool changes | `test_batched_vecenv_parity.py`, `test_batched_scheduler_invariance.py`, `test_batched_shards.py`, `test_batched_opponents_m5h.py` | 22 passed |

What these gates cover that was not covered before: `stacked` / `pairsafe` with `--shards 2`, with the ragged scheduler,
and with `POLYVISION_FAST_ENCODER_EXTRA=1`. They also cover all of that together with every vec kernel, so the M5h
"not gated" item is closed. The legacy side of every L3 / T1 / P7 run also ran with FE=1. That is exact only because
of M5a's fast encoder, which is bitwise equal to the slow path by its own gate.

Rerun:

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... \
       OMP_NUM_THREADS=1 POLYVISION_FAST_ENCODER_EXTRA=1
python tools/batched/opponents_parity.py --config league champion_shm --num-envs 8 --steps 300 --snapshot-pool \
    --champion-batch pairsafe --snapshot-batch stacked --kernels all=vec --shards 2
python tools/batched/ragged_invariance.py --config league --slots 8 --rows 240 --rollouts 3 --kernels all=vec \
    --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool --shards 2 --lock-plain --lock-kernels all=legacy
python tools/batched/eval_slots.py --kernels all=vec --slots 8 --model-path <ckpt> --opponents rush champion_polybots \
    --seed-start 1 --seeds 20
POLYVISION_RUN_JAVA_TESTS=1 POLYVISION_RUN_BATCHED_EQUIV=1 python -m pytest tools/tests/test_batched_combined.py
```

Tool changes made for these gates:
- `opponents_parity.py --shards`
- `vecenv_parity.run(sharded_kw=...)`
- `ragged_invariance.py --champion-batch / --snapshot-batch / --snapshot-pool / --lock-plain`
- `bench_vecenv.py --snapshot-pool --seed`
- `shards.py`: the `stats` command adds `opponent_paths`

## 2. Benchmark (`tools/batched/bench_combined.py`)

**Recipe.** These are the s11 run's own arguments, read from its resume bundle. The env is `cluster/combat_coach_v1.env`
without the anchor, which is how s11 ran:
- network and actions: spatial_resnet_composed, legal_features, 512 legal rows, privileged critic;
- returns: gamma 0.99 per turn, GAE 0.95;
- PPO: lr 2.5e-4, 8 epochs, minibatch 512, 4096 samples per iteration, target_kl 0.02, ent 0.01, no value clipping,
  recompute tolerance 0.02, trimmed legal padding, 4 torch threads;
- device: `--mps` here (s11 ran on CUDA).

The env is `COACH_ENV` plus league simple prob 0.35 and max self 16. The opponents are the allfeat 1M snapshot, the
champion (scripted p=0.5) and rush, with seat swap 0.5 and 20-turn games. Each run starts from allfeat 1M.

**Protocol.** There are 13 configurations x 3 repeats (seeds 30700-30702). Repeats were interleaved, so each repeat ran
every configuration in turn. Each run was 2 warm-up iterations plus 12 measured iterations; ragged runs had 11 measured
iterations, because its rollouts close slightly more than 4096 rows. The "trainer SPS" of a run is the median of
`4096 / iteration wall` over its measured iterations. The table gives the median of the 3 run medians and their range.

The baseline is **today's `ppo.py`** at the production geometry: `--env-backend async`, N=32 x 128,
`--async-update --shm-privileged-obs`, FE off. Batched lockstep uses `--async-update` and T = 4096 / N. Ragged uses
`--rows-per-rollout 4096`, and `ppo_ragged.py` has only a synchronous update.

| config | N | shards | trainer SPS, median of 3 runs (range) | rollout s | update s | epochs (median) | SPS when the update ran <= 3 epochs (iterations) | SPS at 8 epochs (iterations) | env rows/s in the rollout, low-epoch iterations |
|---|---|---|---|---|---|---|---|---|---|
| **async ppo.py (today)** | 32 | - | **350** (317-354) | 11.84 | 7.18 | 4.0 | 430 (17) | 239 (10) | 430 |
| lockstep all-on | 128 | 1 | 462 (458-468) | 8.88 | 4.39 | 3.0 | 479 (19) | 346 (8) | 479 |
| lockstep all-on | 128 | 2 | 473 (426-480) | 9.02 | 5.80 | 4.0 | 566 (17) | 292 (10) | 567 |
| lockstep all-on | 128 | 4 | 439 (436-454) | 9.34 | 6.54 | 4.0 | 593 (17) | 304 (10) | 593 |
| **lockstep all-on** | **512** | **1** | **574** (460-578) | 7.34 | 4.58 | 3.0 | 614 (21) | 304 (10) | 614 |
| lockstep all-on | 512 | 2 | 468 (291-640) | 8.75 | 6.15 | 3.5 | **754** (18) | 331 (7) | 754 |
| lockstep all-on | 512 | 4 | 520 (291-556) | 9.08 | 7.71 | 3.5 | 698 (18) | 330 (10) | 698 |
| ragged all-on | 128 | 1 | 328 (224-346) | 5.94 | 9.75 | 6.0 | 436 (6) | 259 (15) | 728 |
| ragged all-on | 128 | 2 | 324 (310-356) | 3.86 | 8.86 | 6.5 | 491 (5) | 285 (15) | 1,116 |
| ragged all-on | 128 | 4 | 345 (312-358) | 3.29 | 9.26 | 6.5 | 550 (6) | 297 (17) | 1,281 |
| ragged all-on | 512 | 1 | 343 (279-346) | 5.31 | 7.80 | 6.0 | 534 (2) | 270 (15) | 986 |
| ragged all-on | 512 | 2 | 349 (340-375) | 3.43 | 8.62 | 6.0 | 663 (3) | 291 (14) | 1,722 |
| ragged all-on | 512 | 4 | 429 (366-457) | 2.75 | 7.60 | 5.0 | 690 (3) | 313 (14) | **1,954** |

Notes:
- **Epochs.** Under `--async-update`, the line `ppo.py` prints for iteration k reports the update of rollout k-1. The
  epoch counts above are shifted to match: the k-th `losses/epochs_completed` scalar belongs to line k+1. The tool now
  does this shift itself.
- **Warm start.** After a warm start, `target_kl` lets more and more epochs run. Inside a 14-iteration window the
  epochs climb from 1-2 to 8, so every configuration spends its last 4-5 iterations at 8 epochs. The coach L4 runs
  averaged **2.5** epochs in steady state (m0a-benchmark.md). The "<= 3 epochs" column is the closest measured stand-in
  for that steady state. The "8 epochs" column is the learner-bound regime.
- **Disturbed window.** Repeat 2 of lockstep 512/2 and 512/4, and of ragged 128/1, ran during a window in which every
  phase was 2-3x slower: rollout 20-30 s, an 8-epoch update 30-40 s instead of 12 s. Those runs ran back to back, and
  their neighbours on either side were normal. That is the 291 / 224 at the bottom of the ranges. The medians are
  robust to it, but it is why the spread is wide.
- Every run exited 0. Logs and the raw JSONL are in the session scratchpad (`combined/bench_logs`,
  `combined/bench.jsonl`), not in the repo.

**Speed-up over today's ppo.py on this Mac (same recipe, same window):**

| regime | ppo.py async | best lockstep all-on | best ragged all-on |
|---|---|---|---|
| whole window, median of run medians | 350 | 574 (N=512, 1 shard): **1.64x** | 429 (N=512, 4 shards): 1.23x |
| update at <= 3 epochs (close to the coach steady state) | 430 | 754 (N=512, 2 shards): **1.75x** | 690 (512/4): 1.60x |
| update at 8 epochs (learner-bound) | 239 | 331-346: 1.4x | 313: 1.3x |

The plan's 1.3x acceptance gate (section 0) is met by lockstep all-on on this Mac in every regime. The margin is
1.4-1.75x. These are diagnostic numbers from three repeats on one machine; no L4 measurement exists.

### Is the learner now the bound? (Mac, MPS)

- **At 8 epochs, yes, for every configuration.** An 8-epoch update takes about 12 s per 4096 samples on MPS, longer
  than any batched rollout. Every config then lands at 300-350 SPS. The lockstep trainer waits for the learner: the
  `wait` is 1-3 s per iteration.
- **At the coach steady state (about 2.5 epochs), lockstep is still rollout-bound, and ragged's env side is ahead of the
  learner.**
  - Uncontended, the MPS update costs about 1.3-1.5 s per epoch per 4096 rows (3.1-3.2k samples/s per epoch, from the
    ragged runs, whose update does not overlap anything) plus a fixed 0.3-1 s. That makes the Mac learner cap at 2.5
    epochs about 4096 / (2.5 x 1.4 + 0.6) ≈ **1.0-1.1k SPS**.
  - Lockstep rollouts reach only 600-750 rows/s. Its rollout gets 2x slower whenever the overlapped update is long:
    rollout 4.5-5 s with a 2 s update, against 9-11 s with a 12 s update. The `--async-update` learner is a thread in
    the trainer process, so it competes with the rollout loop for the GIL and the CPU.
  - Ragged rollouts (policy forwards included) reach **1.95k rows/s** at N=512 with 4 shards. This is above the
    learner cap, but `ppo_ragged.py` runs the update synchronously, so its trainer SPS is rows / (rollout + update).
- **The next lever on the Mac is an overlapped update for the ragged scheduler, not more env work** (the plan's stop
  rule, section 0.7). With ragged's env side at about 1.9k rows/s and a learner cap of about 1.0-1.1k SPS at 2.5 epochs,
  ragged with an async update would be learner-bound at about **1.0k SPS**: about 2.4x today's `ppo.py` in the same
  regime (430), against 1.75x for lockstep. Ideally the update would run in a separate process to avoid the GIL
  contention seen in lockstep. Neither exists yet.

### Projected L4 SPS

Sources: the earlier measured **L4 learner cap of about 3.3k samples/s (fp32, 8 epochs)**, and the coach L4 runs'
average of **2.5 epochs** under target_kl.

- **Learner cap on the L4.**
  - At 8 epochs: 3.3k SPS.
  - At 2.5 epochs: 3.3k x 8 / 2.5 ≈ **10.5k SPS**. This is an upper bound, because the fixed per-update cost (GAE,
    recompute, diagnostics) does not scale with the epochs. On the Mac that cost is 10-20% of a 2.5-epoch update.
- **Env side on the L4.** On the Mac, ragged all-on gives about 490 rows/s per shard process (1.95k with 4 shards).
  Env-only (below): 1.05 ms of CPU per learner row in one process, 1.94 ms per row with 4 shards.
  - Per-core speed of the L4 host relative to this Mac comes from today's `ppo.py` at the same N=32. The L4 runs
    logged a median of 233 SPS in steady state (s11/s12/s15), against 430 here at <= 3 epochs. That gives a factor
    of about 0.54.
  - With about 14 shard processes on the 16-vCPU host, the env side is about 14 x 490 x 0.54 ≈ **3.7k rows/s**.
- **Projection: about 3.5-4k SPS on the L4** with ragged all-on (or lockstep with many shards), about 15x today's
  233 SPS. This assumes an overlapped update for ragged; lockstep's barrier and its in-process update thread would
  cost part of it.
  - At the steady-state 2.5 epochs the L4 learner (cap about 10k) is **not** the bound. The env side is.
  - If an update ran all 8 epochs (critic warm-up, cold starts), the learner would bind at about 3.3k.
  - This is a projection, not a measurement. It rests on the 0.54 per-core factor, on shard scaling to 14 processes
    (measured only up to 4 here), and on the BLAS selftests for `pairsafe` / `stacked` / threat passing on Linux.
    They have not been run there. If they fail, those paths fall back to the slower exact code.

### Env-only ceiling of the best configuration (`bench_vecenv.py --config league`, N=512, all-on, random legal learner actions, 15 steps after 3 warm-up)

| layout | env steps/s |
|---|---|
| 1 process (`batched`) | 878 |
| 2 shards | 1,306 |
| 4 shards | 1,865 |

At N=512 with 1 shard, the best lockstep trainer reached 614 rows/s at low epochs, 70% of its env-only ceiling. With 2
shards it reached 754 against a ceiling of 1,306 (58%). The gap is the policy forward, the legal-tensor extraction and
the concurrent update.

Per learner row, in-process N=512 all-on (the best trainer configuration's env), in ms of CPU. There were 1.39
observations per learner row (league snapshot seats included), 1.0 translations, 51.6 slots per observe call, and 0
fallbacks.

| part | ms / row |
|---|---|
| slot machine total | **1.05** (the wiring doc's all=vec with exact / batch1 opponents: 1.54; legacy: 3.31) |
| engine steps | 0.015 |
| observation pipeline | 0.43 |
| - translate (learner rows only) | 0.158 |
| - pbx.threat | 0.055 |
| - privileged | 0.032 |
| - pbx.units / territory / memory / terrain | 0.024 / 0.023 / 0.023 / 0.022 |
| - pbx.actions / base_obs / cities / legal_features / opponent / catalog | 0.016 / 0.014 / 0.012 / 0.011 / 0.009 / 0.004 |
| outside the pipeline (opponents with pairsafe / stacked, reward, combat states, bookkeeping) | ~0.61 |

With 4 shards the per-row CPU rises to 1.94 ms. Each shard has 128 slots and 17 slots per observe call, so batches are
smaller, and the sharded counters include the reset's observations.

Rerun:

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
python tools/batched/bench_combined.py --configs async lockstep ragged --slots 128 512 --shards 1 2 4 \
    --repeats 3 --iterations 12 --warmup 2 --interleave --load-limit 2.5 --out <file>.jsonl     # ~2 h
POLYVISION_FAST_ENCODER_EXTRA=1 python tools/batched/bench_vecenv.py --config league --num-envs 512 --steps 15 \
    --warmup 3 --kinds batched sharded --shards 4 --champion-batch pairsafe --snapshot-batch stacked \
    --snapshot-pool --kernels all=vec
```

## Changelog note (for the integrator)

> Batched pipeline combined gates: every switch on together (`--kernels all=vec`, `--champion-batch pairsafe`,
> `--snapshot-batch stacked --snapshot-pool`, `POLYVISION_FAST_ENCODER_EXTRA=1`) is bitwise equal to the old path
> under lockstep (L3 league and champion_shm, T1 league-snapshot and champion, 1 and 2 shards) and ragged (T3 vs the
> reference lockstep, league and champion, 1 and 2 shards), and P7 80/80 for allfeat 1M and s11 1.5M. New opt-in
> test `tools/tests/test_batched_combined.py` (12 tests). Tools: `opponents_parity --shards`,
> `ragged_invariance` opponent flags and `--lock-plain`, `bench_vecenv --snapshot-pool`, new `bench_combined.py`.
> Diagnostic Mac benchmark: lockstep all-on 1.64x (whole window) to 1.75x (<= 3 epochs) today's ppo.py.
> No change to the environment, observation, action space, reward or network; no contract bump.

## Incomplete

- **Ragged has no overlapped update.** It is the measured gap between ragged's env side (1.95k rows/s) and its trainer
  SPS (429), and the most valuable next change. It is not built (`ppo_ragged.py` refuses `--async-update`).
- **No L4 / Linux run.** The L4 numbers are a projection, and the BLAS-dependent selftests are untested there.
- **Short windows.** 14 iterations per run, all inside the warm-start epoch climb. A steady-state measurement (more than
  100 iterations, epochs settled around 2.5) would replace the "<= 3 epochs" stand-in.
- **Shard scaling** is measured only up to 4 shards, on 4 performance and 6 efficiency cores.
- **League game counts in T3 are small** (8-10 games per run at 8 slots); the L3 and T1 league runs carry most of the
  league evidence.
- Not gated together: `--champion-batch batched` and `--snapshot-batch grouped` (not exact by design), and
  `--ragged-update-rows` / `--ragged-minibatch fixed` with all-on (only the default update shapes ran).
