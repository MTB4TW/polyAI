# Combined gates and quiet-machine benchmark

Everything here is **diagnostic, not canonical** (CLAUDE.md rule 2). Seeds are 30000 and up, there are no test-pool
evaluations, and the P7 runs use DEV seeds 1-20.

The work had three parts:

1. Gate every batched switch **on together** (the "all-on" configuration) under both schedulers, with 1 and 2 shards.
2. Benchmark the coach-v1 recipe on a quiet Mac: today's `ppo.py` against batched lockstep all-on and ragged all-on.
3. Benchmark ragged all-on with `--async-update` (CHANGELOG 141), with the references measured again in the same
   window, under `target_kl` and at a fixed 3 epochs (section 3).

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
| committed `tools/tests/test_batched_combined.py` (opt-in) | L3 league / champion_shm x 1 / 2 shards (150 steps); T3 league / champion x 1 / 2 shards (ragged all-on vs the reference lockstep); T1 `ppo.py` (async) vs `ppo_batched.py` all-on, `--async-update`, N=4, bitwise (checkpoints, resume bundle, sidecar, scalars), with the snapshot-only league (the M5h setting, 20-turn games, 1,536 steps) and with champion:sample, each x 1 / 2 shards | **12 passed** (about 4 min with `test_train_equivalence_m5h.py`). Every vec run had every slot on the pipeline and 0 fallbacks. Every test now also asserts that the batched opponent paths it is about really ran, counted in each shard process: T1 league 1,365 stacked snapshot decisions (680 + 685 with 2 shards), T1 champion 395 pairsafe states (207 + 188), T3 2-shard counters from the ragged shard processes |
| regression after the tool changes | `test_batched_vecenv_parity.py`, `test_batched_scheduler_invariance.py`, `test_batched_shards.py`, `test_batched_opponents_m5h.py` | 22 passed |

**Fixed after review: the league T1 tests were vacuous.** The base T1 harness runs 4-turn games, which changes
`phase1_environment_version` (horizon 4). The league then rejected the snapshot (allfeat 1M, horizon 20) as
incompatible and never played it, so the league T1 tests here and M5h's `test_t1_league_snapshot_stacked*` compared
runs without a single snapshot decision. They now run 20-turn games (1,536 steps to finish enough of them) and pass
bitwise with the snapshot actually playing (1,365 stacked decisions). The T1 champion tests were not affected.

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
- `shards.py`: the `stats` command adds `opponent_paths`; so does the ragged shard worker's `stats` command
  (`scheduler.py`), which `ragged_invariance.py` now reports as `ragged_shard_opponent_paths`
- `vector_env.py`: at close, next to the kernel report, one read-only line per process,
  `[BATCHED] opponent paths: champion_states=N stacked_snapshot_decisions=M`, which the T1 tests check
- `test_train_equivalence_batched._equiv(ignore_tags=...)` passes `--ignore-tags` through (unused by the committed
  tests)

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
`--rows-per-rollout 4096`, and `ppo_ragged.py` had only a synchronous update then (section 3 measures
`--async-update`).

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

**Speed-up over today's ppo.py on this Mac (same recipe, same window).** The first row is one fixed configuration,
the recommended one (lockstep N=512, 1 shard, the README command). The "best" columns pick the best cell per regime,
so they are a different configuration in each row and flatter the result.

| regime | ppo.py async | recommended: lockstep 512/1 | best lockstep cell | best ragged cell |
|---|---|---|---|---|
| whole window, median of run medians | 350 | 574: **1.64x** | 574 (512/1): 1.64x | 429 (512/4): 1.23x |
| update at <= 3 epochs (close to the coach steady state) | 430 | 614: **1.43x** | 754 (512/2): 1.75x | 690 (512/4): 1.60x |
| update at 8 epochs (learner-bound) | 239 | 304: **1.27x** | 346 (128/1): 1.45x | 313 (512/4): 1.31x |

- **The plan's 1.3x acceptance gate (section 0) is met by the recommended configuration in two of the three
  regimes**: 1.64x over the whole window and 1.43x at <= 3 epochs. At 8 epochs it is 1.27x, just below the gate,
  because every configuration is learner-bound there. Only a different cell per regime clears 1.3x everywhere.
- The 1.75x figure is the best of six lockstep cells. That cell (512/2) is unstable: its whole-window run medians
  are 468 / 640 / 291 (median 468, below 512/1's 574), the 291 being the disturbed window described above.
- These are diagnostic numbers from three repeats on one machine; no L4 measurement exists.

**Epoch counts confound the ragged vs lockstep comparison.** Under the same `target_kl`, ragged ran more epochs per
update. Over the measured iterations the mean was about 6 epochs for ragged (5.8-6.1) against 4.3-4.8 for `ppo.py`
and lockstep. Ragged never stopped after 1 epoch (its minimum was 2-3), while most of lockstep's "<= 3 epochs"
iterations stopped after 1 epoch (12 of 18 for 512/2). So "ragged 0.6-0.8x lockstep" and "690 vs 754" are not
like for like: ragged pays for more epochs. At the same epoch count the two are close. At exactly 4 epochs: ragged
512/4 568 SPS (9 iterations), ragged 512/2 525 (9), lockstep 512/1 562 (2), lockstep 128/2 539 (6), `ppo.py` 378 (6).
At exactly 3 epochs: ragged 512/4 676 (2), lockstep 512/1 648 (2). The buckets are small.

A likely cause, not verified: `ppo.py` and lockstep run `--async-update`, so each update trains on a rollout that
was collected by the policy from before the previous update. Its approx_kl starts higher and `target_kl` stops it
sooner. `ppo_ragged.py` updates synchronously on fully on-policy data, so it runs more epochs before hitting the
same KL. If that is the cause, an overlapped ragged update would also run fewer epochs.

### Is the learner now the bound? (Mac, MPS)

- **At 8 epochs, yes, for every configuration.** An 8-epoch update takes about 12 s per 4096 samples on MPS, longer
  than any batched rollout. Every config then lands at 260-350 SPS (ragged 128/1 259 is the lowest). The lockstep trainer waits for the learner: the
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
  ragged with an async update would be learner-bound at about **1.0k SPS**: about 2.3x today's `ppo.py` in the same
  regime (430), against 1.43x for the recommended lockstep configuration. This rests on the Mac learner-cap estimate
  above, not on a measured overlapped ragged run. Ideally the update would run in a separate process to avoid the GIL
  contention seen in lockstep. Neither exists yet.
  - *Later status (section 3):* the overlapped ragged update now exists (in a thread, not a process). Measured: 823
    time-weighted SPS at a fixed 3 epochs (512/4), i.e. 2.11x `ppo.py` and 1.43x lockstep 512/1. That is below this
    estimate's 1.0k, because on MPS the learner slows the rollout's policy forwards about 3x and its own update
    about 1.4x.

### Projected L4 SPS

Sources: the coach L4 runs' own logs (m0a-benchmark.md section 2: s11/s12/s15, read only), and this Mac's ragged
all-on runs.

- **Learner on the L4, measured in steady state: about 3.4-4.4k samples/s.** The coach L4 runs' `update_s` median is
  1.21 s (s11, median 3 epochs) and 0.93 s (s12 and s15, median 2 epochs) per 4096-sample update, i.e. 4096 / 1.21 ≈
  3.4k and 4096 / 0.93 ≈ 4.4k rows/s. That includes the fixed per-update cost (GAE, recompute, diagnostics) and the
  contention of `--async-update` with the rollout, so it is the realistic figure. An earlier draft of this document
  rescaled the 8-epoch cap of 3.3k linearly to about 10.5k at 2.5 epochs; the measured data does not support that,
  because the fixed cost does not shrink with the epochs.
  - If an update runs all 8 epochs (critic warm-up, cold starts), the learner is slower still (about 3.3k, the
    earlier 8-epoch measurement, or lower).
- **Env side on the L4, projected: about 2-2.5k rows/s.** On the Mac, ragged all-on gives about 490 rows/s per shard
  process (1.95k with 4 shards, policy forwards included), and each shard uses about one core (1.94 ms of CPU per
  row with 4 shards; see the env-only run below).
  - Speed of one L4 vCPU relative to one Mac core comes from today's `ppo.py` at the same N=32, which loads every core
    on both machines. The L4 runs logged a median of 233 SPS in steady state, against 430 here at <= 3 epochs: a
    whole-machine ratio of 0.54. The L4 host has 16 vCPUs (about 8 physical cores) and this Mac 10 cores, so per
    vCPU the ratio is about 0.54 x 10 / 16 ≈ **0.34**.
  - With about 14 shard processes on the 16 vCPUs: 14 x 490 x 0.34 ≈ **2.3k rows/s**, if shards scale linearly. They
    were already flattening on the Mac: ragged at N=512 went from 1,722 to 1,954 rows/s (+13%) from 2 to 4 shards.
    So 2.3k is closer to an upper estimate than a midpoint.
  - (An earlier draft multiplied 14 x 490 by the whole-machine ratio 0.54, labelled per core, and got 3.7k. That
    double-counts the L4's vCPUs.)
- **Projection: about 1.5-2.3k SPS on the L4 with ragged all-on, roughly 6-10x today's 233 SPS.**
  - With today's synchronous ragged update, SPS ≈ 1 / (1/env + 1/learner) ≈ 1 / (1/2.3k + 1/3.9k) ≈ **1.45k**.
  - With an overlapped update (built since, CHANGELOG 141), SPS ≈ min(env, learner) ≈ **2-2.3k**, minus the
    contention of the update with the rollout. On the Mac that contention was large (section 3: on the shared MPS
    device the rollout ran at about half its env rate). On CUDA the learner has its own stream, which is not measured. The env side is the likelier bound, but the learner (3.4-4.4k) is within 1.5-2x of it, so it is
    close to co-binding; any env speed-up past about 3.5k would make the learner the bound.
  - Lockstep with many shards would land below this: its barrier and its in-process update thread cost part of it.
  - This is a projection, not a measurement. It rests on the 0.34 per-vCPU factor (from one whole-machine ratio), on
    shard scaling to 14 processes (measured only up to 4 here, already sub-linear), and on the BLAS selftests for
    `pairsafe` / `stacked` / threat passing on Linux. They have not been run there. If they fail, those paths fall
    back to the slower exact code.

### Env-only snapshot (`bench_vecenv.py --config league`, N=512, all-on, random legal learner actions)

**One run per layout, 15 vector steps after 3 warm-up steps, straight after reset**, so it covers the early game only.
It is **not a ceiling**: in the real trainer, ragged reached higher env throughput than this in every layout, policy
forwards included (986 vs 878 rows/s at 1 shard, 1,722 vs 1,306 at 2, 1,954 vs 1,865 at 4). One possible reason (not
checked): right after reset every slot is in its first turns, which may cost more per learner row than the mix of
game phases a long trainer window sees. It is kept for the per-row CPU breakdown below, not as a bound on the trainers.

| layout | env steps/s (single 15-step run) |
|---|---|
| 1 process (`batched`) | 878 |
| 2 shards | 1,306 |
| 4 shards | 1,865 |

Per learner row, in-process N=512 all-on (the best trainer configuration's env), in ms of CPU, from the same single
early-game run. There were 1.39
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

## 3. Ragged `--async-update` (second session, `bench_combined.py`)

Diagnostic, not canonical. Same Mac, same coach-v1 recipe and protocol as section 2 (2 warm-up + 12 measured
iterations, ragged runs 11 because their rollouts close a little more than 4096 rows; seeds 30700-30702; repeats
interleaved; a run starts once the 1-minute load is below 2.5). The references (`ppo.py` async N=32, lockstep all-on
512/1, synchronous ragged all-on 512/4) were measured again in the same window, interleaved with the new cells.

New in `bench_combined.py`:
- configurations `ragged_async` (ragged + `--async-update`) and `<config>_cpu` (without `--mps`);
- `--cells CONFIG:N:S ...` (explicit cells);
- `--fixed-epochs E` (no `target_kl`, exactly E epochs per update);
- `--summarize FILE ...`, which prints the tables below.

Its per-iteration records are aligned the way ppo.py prints them: iteration k's SPS and rollout go with the update that
overlapped it (update k-1), its epochs, `wait_s` and `overlap_s`.

Columns:
- **Trainer SPS** is section 2's metric, the median of the run medians of `rows / iteration wall`.
- **Time-weighted SPS** is all measured rows over all measured iteration walls (all runs of the cell pooled). Under
  `--async-update` the epochs alternate (a long update is followed by a 1-epoch one, see below), so the iteration
  times alternate too. The median then flatters the async configurations, and the time-weighted figure is the
  honest whole-window number.
- **wait s** is how long the main thread waited for the learner after its rollout.
- **overlap s** is how long the update ran during the next rollout (equal to update s when it was fully hidden).
- **env rows/s** is learner rows per second of rollout, policy forwards included.

### 3a. Under `target_kl` 0.02 (the recipe as is), 3 runs per cell

| config | N / shards | trainer SPS, median of 3 (range) | time-weighted SPS | rollout s | update s | epochs median / mean | SPS, update <= 3 epochs (n) | SPS at 4 epochs (n) | SPS at 8 epochs (n) | wait s | overlap s | env rows/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ppo.py` async (today) | 32 / - | 418 (401-477) | 380 | 9.25 | 4.17 | 2.5 / 3.78 | 496 (20) | 382 (1) | 250 (7) | 0.00 | - | 443 |
| lockstep all-on | 512 / 1 | 582 (569-584) | 514 | 7.04 | 6.06 | 4.0 / 4.47 | 681 (17) | 576 (3) | 374 (9) | 0.00 | - | 582 |
| ragged all-on, sync | 512 / 4 | 425 (412-471) | 440 | 2.40 | 8.37 | 7.0 / 6.27 | 819 (1) | 688 (6) | 338 (14) | - | - | **1,910** |
| **ragged all-on, `--async-update`** | 512 / 2 | **746** (626-938) | **570** | 6.03 | 5.61 | 3.0 / 4.27 | 978 (17) | 661 (2) | 361 (11) | 0.00 | 5.61 | 763 |
| **ragged all-on, `--async-update`** | 512 / 4 | 542 (453-640) | 529 | 5.75 | 8.47 | 5.0 / 4.88 | **1,021** (12) | 644 (2) | 356 (11) | 2.38 | 5.75 | 793 |

The references reproduce section 2:
- lockstep 512/1: 582 against 574;
- synchronous ragged 512/4: 425 against 429;
- `ppo.py`: 418 against 350. Its epochs happened to climb more slowly this time (median 2.5 against 4.0). That is the
  epoch confound again, and it is why 3b runs with a fixed number of epochs.

### 3b. Matched epochs: `--fixed-epochs 3` (no `target_kl`), 2 runs per cell

Three epochs is the nearest whole number to the coach L4 steady state (2.5 epochs). Repeats 1 and 2 ran in the same
window as 3a.

| config | N / shards | trainer SPS, median of 2 (range) | time-weighted SPS | rollout s | update s | wait s | overlap s | env rows/s | time-weighted vs `ppo.py` |
|---|---|---|---|---|---|---|---|---|---|
| `ppo.py` async (today) | 32 / - | 406 (390-422) | 390 | 9.73 | 5.20 | 0.00 | - | 421 | 1.00x |
| lockstep all-on | 512 / 1 | 564 (556-570) | 575 | 7.22 | 4.76 | 0.00 | - | 567 | 1.47x |
| ragged all-on, sync | 512 / 4 | 723 (698-748) | 723 | 2.23 | 3.84 | - | - | **2,056** | 1.85x |
| ragged all-on, `--async-update` | 512 / 2 | 806 (702-910) | 802 | 5.51 | 4.79 | 0.00 | 4.79 | 829 | 2.06x |
| **ragged all-on, `--async-update`** | **512 / 4** | **843** (757-929) | **823** | 4.68 | 5.24 | 0.26 | 4.68 | 981 | **2.11x** |

Repeat 3 is not in the table:
- It first ran in a disturbed window (another user application used about 190% CPU), so it was discarded.
- It then ran again, once the machine was quiet, but in a noisier window than repeats 1-2. Its interleaved results:
  ragged async 512/4 841, 512/2 828, ragged sync 611, lockstep 508. The `ppo.py` rerun (219) was disturbed again.
- The ordering is the same as in the table.

### What the numbers say

- **At matched epochs, ragged `--async-update` is the fastest configuration measured on this Mac.**
  - 512/4 at 3 epochs: 823 time-weighted SPS, which is **2.11x** today's `ppo.py` (390), **1.43x** the lockstep
    512/1 reference (575) and **1.14x** synchronous ragged (723).
  - Under `target_kl`, the same ordering holds in the low-epoch bucket: 978-1,021 SPS against 681 for lockstep and
    496 for `ppo.py`.
  - Over the whole `target_kl` window, ragged async beats lockstep by much less: 529-570 time-weighted against 514.
    Its run-to-run spread is large (626-938 for 512/2).
- **The overlap works, but on MPS contention eats most of it.**
  - The update runs fully during the next rollout: overlap s equals update s at 512/2, and covers 68-88% of it at
    512/4. Every run had `recompute_max` <= 1.9e-6 and 0 kernel fallbacks, and the pairsafe and stacked paths ran in
    every shard.
  - The rollout itself gets **2.1x slower** while the learner works: 512/4 at 3 epochs, 2.23 s to 4.68 s per
    rollout, i.e. 2,056 to 981 env rows/s. Almost all of that is the policy forward:
    - 6 ms per tick synchronous, 19 ms per tick with the learner busy (27 ms at 2 shards).
    - Per rollout, 0.90 s of policy time against 2.75 s.
    - The rest of the rollout (waiting for the shards and the scheduler) grows only from 1.33 s to 1.93 s.
  - The rollout's MPS forwards queue behind the learner's kernels on the same GPU. The learner thread's Python loop
    also competes with the main thread for the GIL. The update slows as well, from 3.84 s to 5.24 s at 3 epochs.
  - So an iteration costs max(rollout, update) plus the wait, about 5 s, instead of rollout + update, about 6.1 s.
    That is the 1.14x over synchronous ragged.
- **The learner is the bound again.**
  - At 512/4 and 3 epochs the main thread waits 0.26 s per iteration, and the contended update (5.2 s per 4096 rows,
    about 790 SPS) is the cap. 2 shards are rollout-bound (wait 0, update fully hidden) and end up at about the same
    speed.
  - At 8 epochs every configuration is learner-bound, as in section 2. Ragged async (356-361) is no faster than
    lockstep (374), because the contended 8-epoch update takes 12.5-13 s against 10.5-11 s synchronous.
  - Section 2 estimated about 1.0k SPS for an overlapped ragged update at 2.5 epochs. The measured 3-epoch figure
    (823-843) is consistent with that once the measured contention is included.
- **The epoch confound is explained.**
  - Section 2's hypothesis holds: with policy lag 1, ragged stops earlier under `target_kl`, at a mean of 4.3-4.9
    epochs against 6.3 synchronous, close to lockstep's 4.5.
  - The epochs alternate. After a long update, the next update's data is far from the current policy, so its
    approx_kl crosses 0.02 after 1 epoch. 15 of 66 ragged-async updates stopped after 1 epoch; synchronous ragged
    never did (its minimum was 3).
  - So the section 2 comparison "ragged 0.6-0.8x lockstep" was mostly epochs: at 3 fixed epochs synchronous ragged
    is already 1.26x lockstep (723 against 575).
- **Next levers (not built, not measured):**
  - run the rollout's policy forwards on the CPU while the learner has MPS, or run the learner in a separate process
    (no shared GIL, no shared MPS queue);
  - on CUDA, the learner's own stream (already used) should keep the rollout's forwards from waiting behind the
    update, but that has not been measured.

### 3c. Without `--mps` (CPU learner and CPU policy forwards), 1 run per cell

| config | N / shards | trainer SPS | time-weighted SPS | rollout s | update s | epochs median / mean | SPS at 8 epochs (n) | wait s | env rows/s |
|---|---|---|---|---|---|---|---|---|---|
| ragged all-on, `--async-update`, CPU | 512 / 2 | 64 | 80 | 8.34 | 71.6 | 6.0 / 5.09 | 52 (4) | 63.1 | 552 |
| ragged all-on, `--async-update`, CPU | 512 / 4 | 77 | 75 | 8.77 | 58.9 | 4.0 / 4.82 | 48 (4) | 49.8 | 524 |

- **Not viable.** The 4-thread CPU update takes about 85 s for 8 epochs against about 12.5 s on MPS (about 7x), so
  these runs train at about 0.2x `ppo.py`.
- Only 1 run per cell (about 12 minutes each) instead of 3. The gap to MPS (about 7x) is far outside run-to-run noise
  (at most 1.5x in 3a), so more repeats would not change the conclusion.
- `--mps` stays in the recipe.

Rerun (about 2 h on this Mac; logs, JSONL and the per-run JSON are in the session scratchpad,
`ragged_async/bench`, not in the repo):

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
B="python tools/batched/bench_combined.py --repeats 3 --iterations 12 --warmup 2 --interleave --load-limit 2.5"
$B --cells async:32:1 lockstep:512:1 ragged:512:4 ragged_async:512:2 ragged_async:512:4 --out A_targetkl.jsonl
$B --fixed-epochs 3 --cells async:32:1 lockstep:512:1 ragged:512:4 ragged_async:512:2 ragged_async:512:4 \
   --out B_fixed3.jsonl
$B --repeats 1 --cells ragged_async_cpu:512:2 ragged_async_cpu:512:4 --out C_cpu.jsonl
python tools/batched/bench_combined.py --summarize A_targetkl.jsonl     # likewise B_fixed3.jsonl, C_cpu.jsonl
```

## 4. First L4 measurement (Modal, 2026-12-12)

One Modal container: NVIDIA L4, `cpu=16` (16 physical cores, 32 hardware threads), 32 GiB, torch 2.5.1+cu121,
Python 3.11. Run with `POLYAI_MODAL_GPU=L4 SNAPSHOT=git bash cluster/modal/run.sh l4bench --minutes 40`
(`cluster/modal/train_app.py::batched_bench`): first the CPU-exact gates of `test_batched_combined.py` and
`test_ragged_async.py` (with `CUDA_VISIBLE_DEVICES=""`), then `bench_combined.py --device cuda`, coach-v1 recipe,
**1 run per cell, 2 warm-up + 6 measured iterations**. Diagnostic, not canonical; short windows. Raw data:
`l4/results_20261212.jsonl`, `l4/gates_20261212.log`. Cost about $1.09 (0.57 h of container time plus the image build).

### Speed

| config | N / shards | SPS under `target_kl` (time-weighted) | SPS at fixed 3 epochs | rollout s | update s | env rows/s | vs ppo.py |
|---|---|---|---|---|---|---|---|
| ppo.py async | 32 / - | 244 (246) | 228 | 16.8 | 1.29 | 244 | 1.00x |
| lockstep all-on | 512 / 1 | 142 (139) | 146 | 28.9 | 2.17 | 142 | 0.6x |
| ragged all-on | 512 / 8 | 604 (633) | 808 | 4.3 | 2.79 | 1,062 | 2.5-3.5x |
| ragged all-on + `--async-update` | 512 / 4 | 592 (592) | 590 | 7.1 | 0.56 | 636 | 2.4-2.6x |
| **ragged all-on + `--async-update`** | **512 / 8** | **934 (945)** | **950** | 4.4 | 1.61 | 1,052 | **3.8-4.2x** |

- **The ppo.py baseline reproduces production.** 244 SPS here against the 233 median of the coach L4 runs.
- **Best configuration: ragged all-on with `--async-update`, 512 slots on 8 shards, about 940 SPS.** That is 3.8x
  today's ppo.py under the real recipe and 4.2x at 3 epochs. The update is fully hidden (wait 0, overlap = update s).
  The run is bound by the env side, which reaches about 1,050 rows/s.
- **Below the projection of 1.5-2.3k (section 2).** The learner behaves as projected: 1.2-1.6 s per update, about
  3k rows/s, hidden behind the rollout. The env side came in at about 1.05k rows/s instead of 2.3k, about 130 rows/s
  per shard against about 490 on the Mac.
- **Lockstep 512/1 is slower than ppo.py on Linux.** One process collects about 142 rows/s here, against 574 on the
  Mac. Use ragged with shards on the L4.
- **8-epoch updates no longer cost much.** Synchronous ragged at 8/8 still did 593 SPS. With the overlap, the
  learner stays hidden at 4-5 epochs.

### Gates on Linux: 16 passed, 9 failed

- **The run-time exactness selftests of two fast opponent paths fail on Linux CPU BLAS**, so those paths refuse to
  run and fall back to the exact per-game code, as designed:
  - `snapshot_exact` (stacked snapshot opponent): `selftest_fail=1`, `snapshot_stacked.decisions=0` in every
    league run;
  - the champion's trunk GEMM (`gemm_selftest=False`). The champion's pairsafe batching itself still ran
    (`champion_fast.selftest=True`, `stacked_heads > 0`).
- **8 of the failures** are the tests that assert the stacked snapshot path actually ran: CombinedL3 league 1 and 2
  shards, CombinedRaggedT3 league 1 and 2, CombinedLockstepT1 league-snapshot 1 and 2, RaggedAsyncGate all-on league
  1 and 2. Correctness is kept by the fallback, but the speed of those paths is lost on Linux, which is part of the
  env-side shortfall above.
- **The 9th** (CombinedL3 champion_shm, 1 shard) is a JVM launch race: with many JVMs starting at once in a
  container, a `/tmp/hsperfdata` lock warning reaches stdout, where py4j reads the gateway port. It is not a batched
  failure. `batched_bench` now sets `POLYVISION_JVM_OPTS=-XX:-UsePerfData` (the same race could hit any Linux run
  that starts many envs at once).
- **Passed (16)** include the champion configurations of L3 (2 shards), T3 and T1, and the ragged `--async-update`
  gates (threaded == serial on 1 and 2 shards, all-on champion, STOP + resume, SIGTERM). Exactness held wherever
  the fast paths ran.

**Update (CHANGELOG 145, linux-exact-opponents.md):** the stacked snapshot is now exact on Linux (the stem goes to
oneDNN at batch 1; each conv picks its own exact batching). On a Modal CPU container all 25 gates of these two
files pass. The champion trunk GEMM still falls back: no larger GEMM reproduces OpenBLAS's small-matrix kernel.
The L4 speed above was measured before 145.

### Next levers on the L4

1. **Make the stacked snapshot and champion GEMM paths exact on Linux** (snapshot: done in 145; champion: not
   possible bit for bit, see linux-exact-opponents.md). For example, compute them with the same
   kernel as the per-game reference, or use a selftest-compatible formulation for OpenBLAS/oneDNN. Then they run
   instead of falling back.
2. **Profile one shard on Linux**: 130 against 490 rows/s per shard is more than the vCPU-speed factor explains.
3. **More shards.** 8 of 16 cores were used for shards. Try 12-14.

## 5. L4 benchmark of the five ideas (Modal, 2026-12-13)

Branch `feat/batched-alphastar-ideas` (ideas 1, 2 and 5 merged in 14b9c1ea; benchmark tooling CHANGELOG 149), run
with `POLYAI_MODAL_GPU=L4 SNAPSHOT=git bash cluster/modal/run.sh l4bench --no-tests --cells ...`. Coach-v1 recipe of
`bench_combined.py` (league snapshot, champion and rush opponents), all-on (`--kernels all=vec --champion-batch
pairsafe --snapshot-batch stacked --snapshot-pool`, `POLYVISION_FAST_ENCODER_EXTRA=1`), ragged scheduler,
`--async-update`, `--rows-per-rollout 4096`, CUDA learner. **1 run per cell, 2 warm-up + 6 measured iterations**
(5 for 1024 slots, whose rollouts overshoot to about 5,000 rows). `:3` / `:8` = fixed epochs without `target_kl`;
`kl` = the recipe's `target_kl` 0.02, whose epochs climb from 1-2 to 7-8 inside the window. SPS = median trainer
SPS of the measured iterations. **Diagnostic, short windows, not canonical.**

Six calls, all on one L4: a2, b, c, e, f on `cpu=16` (nproc 16, 32 GiB), d on `POLYAI_MODAL_CPU=32` (nproc 32,
64 GiB). Raw data: `l4/results_ideas_{a,b,c,d32,e_wide,f}_20261213.jsonl` (a = call a2; call a died in its first cell
on the hsperfdata race, fixed in de68bab4). **Noise:** the same cell in different calls differs by 2-5% (512/8 at 3
epochs: 969, 987, 990, 1006; 504/14: 1188, 1228; 512/16: 1300, 1274; 1024/32: 1689, 1606). Treat differences
under about 5% as noise.

### Results (SPS; `cpu=16` unless marked)

| idea | cell (slots / shards) | 3 epochs | `target_kl` | 8 epochs | rollout s (3 ep) | env rows/s (3 ep) | vs baseline (3 ep) |
|---|---|---|---|---|---|---|---|
| section 4 (before 145) | 512 / 8 | 950 | 934 | - | 4.4 | 1,052 | - |
| **baseline (2 on)** | 512 / 8 | **988** (969-1006, 4 runs) | 1003 | 997 | 4.1-4.3 | 1,080-1,125 | 1.00x |
| 2 off (`_wide`, A/B) | 512 / 8 | 924 (931, 916) | - | - | 4.5 | 1,005-1,032 | 0.93x |
| 2 off (`_wide`, A/B) | 1024 / 32 | 1626 (exact 1606, same call) | - | - | 2.6 | 1,963 | - |
| 3: shards | 504 / 12 | 1206 | - | - | 3.35 | 1,368 | 1.22x |
| 3 | 504 / 14 | 1208 (1188, 1228) | 1234 | 1192 | 3.3 | 1,370-1,405 | 1.22x |
| 3 | 512 / 16 | 1287 (1300, 1274) | 1291 | 1200 | 3.1 | 1,476-1,505 | 1.30x |
| 3 | 504 / 24 | 1326 | - | - | 2.96 | 1,546 | 1.34x |
| 3 | 512 / 32 | 1481 | 1444 | - | 2.62 | 1,746 | 1.50x |
| 3 | 1024 / 16 | 1420 | - | - | 3.0 | 1,691 | 1.44x |
| **3** | **1024 / 32** | **1648 (1689, 1606)** | **1562** | 1465, 1474 | 2.5 | 1,976-2,016 | **1.67x** |
| 3, `cpu=32` | 512 / 32 | 1502 | - | - | 2.58 | 1,769 | 1.52x |
| 3, `cpu=32` | 1024 / 32 | 1608 | - | - | 2.58 | 1,958 | 1.63x |
| 3, `cpu=32` | 1008 / 56 | 1700 | - | - | 2.38 | 2,066 | 1.72x |
| 3, `cpu=32` | 1024 / 64 | 1655 | 1684 | - | 2.43 | 2,023 | 1.68x |
| 1: `--ragged-pipeline 2` | 512 / 8 | 971 | - | - | 4.2 | 1,095 | 0.98x |
| 1 | 504 / 14 | 1275 (`p2m2`: 1270) | - | - | 3.15 | 1,443-1,468 | +5% vs 504/14 |
| 1 | 512 / 16 | 1342 | - | - | 3.0 | 1,534 | +4% vs 512/16 |
| 1 | 1024 / 32 | 1643 (`cpu=32`: 1674) | - | - | 2.5 | 1,981-2,032 | 0 vs 1024/32 |
| 1: `--rollout-pin-memory` | 504 / 14 | 1247 (`_pin_bf16`: 1233) | - | - | 3.2 | 1,418-1,438 | +3% vs 504/14 |
| 1: pin | 512 / 16 | 1308 (`p2_pin`: 1326) | - | - | 3.0 | 1,518-1,542 | +2-3% vs 512/16 |
| 5: `--rollout-queue 4 --vtrace` | 504 / 14 | 1226 | 1232 | - | 3.3 | 1,396 | 0 vs 504/14 |
| 5 | 512 / 16 | 1269 | 1271 | - | 3.15 | 1,458 | 0 vs 512/16 |
| 5 | 1024 / 32 | 1691 | - | 1606 | 2.56 | 1,997 | 0 vs 1024/32 |
| all: `q4_vt_p2_pin` | 504 / 14 | 1258 | 1281 | - | 3.15 | 1,457 | +4% vs 504/14 |
| all | 512 / 16 | 1294 | 1272 | - | 3.1 | 1,479 | 0 vs 512/16 |
| all (`p2_pin` without 5: 1645) | 1024 / 32 | - | 1627 | - | 2.53 | 1,974 | `kl`: +4% vs 1024/32 |

`ppo.py` on the same container type: 244 SPS (section 4). The best cell, ragged all-on `--async-update` at
1024 slots / 32 shards on `cpu=16`, is about **6.4-6.9x `ppo.py`** (1.56-1.69k) and **1.7x section 4's 940**.

**Linux selftests (idea 2 proof, no gates run this time).** In every exact run the shards' counters show
`stacked_snapshot_decisions` of 9.4k-11.7k per cell and `snapshot_selftest_fail=0`; the `_wide` runs show 0
decisions and `snapshot_selftest_fail` = one per shard (8 or 32), the old fallback. The champion's pairsafe batching
ran everywhere (19k-23k `champion_states` per cell); its trunk GEMM stays off on Linux by design
(`champion_gemm_states=0`, `gemm_selftest=False` on every shard; linux-exact-opponents.md). `kernel_fallbacks=0`
everywhere.

### What each idea bought

1. **Pipelined inference (I1): 0-5%, at the edge of noise.** +4-5% at 14-16 shards, nothing at 8 shards
   (shard-bound) and nothing at 1024 / 32. Pinned memory adds 2-3% at most; `--rollout-autocast bf16` adds
   nothing over pin (and is not exact). The policy forward costs about 0.8-1.3 s per iteration whatever the flags,
   and it is not the critical path. Not worth turning on for speed alone.
2. **Exact stacked snapshot opponents on Linux (I2): +8% while shard-bound.** The interleaved A/B in call e gives
   998 against 924 SPS at 512 / 8 (rollout 4.1 against 4.5 s), matching section 4's 950 → 988. At 1024 / 32 it
   is 1606 against 1626: there the shards are no longer the bound. Always on with `--snapshot-batch stacked`.
3. **More shards and slots (I3): the big lever, 1.5-1.7x.** On the 16-core container 32 shards beat 16 and 24
   (oversubscribing the cores still helps, because each shard spends much of a collect waiting for actions), and
   1024 slots beat 512. **A 32-core container buys nothing**: the env side tops out at about 2.0k rows/s on both
   (1608-1700 SPS on `cpu=32` against 1606-1689 on `cpu=16`) at 1.56x the price. With the shards no longer the
   bound, the single trainer process (forwards, row assembly, unpickling the legal features from 32 pipes) is the
   likely ceiling; not profiled on Linux.
4. **8 epochs are free only while the update is shorter than the rollout (I4).** At 512 / 8 (update 3.1 s,
   rollout 4.2 s) and 504 / 14, 8 epochs cost nothing (997 vs 988; 1192 vs 1208). At 512 / 16 they cost 7% (the
   update shares the GPU with the forwards and the rollout grows from 3.1 to 3.35 s). At 1024 / 32 the update (3.4-
   3.5 s per ~5k rows) outlasts the rollout (2.6 s), the trainer waits 0.27-0.35 s per iteration and SPS drops 11%
   (1465-1474 vs 1648). The faster collection gets, the less room the hidden learner has.
5. **Decoupled learner, lag 4 with V-trace (I5): no speed change while the learner is hidden.** Lag reached 4 in
   every `_q4` run (logs: `lag=0..4`), and SPS matched plain async within noise at 14, 16 and 32 shards. In the
   one learner-bound cell (1024 / 32 at 8 epochs) it read 1606 against 1474, but that is the queue filling: lag hit
   4 at the end of the window and the last iteration waited 1.85 s. In steady state throughput is still the minimum
   of the collect rate and the learn rate (about 5k rows / 3.4 s ≈ 1.47k at 8 epochs). The queue absorbs jitter; it
   does not raise the learner's ceiling.
- **All together:** within noise of the best plain cell (1024 / 32: 1627-1645 under `target_kl` against 1562;
  the plain run reached median 7 epochs in its window against 5 for the combinations, so part of that gap is the
  epoch climb, not the flags).

### Cost

Seven `l4bench` calls (a failed, a2, b, c, d, e, f), about 0.8 h of container time by the functions' own
estimates (about $1.53) plus image builds. Modal Metered Cost went from about $25.72 to **$27.60**: about $1.88
for this section. Each call was bounded by `POLYAI_MODAL_BENCH_TIMEOUT_MIN` (35, 35, 25, 15, 18, 14 and 10 min).

### Caveats

- 1 run per cell, 6 (or 5) measured iterations, all inside the `target_kl` epoch climb; one container per call, so
  machine-to-machine variation is mixed into cross-call comparisons. Everything here is a diagnostic.
- 1024 slots change the rollout shape (about 4-5 rows per slot per rollout instead of 8-9, so GAE bootstraps
  more often and each update sees about 20% more rows). It is a training change, not only a speed change; 512 / 32
  (1481-1502 at 3 epochs, 1444 under `target_kl`) keeps today's shape.
- The `kl` column depends on how far each run's epochs climbed (median 1.5 at 512 / 8, 4.5-7 elsewhere); compare
  the fixed-epoch columns for speed.
- With `--rollout-queue` > 1, `bench_combined`'s one-line update shift is approximate (CHANGELOG 148); SPS and
  rollout s are unaffected.
- `policy_s` on the `[RAGGED]` line is cumulative; the "policy s / iteration" column (CHANGELOG 149) differences it.
  Section 4's "policy_s ~2.2-2.7 s" is a running total; the per-iteration value there was about 0.9-1.4 s.

## 6. Env parallelism re-tuned on an Intel Mac (2026-12-14, CHANGELOG 153)

Diagnostic, not canonical. Kevin's MacBook (Intel i9-9880H, 16 logical cores, Radeon Pro 5500M via MPS), not the M5
of sections 2-3. Learner and league snapshot from `coach_s11_1500k` (the worktree has no `runs/init/allfeat_1m`).
Ragged all-on `--async-update`, MPS learner, `--fixed-epochs 3`, every cell with `--adv-filter-quantile 0.75
--adv-filter-min 0.01 --learner-uploads` so that the run is rollout-bound (`wait_s` 0.0 everywhere). 1 warm-up + 3
measured iterations per run, 6 rounds (seeds 30710-30715) with the cell order rotated, 45 s cool-downs, load limit 4.5.
New in `bench_combined.py`: `cpu_speed_limit_before` / `_after` in every record (`pmset -g therm`) and the `_t<T>`
suffix (`--torch-threads T`).

| cell | runs | time-weighted SPS per run, median (range) | paired vs 512/4 t4, median (range) | rollout s | update s |
|---|---|---|---|---|---|
| 512 / 4, 4 threads | 6 | 317 (259-357) | 1 | 13.7 | 6.4 |
| 512 / 4, 2 threads | 6 | **352 (338-363)** | 1.10 (1.02-1.37) | 12.4 | 5.8 |
| 512 / 4, 6 threads | 6 | 355 (307-366) | 1.09 (0.99-1.40) | 12.3 | 5.9 |
| 512 / 8 | 6 | 361 (286-378) | 1.08 (0.85-1.46) | 12.0 | 7.0 |
| 512 / 8, 2 threads | 3 | 349 (336-350) | 1.05 (0.98-1.06) | 12.7 | 7.5 |
| 512 / 4, pipeline 2, min lanes 2 | 6 | 328 (311-354) | 1.06 (0.93-1.21) | 13.4 | 6.3 |
| 768 / 8 | 3 | 305 (299-320) | 1.06 (0.96-1.16) | 14.2 | 9.5 |

- The CPU speed limit was 75-100 at the start of every run and 22-31 at its end (8 shards: 22-25), so this machine
  trains thermally capped; more shards or threads add contention and heat rather than throughput.
- 8 shards shorten the rollout but lengthen the overlapped update and the policy forwards, and their runs are bimodal.
  768 slots lengthen the update. The pipeline is within noise, as in the README's M5 A/B.
- Recommendation for this Mac when rollout-bound: 512 / 4 with `--torch-threads 2` (highest pooled time-weighted SPS,
  352; tightest spread). 6 threads also beat 4, so part of the gain may be the baseline cell's noise. Details:
  `ataraxos-speedups.md` section 4.

## Changelog note (for the integrator)

> Batched pipeline combined gates: every switch on together (`--kernels all=vec`, `--champion-batch pairsafe`,
> `--snapshot-batch stacked --snapshot-pool`, `POLYVISION_FAST_ENCODER_EXTRA=1`) is bitwise equal to the old path
> under lockstep (L3 league and champion_shm, T1 league-snapshot and champion, 1 and 2 shards) and ragged (T3 vs the
> reference lockstep, league and champion, 1 and 2 shards), and P7 80/80 for allfeat 1M and s11 1.5M. New opt-in
> test `tools/tests/test_batched_combined.py` (12 tests). The league T1 tests (here and M5h's) now run 20-turn games;
> with 4-turn games the snapshot was rejected as incompatible and never played. Tools: `opponents_parity --shards`,
> `ragged_invariance` opponent flags and `--lock-plain`, `bench_vecenv --snapshot-pool`, new `bench_combined.py`.
> Diagnostic Mac benchmark (3 repeats x 12 iterations): the recommended lockstep all-on configuration (N=512, 1
> shard) trained at 1.64x today's ppo.py over the whole window, 1.43x at <= 3 epochs and 1.27x at 8 epochs.
> No change to the environment, observation, action space, reward or network; no contract bump.

## Incomplete

- **Ragged's overlapped update is benchmarked only on the Mac (section 3), with a thread learner sharing MPS with the
  rollout.** A learner process, CPU policy forwards beside an MPS learner, and CUDA's learner stream are not measured.
  Ragged training is still not A/B-checked against lockstep (M3-AB).
- **L4 measured twice (sections 4 and 5), 1 run per cell, short windows.** About 940 SPS (3.8x ppo.py) with ragged +
  async on 8 shards before 145; about 1.56-1.69k (6.4-6.9x) at 1024 slots / 32 shards after it (section 5). The
  champion trunk GEMM still falls back on Linux by design. A Linux profile of the trainer process (the likely bound
  at 32 shards) and a steady-state window (more than 100 iterations) are not measured.
- **Ragged vs lockstep was confounded by epochs.** Settled in section 3. Synchronous ragged ran about 6 epochs
  per update under `target_kl` because its data is on-policy; with `--async-update` it runs 4.3-4.9, close to
  lockstep's 4.5. At a fixed 3 epochs every ragged configuration is faster than lockstep.
- **Short windows.** 14 iterations per run, all inside the warm-start epoch climb. A steady-state measurement (more than
  100 iterations, epochs settled around 2.5) would replace the "<= 3 epochs" stand-in.
- **Shard scaling** is measured only up to 4 shards, on 4 performance and 6 efficiency cores.
- **League game counts in T3 are small** (8-10 games per run at 8 slots); the L3 and T1 league runs carry most of the
  league evidence.
- **T1 never has pairsafe and stacked active together.** A T1 with the snapshot league plus the scripted champion
  (`POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB=0.5`, `..._SCRIPTED=champion_polybots`), and one with the coach league as
  is, both diverge from the first rollout **already on the plain path** (`ppo_batched.py` with legacy kernels and
  exact opponents; first difference in iteration 0's losses and legal-width scalars). So this is a pre-existing
  trainer-level gap in the league-with-scripted-opponents setting, not an all-on effect, and it was not
  investigated further here. The L3 league runs (coach mix, both paths active, env level) are the evidence for the
  two together.
- Not gated together: `--champion-batch batched` and `--snapshot-batch grouped` (not exact by design), and
  `--ragged-update-rows` / `--ragged-minibatch fixed` with all-on (only the default update shapes ran).
