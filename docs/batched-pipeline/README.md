# Batched training pipeline: overview

This is the entry point for reviewing `feat/batched-pipeline`. It explains what the pipeline is, how the pieces fit,
every flag and its default, what is proven equal to the old path and by which gate, how to run the gates, what is
done and what is open. The milestone documents listed at the end hold the details and the evidence.

## What it is

Coach-v1 training (Phase 2 combat on the Rust polybots engine, `engine_fast`) used to run one Python env per game
in AsyncVectorEnv workers. Each env encoded its own observation (translate + `polybots_extra` + the wrapper
encoder), and the opponents (the numpy champion, league snapshots) decided one state at a time. The env side was
the bottleneck.

The batched pipeline plays many games as **slots** of one `engine_fast.Batch` per process (a **shard**), and
computes the observation for every waiting slot at once with array **kernels**. It is a new, opt-in trainer:

    python py_rl/cleanrl/cleanrl/ppo_batched.py [batched flags] [every ppo.py flag]

The rule for the whole branch: **nothing changes unless you opt in, and nothing a checkpoint sees changes at
all.** Every default path is bitwise the old path. Every opt-in path that claims exactness is gated bitwise against
the old one. There is no contract version bump, because the observation, legal rows, features, action ids and
sidecar strings are unchanged. Phase 1 is untouched; every new path is combat-only (`POLYVISION_COMBAT_MODE=1`,
`POLYVISION_ENGINE=polybots`).

## Architecture

```
ppo_batched.py ──► ppo.py (lockstep, --env-backend batched)    or    ppo_ragged.py (--scheduler ragged)
                        │                                              │
                 batched/vector_env.py                           batched/scheduler.py
                 (LockstepScheduler)                             (RaggedScheduler / ShardedRaggedScheduler)
                        │                                              │
                        └──────────────► shard(s): batched/slot_machine.py ◄──┘
                                          │  one engine_fast.Batch, G slots
                                          │  per-slot SlotEnv = the legacy env's step, as a generator
                                          ├─ observe requests ──► batched/wiring.py ObservePipeline
                                          │                        └─ kernels/ (vec, per-slot legacy fallback)
                                          │                        └─ MemoryBank (pbx memory, one per shard)
                                          └─ decide requests ──► batched/opponents/ (champion, league snapshots)
```

**Slot machine** (`pol_env/Tribes/py/batched/slot_machine.py`, M2). Each slot runs the legacy env's own reset and
step code, rewritten as generators. Where the legacy code would call the engine, ask an opponent or encode an
observation, the generator yields a request instead. `SlotMachine.run` collects the requests of all slots, plays
every engine move in one `EngineBatch.step`, answers opponent decisions in batches, and answers observations through
the pipeline. The oracle code it reuses is pinned by source hashes (`ORACLE_SOURCE_SHA256`,
`POLICY_SEAT_MOVE_SHA256`), so a silent edit to the legacy env fails the tests. Each slot keeps the legacy env's
random streams (`rng.py`, `--rng legacy`), so a slot is the legacy env, step for step. `--shards S` runs S slot
machines in worker processes (`shards.py`), with observations in shared memory.

**Kernel contract** (`kernels/__init__.py`, M0b). The observation is split into 12 encode components: `catalog`
(the legal list and its order), `base_obs`, `legal_features` (47 + 4 columns), eight `pbx.*` groups (units, cities,
actions, terrain, territory, opponent, threat, memory) and `privileged`. Each component has a `legacy` kernel (the
old per-slot code) and may have a `vec` kernel. A vec kernel gets the selected slots and returns its output plus an
`ok` mask. **Every slot whose `ok` is false is recomputed by the legacy kernel**, so a vec kernel may refuse any case
it does not reproduce exactly (for example more than 9 own cities, or the village rules being able to act). Fallbacks
are counted per component; the gates require 0 fallbacks on coach v1 (the plan allows at most 0.1%).

**Wiring** (`batched/wiring.py`, wave 3 and H1). `--kernels` chooses legacy or vec per component. With any vec
component, each shard owns one `ObservePipeline`. Per tick it fetches the engine state once, groups the waiting
slots by encoder settings, runs catalog, base_obs, legal features, the pbx groups and privileged through
`KernelSet.run`, and rebuilds exactly what the legacy `_observe` would have left: the `Encoded` arrays, the wrapper
fields, the privileged vector. `AutoLegacy` (`kernels/legacy.py`) makes the legacy fallback independent of import
order. The learner still runs translate per slot, because its step and reward read the translated dicts; league
snapshot seats skip translate when every component is vec (lazy translate).

**Memory bank** (`kernels/pbx/memory_bank.py`, M5g). Four pbx groups carry state across turns (memory, and the
stateful parts of terrain, territory, opponent). The bank holds that state for every slot as arrays, in rows
(role, slot): role 0 is the learner, role 1 a league snapshot seat. A row resets exactly when the legacy memory dict
would be replaced. A fallback slot exports its row, runs the legacy code and imports the result, so the bank and the
legacy memory never diverge.

**Schedulers** (`batched/scheduler.py`). *Lockstep* (default, M2): all N slots act together, as AsyncVectorEnv does,
so ppo.py's own training loop runs unchanged over the batched vector env. *Ragged* (M3, H3): every tick each slot
plays one engine decision, whoever is to move. Learner rows open and close per slot, learner actions are sampled by
Gumbel-max from a counter-based Philox stream keyed by (slot, episode, decision) (`CounterRng`), so the result does
not depend on scheduling. Ragged runs its own loop (`ppo_ragged.py`) with the same `run_ppo_update`.

**CSR rollout store** (`py_rl/cleanrl/cleanrl/rollout_store.py`, M3). Ragged rows store legal actions as CSR
(offsets, global ids, feature rows) instead of `[T, N, 512, 161]` padded tensors. The update densifies on the
device only the rows of the current minibatch or forward group, at the width the padded path would trim to.
Advantages come from `gae.compute_gae_ragged` (per-slot segments, gamma per turn).

**Opponents** (`batched/opponents/`, M2, M5h). The champion decides in batches through `champion_slots.py`;
`pairsafe` is bitwise equal to the per-state champion, using `champion_fast.py` (one GEMM per conv over blocks of
states, each piece selftested at start). League snapshots go through `snapshot_pool.py`; `stacked` runs one batched
forward per snapshot per round that is bitwise equal to batch 1 (`snapshot_exact.py`: im2col by copies and one
addmm per conv, the scorer in blocks of the legacy 512 width), with a per-model selftest and live verification of
the first decisions, falling back to batch 1 if either fails.

**Trainer pieces from M0a.** The PPO update moved out of `ppo.py` into `ppo_update.run_ppo_update` (unchanged
arithmetic; T0-extract proves it). `vector_env_factory.register_backend` lets backends plug in without editing
ppo.py. `precision.no_tf32()` is the thread-safe TF32 guard.

## Flags and defaults

`ppo_batched.py` flags (all optional; `--batched-help` prints them):

| flag | default | meaning |
|---|---|---|
| `--slots G` | `--num-envs` | slots; must equal `--num-envs` under lockstep |
| `--shards S` | 1 | shard processes; G must divide by S |
| `--scheduler` | `lockstep` | `lockstep` (ppo.py's loop) or `ragged` (`ppo_ragged.py`) |
| `--rng` | `legacy` (lockstep), `counter` (ragged) | per-slot legacy streams, or the counter sampler |
| `--kernels` | `all=legacy` | per-component kernel choice, e.g. `all=vec`, `all=legacy,pbx.threat=vec` (env `POLYVISION_BATCHED_KERNELS`) |
| `--champion-batch` | `exact` | `exact`, `pairsafe` (bitwise, faster), `batched` (not bitwise) |
| `--snapshot-batch` | `batch1` | `batch1`, `stacked` (bitwise, faster), `grouped` (not bitwise) |
| `--snapshot-pool` | off | one model per league snapshot shared by every slot |
| `--engine-workers W` | 1 | engine_fast worker threads per shard |
| `--rows-per-rollout B` | num_envs x num_steps | ragged: learner rows per rollout before the drain |
| `--per-row-forward` | off | ragged: batch-1 forwards (batch-invariant logits; parity runs only, slow) |
| `--ragged-minibatch` | `ceil` | ragged: `ceil` or `fixed` (constant minibatch shapes) |
| `--ragged-update-rows N` | 0 (off) | ragged: pad each update to N rows with masked rows; -1 = rows_per_rollout + slots |
| `--ragged-observe-min F` | 0 | ragged: hold observe requests until a fraction F of the shard waits (not gated) |
| `--ragged-pipeline K` | 1 (off) | ragged: each shard runs its slots as K lanes and keeps stepping some lanes while the trainer runs the forward for others (pipelined inference, CHANGELOG 144); K > 1 with `--shards 1` runs one shard process |
| `--ragged-pipeline-min-lanes M` | 1 | with `--ragged-pipeline`: a forward waits until M lanes have reported (or nothing else is stepping), so forwards stay as large as without the pipeline |
| `--rollout-pin-memory` | off | ragged, CUDA only: rollout forward inputs through reused pinned host buffers, `non_blocking` uploads (exact; ignored on CPU / MPS) |
| `--learner-uploads` | off | ragged `--async-update`: the main thread only gathers the update inputs on the host; the learner job uploads them (exact; CHANGELOG 152, [ataraxos-speedups.md](ataraxos-speedups.md) section 3) |
| `--rollout-autocast bf16` | off | ragged: rollout forward under bf16 autocast. **Not exact**: refused unless `--old-logprob-recompute-tol` >= 0.15 (measured drift: "Pipelined inference" below); the PPO ratio uses the learner's fp32 recompute as the old logprobs, and a recompute difference over tol warns (stops the run only over 10 x tol) |
| `--rollout-queue Q` | 1 | ragged `--async-update`: rollouts the collector may run ahead of the learner; lag fixed at Q (+ K - 1) by the schedule (CHANGELOG 146) |
| `--actor-param-refresh-updates K` | 1 | ragged `--async-update`: refresh the acting parameters every K updates; policy lag <= Q + K - 1 |
| `--actor-param-refresh-seconds T` | off | ragged `--async-update`: refresh to the newest finished update every T s at rollout boundaries (not reproducible) |
| `--vtrace` | off | ragged: V-trace advantages and value targets instead of GAE (`--vtrace-rho-bar 1`, `--vtrace-c-bar 1`, `--vtrace-ratio target`) |
| `--shaping-scale-schedule "F:S,..."` | off | ragged: piecewise-linear shaping scale in the fraction of `--total-timesteps` (e.g. `0:1.0,0.6:1.0,1.0:0.0`), set on every slot of every shard at each rollout boundary; outcome terms unscaled; `charts/shaping_scale`, sidecar `training_shaping_scale_schedule`, continued on `--resume` (CHANGELOG 159, docs/levers/rewards-shaping.md) |

Other switches:

| variable / flag | default | meaning |
|---|---|---|
| `ppo.py --env-backend` | `async` | `async`, `multigame` (M1, with `--games-per-worker M`), `batched` (M2; use `ppo_batched.py`) |
| `ppo.py --async-update` | off | overlap the update of rollout k with the collection of rollout k+1 (policy lag 1); lockstep (ppo.py's own) and ragged (`ppo_ragged.py`, CHANGELOG 141) |
| `POLYVISION_RAGGED_ASYNC_SERIAL` | 0 | 1: ragged `--async-update` runs its lag-1 schedule with the update inline (the gate's reference) |
| `POLYVISION_RAGGED_SHARD_BARRIER` | 0 | 1: sharded ragged serves shards in shard order each step (reproducible; gates only) |
| `ppo.py --old-logprob-recompute-mode` | `legacy` | `grouped` recomputes in the rollout's own shapes (M0a); `--old-logprob-recompute-tol`, `--recompute-sample-every` |
| `POLYVISION_FAST_ENCODER_EXTRA` | 0 | 1: the fast encoder also encodes the coach-v1 interface (M5a) |
| `POLYVISION_BATCHED_LAZY_TRANSLATE` | 1 | 0: snapshot seats translate even when every component is vec |
| `POLYVISION_BATCHED_CHAMPION_STACKED` / `_GEMM` / `_SHARE_NAMES` | 1 | 0 turns off one `pairsafe` speedup (A/B only) |
| `POLYVISION_BATCHED_SNAPSHOT_CONV_MODES` | `wide,stacked,state_gemm,state_module` | `stacked` snapshot: per-conv batching candidates, the first exact one per conv is used ([linux-exact-opponents.md](linux-exact-opponents.md), CHANGELOG 145); `wide` alone = before 145 |
| `tools/run_core_ci_checks.py --skip-java-build` | off | run CI checks without recompiling `pol_env/Tribes/out` |

## Parity guarantees and the gates that prove them

| guarantee | gate | where |
|---|---|---|
| ppo.py with default flags trains bitwise as before the extraction | T0-extract (`tools/batched/train_equivalence.py` at `c200dd6c` vs the branch) | m0a.md |
| `multigame` backend: env outputs and training bitwise equal to async | P1, T0 | m1.md |
| Slot machine env outputs equal the legacy envs' (obs, rewards, flags, whole info dict, no global RNG leak) | L1 (replay of recorded legacy episodes), L3 (`vecenv_parity.py`, 1 and 2 shards) | m2.md, wiring.md |
| Batched lockstep trainer bitwise equal to ppo.py (checkpoints, Adam state, RNG states, sidecar, every scalar) | T0 (sync), T1 (async, 2 shards, champion pairsafe), with legacy and with `all=vec` | `tools/tests/test_train_equivalence_batched.py` |
| Each vec kernel bitwise equal to its legacy code | L2 golden traces + fuzz (1M decisions for legal features and threat; 500k for memory) | m5b-m5g docs |
| Per-slot fallback is exact | forced-fallback L3 (`forced_fallback.py`: vec refuses half or all slots) | wiring.md |
| Evaluator path equal with all kernels vec | P7 DEV episodes (`eval_slots.py`, 80/80 rows, allfeat 1M and s11 1.5M; diagnostic seeds) | wiring.md |
| Ragged rows equal lockstep rows per slot | T3 (`ragged_invariance.py`; 1 and 2 shards; legacy and vec) | m3.md |
| CSR update equals the padded update | P8 (`test_ragged_update.py`), GAE and store tests | m3.md |
| Decoupled `--rollout-queue` / `--actor-param-refresh-updates` / `--vtrace` | Q = K = 1 spelled out equals today's serial reference bitwise; Q = 2, K = 2 (8 rollouts, deferred checkpoints from learner snapshots) and Q = 3 + V-trace all-on 2 shards: threaded equals serial bitwise; acting copies checked against the learner's live parameters by digest (`POLYVISION_RAGGED_PARAM_DIGEST=1`: Q = K = 1 acts with version it - 2, Q = 2 / K = 2 with `acting_version`, snapshot checkpoints hold their rollout's version, Q = 2 + `--actor-param-refresh-seconds` the version its lag names); on-policy V-trace equals the GAE returns bitwise, off-policy matches the paper's sum | `tools/tests/test_ragged_decoupled.py`, `tools/tests/test_vtrace.py` |
| Ragged `--async-update` (policy lag 1) equals its serial reference | threaded vs `POLYVISION_RAGGED_ASYNC_SERIAL=1`, bitwise (checkpoints, resume bundle, sidecar, scalars); 1 and 2 shards (2 shards under `POLYVISION_RAGGED_SHARD_BARRIER=1`: sharded runs are otherwise not reproducible); all-on with champion and league, 1 and 2 shards; STOP and SIGTERM checkpoints equal the reference's; every threaded update but the last overlaps the next collect. CPU only (CUDA grouped recompute flips TF32 flags process-wide, so threaded CUDA runs are not bitwise reproducible) | `tools/tests/test_ragged_async.py` |
| `--ragged-pipeline K` rows equal the unpipelined rows per slot | T3 with the pipeline (all-on league and champion, 1 shard x 2 lanes and 2 x 2; rush legacy 2 x 3; rush vec with `--ragged-observe-min 0.9` 1 x 3), each run checked to overlap (`overlapped_forwards > 0`); min lanes 3 checked to run fewer forwards per row; drain with held observe requests (fake games, no JVM); trainer bitwise: `--shards S --ragged-pipeline K` == `--shards S*K` under `POLYVISION_RAGGED_SHARD_BARRIER=1` (plain 1x2 vs 2, all-on champion 2x2 vs 4) | `tools/tests/test_ragged_pipeline.py`, "Pipelined inference" below |
| `stacked` / `pairsafe` equal batch 1 / exact | E1 (14,504 champion states), snapshot replay (4,212 decisions), L3, M5h T1 | m5h-opponents.md |
| Everything on together (all=vec, pairsafe, stacked + pool, FE=1) | L3 and T1 (1 and 2 shards), T3 ragged vs the reference lockstep (1 and 2 shards), P7 80/80 for both checkpoints; `test_batched_combined.py` | benchmark.md |

What is **not** claimed bitwise: training with the league on against ppo.py (the legacy league rng is unseeded, so
only env outputs are compared), ragged vs lockstep training (different sampler by design; T3 compares rows with
batch-1 forwards, and M3-AB is the statistical check), `--champion-batch batched` and `--snapshot-batch grouped`.

## Recommended configuration (coach-v1 recipe; diagnostic, benchmark.md)

Every switch below is exact (bitwise equal to the old path), and they were gated **together** (benchmark.md: L3, T1,
T3, P7). The defaults stay legacy; switching a default is a human decision.

**Fastest measured (Mac, MPS): ragged all-on with `--async-update`, 512 slots, 4 shards.**

```
POLYVISION_FAST_ENCODER_EXTRA=1 python py_rl/cleanrl/cleanrl/ppo_batched.py \
    --kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool \
    --scheduler ragged --slots 512 --num-envs 512 --num-steps 8 --rows-per-rollout 4096 --shards 4 \
    --num-minibatches 8 --async-update \
    <the usual coach ppo.py flags: --mps or CUDA, --trim-legal-padding, --update-epochs 8, --target-kl 0.02, ...>
```

**Conservative: lockstep all-on, N=512, 1 shard, `--async-update`.** It is the only batched configuration whose
training is bitwise equal to `ppo.py` (T1).

```
POLYVISION_FAST_ENCODER_EXTRA=1 python py_rl/cleanrl/cleanrl/ppo_batched.py \
    --kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool \
    --num-envs 512 --num-steps 8 --num-minibatches 8 --async-update --shards 1 \
    <the usual coach ppo.py flags>
```

**Mac (M5, MPS), benchmark.md section 3.** The references were measured again in the same window, 3 runs per cell
(2 at fixed epochs). Time-weighted SPS is all rows over all iteration walls.

| regime | `ppo.py` async N=32 | lockstep 512/1 | ragged sync 512/4 | ragged async 512/4 |
|---|---|---|---|---|
| fixed 3 epochs (close to the coach steady state of 2.5), time-weighted | 390 | 575 (1.47x) | 723 (1.85x) | **823 (2.11x)** |
| `target_kl` 0.02, iterations whose update ran <= 3 epochs, median | 496 | 681 (1.37x) | 819 (1 iteration) | **1,021 (2.06x)** |
| `target_kl` 0.02, whole 12-iteration window, time-weighted | 380 | 514 (1.35x) | 440 (1.16x) | **529 (1.39x)** |
| 8-epoch iterations (learner-bound), median | 250 | **374** | 338 | 356 |

- Ragged async with 2 shards is within noise of 4 shards: 802 at 3 epochs, 570 over the `target_kl` window.
- **Why ragged is now ahead:**
  - The overlap hides the update behind the next rollout.
  - With policy lag 1, ragged no longer runs more epochs than lockstep under `target_kl` (4.3-4.9 against 4.5).
- **Why it is not further ahead:**
  - On MPS the learner thread shares the GPU queue and the GIL with the rollout. The policy forwards slow from 6 to
    19 ms per tick, the env rate falls from 2.06k to 0.98k rows/s, and the update itself is about 1.4x slower.
  - At 8 epochs every configuration is learner-bound, so the overlap gains nothing there.
- **Caveats before a real ragged run:**
  - Ragged training is not bitwise comparable to lockstep or `ppo.py` (different sampler by design).
  - M3-AB, the statistical A/B, has not been run.
  - Sharded ragged runs are not reproducible run to run (CHANGELOG 141).
  - For a run that must match `ppo.py`, use the conservative command.
- **Intel Mac (i9-9880H, Radeon Pro 5500M via MPS; benchmark.md section 6, ataraxos-speedups.md section 4;
  diagnostic, 6 rotated rounds):** once the run is rollout-bound (with `--adv-filter-quantile 0.75
  --adv-filter-min 0.01 --learner-uploads`, the update is about 6 s against a 12-14 s rollout), keep 512 slots /
  4 shards and add **`--torch-threads 2`**: 352 time-weighted SPS (median per run, range 338-363) against 317
  (259-357) with the recipe's 4 threads, above it in 6 of 6 pairs. 6 threads (355), 8 shards (361, but 286-378),
  `--ragged-pipeline 2 --ragged-pipeline-min-lanes 2` (328) and 768 slots / 8 shards (305) gave nothing beyond the
  noise. The CPU is thermally capped under this load (`CPU_Speed_Limit` 22-31 at the end of every run, now recorded
  by `bench_combined.py`), so more shards or threads mainly add contention and heat. Update-bound (no advantage
  filter), the update dominates and none of these knobs was re-measured.
- **L4 / Linux (benchmark.md sections 4 and 5; diagnostic, 1 run per cell):** use ragged all-on with
  `--async-update` and **32 shards on the 16-core L4 container** (`cpu=16`; more shards than cores still helps,
  a 32-core container does not). Lockstep with 1 shard is slower than ppo.py on Linux (142 SPS).
  - 512 slots / 32 shards (`--slots 512 --num-envs 512 --num-steps 8 --shards 32`) keeps today's rollout shape:
    about 1.48-1.50k SPS at 3 epochs, 1.44k under `target_kl`, about 6x ppo.py (244 on the same container).
  - 1024 slots / 32 shards (`--slots 1024 --num-envs 1024 --num-steps 4 --shards 32`) was the fastest cell,
    1.56-1.69k SPS (6.4-6.9x), but it halves each slot's segment per rollout, which is a training change.
  - 512 / 8 (section 4's 940 SPS) now runs about 990, since the stacked snapshot opponent is exact on Linux
    (CHANGELOG 145; +8% in an A/B). The champion trunk GEMM still falls back on Linux by design.
  - Pipelined inference, pinned memory, bf16 rollouts and the decoupled learner bought 0-5% (noise level) on the L4,
    so the recommendation leaves them off. At 1024 / 32 the update outlasts the rollout from about 8 epochs on (-11%).
- Evaluation and parity runs keep the exact modes (`--champion-batch exact --snapshot-batch batch1`, rule E1).

## Pipelined inference (`--ragged-pipeline K`, CHANGELOG 144)

**What it does.** `PipelinedShardedRaggedScheduler` (`batched/scheduler.py`) runs each shard's slots as K **lanes** of
G / (S x K) contiguous slots. A lane behaves like one shard of `ShardedRaggedScheduler`: it reports as soon as one of
its slots waits at a learner decision, then waits for its actions; the drain is per lane. While one lane waits for the
trainer's forward, the shard process keeps stepping its other lanes (AlphaStar-style inference that does not stall
the games). Lanes that run at the same moment share one observation pipeline call and one `EngineBatch.step` per
tick, so batch width is only lost while a lane waits. The trainer treats the S x K lanes as virtual shards, numbered
like S x K plain shards. `--ragged-pipeline-min-lanes M` makes a forward wait until M lanes have reported (or nothing
else is stepping), so forwards do not get smaller than without the pipeline. `--shards 1 --ragged-pipeline K` runs one
shard process (the in-process scheduler cannot overlap anything).

**Exactness.** Per slot nothing changes: a lane's tick resolves and steps exactly its own slots, and a slot's sequence
depends only on its game and its (slot, episode, decision) sampler keys.
- T3 with the pipeline: pipelined rows equal the lockstep reference rows, and hence the unpipelined ragged rows, field
  by field. Covered: all-on league and champion at 1 x 2 and 2 x 2, champion 2 x 2 with min lanes 3, rush legacy
  at 2 x 3, and rush vec with `--ragged-observe-min 0.9` at 1 x 3. Each run must show real overlap:
  `overlapped_forwards > 0` (trainer side: forwards that started while another lane was still stepping) and
  `pipeline_partial_ticks > 0` (shard side: engine steps outside the drain while another lane waited for the
  trainer; drain ticks do not count). The min-lanes case must run fewer forwards per learner row than min lanes 1.
- With `--ragged-observe-min`, a lane whose slots wait at held observe requests counts as busy: it does not report
  as drained until they are answered (before the fix it could, and the collect stopped with "rows still open after
  the drain"; unit test with fake games in `PipelinedShardLoopTest`).
- Trainer gate: `--shards S --ragged-pipeline K` is bitwise equal to `--shards S*K` under
  `POLYVISION_RAGGED_SHARD_BARRIER=1`, comparing every checkpoint, the resume bundle and every non-timing scalar. Only
  the recorded `shards` / `pipeline` options differ. Covered: plain 1 x 2 vs 2, and all-on champion 2 x 2 vs 4.
- Without the barrier a pipelined run is, like any sharded run, not reproducible run to run.
- `tools/tests/test_ragged_pipeline.py`. With the flag off, the scheduler code path is the old one.

**Speed on the Mac (diagnostic).** Measured with `tools/batched/bench_pipeline.py`, a collect-only A/B. It keeps
every layout alive and alternates one 4096-row collect per layout, round after round. Setup: coach mix, all-on,
512 slots, MPS policy, no learner, 9 collects per layout after 1 warm-up, two sessions. The machine was shared and
overloaded during both sessions (1-minute load 8-15 on 10 cores). Paired medians of rows/s against the same round's
plain layout:

| layout | session 1 | session 2 | forwards / collect |
|---|---|---|---|
| 4 shards x 2 lanes vs 4 x 1 | 1.00 | 0.97 | 95-98 vs 52 |
| 4 x 2, min lanes 2 vs 4 x 1 | 1.02 | 1.05 | 53-54 |
| 2 x 2 vs 2 x 1 | 1.02 | 1.07 | 54-55 vs 27-28 |
| 8 x 1 vs 4 x 1 (more processes, for scale) | - | 1.09 | 57 |

- **No clear gain on this Mac.** Every effect is within the noise of these sessions (single-collect ratios range from
  0.74 to 1.27).
- **Why: on the Mac the main process is the bound.** Two lanes per shard double the number of forwards and halve
  their size. The policy time per collect goes from about 1.5 s to 2.1 s; a forward costs about 12 ms on MPS even for
  32 rows. That extra time eats the overlap.
- **`--ragged-pipeline-min-lanes`** keeps the forward count where it was without the pipeline. That variant was at
  1.02-1.05.
- **End-to-end trainer runs were slower with the pipeline** (`bench_combined.py` cells `ragged_p2` and
  `ragged_async_p2`, one clean round before the load rose; diagnostic, one round each). With 4 shards and 1 minimum
  lane:
  - synchronous: 1,495 rows/s with the pipeline against 1,938 without, a 23% slowdown;
  - `--async-update`: 1,198 against 1,278, a 6% slowdown.
  So on the Mac the pipeline is a measured regression, not a gain.
- **Where it could pay: the L4.** There the shards are the bound, cores are free, and the forward is about 27% of a
  rollout (benchmark.md section 4).
- **Measured on the L4 (benchmark.md section 5, diagnostic):** 0-5% end to end, at the edge of noise. +4-5% at
  14-16 shards, nothing at 8 shards (shard-bound) or at 1024 slots / 32 shards. Pinned memory adds 2-3% at most and
  bf16 nothing over it, so neither is recommended for speed.

**Rollout forward flags (`--rollout-pin-memory`, `--rollout-autocast bf16`).** These were evaluated with a forward
micro-benchmark on real rollout rows, 165 rows per forward, allfeat 1M agent:
- **The forward itself is not what dominates on the Mac.** Uncontended MPS: 13 ms per forward. The profiler's 58-62 ms
  under `--async-update` is MPS contention with the learner.
- **bf16 autocast is slower on this Mac:** MPS 21-23 ms against 13-15 ms, and CPU 308 ms against 26 ms. It is also not
  exact:
  - against the fp32 forward on the same rows: |logprob diff| median 5e-4, p99 0.029, max 0.044; |value diff| max
    0.0096; 99.7% of actions the same under the same Gumbel noise;
  - in a short trainer run, the learner's recompute check reported `recompute_max` 0.050-0.080 per 4.5k-row update,
    above the recipe's tolerance of 0.02. So the flag is refused unless `--old-logprob-recompute-tol >= 0.15`.
  - The 0.15 floor rests on 5 updates of an early checkpoint. bf16 error on log-softmax grows with the logits, so a
    long run can exceed it. Under the flag the PPO ratio therefore uses the learner's fp32 recompute (with the
    behaviour parameters) as the old logprobs instead of the stored bf16 ones: epoch-0 ratios are 1, so `approx_kl`
    and `--target-kl` see no bf16 offset. A recompute difference over tol prints a `[RECOMPUTE] warning` and logs
    `losses/old_logprob_recompute_margin` (tol minus the difference); the run stops only if the difference is not
    finite or exceeds 10 x tol. With `--old-logprob-recompute-mode grouped` the flag needs
    `--recompute-sample-every 1`. The floor is still not validated on a long run.
- **bf16 is kept as an opt-in for CUDA.** On the L4 it bought nothing over `--rollout-pin-memory` (1233 against 1247
  SPS at 504 / 14, benchmark.md section 5).
- **`--rollout-pin-memory`** stages the inputs in reused page-locked buffers and uploads them `non_blocking`. It acts
  on CUDA only. The staging is bitwise the default inputs (unit test on the CPU); on the L4 +2-3% (section 5).
- **`torch.compile` was not added as a flag:**
  - compiling `get_action_and_value` gave 11.9 against 13.1 ms on MPS (warm-up 2.3 s) and was within noise on the
    CPU;
  - it is not bitwise;
  - it recompiles per shape.
- **CUDA graphs were not tried** (no GPU here).

## Decoupled actor-learner and V-trace (opt-in, CHANGELOG 146)

`--async-update` on the ragged trainer is policy lag 1: after collecting rollout k the main thread waits for update
k-1, then collects rollout k+1 while update k runs. The decoupled flags generalise it (IMPALA-style, but
reproducible):

- **`--rollout-queue Q`**: after collecting rollout k the main thread waits only for update k-Q; updates k-Q+1 .. k
  queue on the one learner thread. The collector waits only when the learner falls more than Q updates behind.
- **`--actor-param-refresh-updates K`**: rollout k acts with the parameters after update k-1-Q, rounded down to a
  multiple of K (`async_schedule.acting_version`). The policy lag is at most Q + K - 1. It is set by the schedule,
  not by timing, so the threaded run equals the serial reference (`POLYVISION_RAGGED_ASYNC_SERIAL=1`) bitwise.
  The price: the lag is Q even when the learner keeps up.
- **`--actor-param-refresh-seconds T`**: at each rollout boundary, refresh to the newest finished update once T
  seconds have passed. The lag adapts to the learner's speed, but runs are not reproducible, so the serial reference
  refuses this flag.
- **Mechanics.**
  - Every queued update keeps the copy of the parameters that collected its rollout (`ActingNets`), so its
    old-logprob check stays exact (recompute 0 on the CPU).
  - With Q > 1 the learner keeps a copy of each version that will act. For a checkpoint due at rollout k it also
    snapshots weights, critic, Adam and RNG states right after update k. The main thread writes that checkpoint when
    it reaches update k, after collecting rollout k+Q, with the scheduler counters of that moment.
  - SIGTERM saves the last finished update; queued updates are dropped. With Q > 1 it first writes the checkpoints
    that finished updates still owed, from their snapshots (CHANGELOG 147).
  - Q + 1 parameter copies are made up front (the most ever held), so none is copied from the agent while the
    learner updates it. Under `--actor-param-refresh-seconds` the newest kept copy is chosen and taken in one
    critical section (`async_schedule.KeptVersions`).
  - The behaviour version is recorded per rollout: the acting parameters change only at rollout boundaries, so every
    row of a rollout shares one. It is logged as `async/policy_lag`, `async/behaviour_version` and `lag=` on the
    `[RAGGED]` line.
  - The drain at the end of each rollout is kept: it cost 0.07 s of a 3.4 s collect in the profile.
- **`--vtrace`** (Espeholt et al. 2018; `gae.compute_vtrace_ragged`):
  - Before the epochs, the update runs one no-grad forward of the learner's current agent over the batch. Without a
    privileged critic, its values replace the stored behaviour values.
  - V-trace targets and policy-gradient advantages rho_s (r_s + gamma v_{s+1} - V(x_s)) replace GAE. They use
    rho = min(rho_bar, pi/mu) and c = lambda min(c_bar, pi/mu) over the same per-slot segments, bootstraps and
    gamma-per-turn discounts.
  - PPO's clipped surrogate stays. With `--vtrace-ratio target` (the default), its ratio is taken against the
    learner's policy at the start of the update (decoupled PPO). `behaviour` takes it against the stored logprobs,
    which compounds two importance weights: experimental (the help and a startup warning say so).
  - On-policy the targets are bitwise the GAE returns (TD(lambda)).
  - Scalars: `vtrace/rho_mean`, `rho_clipped_frac`, `abs_log_rho_mean`, `abs_log_rho_max`.
- **What is exact.**
  - Q = K = 1 with V-trace off is today's `--async-update`, bitwise. The flags spelled out record nothing new.
  - Checked against runs of the unmodified branch, comparing checkpoints, resume bundle and scalars: threaded 1 shard,
    serial 1 shard, and threaded all-on 2 shards against the champion.
  - The decoupled schedules are exact threaded against serial: `tools/tests/test_ragged_decoupled.py`.

**Learning sanity (diagnostic, Mac; one seed, 200k steps).** Coach-v1 recipe, ragged all-on 512/4 on MPS, warm start
from allfeat 1M, `target_kl` 0.02, seed 30650, 4096 rows per rollout. The machine was shared (load 5-11). Each cell
gives the first half -> second half of the updates.

| run | lag | epochs | approx_kl | clipfrac | first-minibatch \|log ratio\| | V-trace \|log rho\| (rho mean) | value loss | win rate last 100 at 55k / 105k / 155k / 200k | SPS (run) |
|---|---|---|---|---|---|---|---|---|---|
| Q=1, GAE (today) | 1 | 2.1 -> 6.7 | 0.027 -> 0.016 | 0.23 -> 0.16 | 0.14 -> 0.09 | - | 74 -> 82 | 0.38 / 0.47 / 0.39 / 0.42 | 384 |
| Q=4, GAE | 4 | 1.1 -> 2.0 | 0.039 -> 0.058 | 0.31 -> 0.34 | 0.20 -> 0.27 | - | 83 -> 110 | 0.39 / 0.46 / 0.43 / 0.38 | 600 |
| Q=1, V-trace | 1 | 3.3 -> 7.4 | 0.029 -> 0.016 | 0.13 -> 0.11 | 0 (ratio vs pi) | 0.10 -> 0.08 (0.95-0.96) | 44 -> 51 | 0.41 / 0.35 / 0.32 / 0.35 | 308 |
| Q=4, V-trace | 4 | 3.5 -> 7.2 | 0.024 -> 0.017 | 0.14 -> 0.11 | 0 (ratio vs pi) | 0.20 -> 0.17 (0.90-0.92) | 33 -> 39 | 0.31 / 0.42 / 0.35 / 0.45 | 361 |

- **Lag 4 without V-trace breaks the update.**
  - PPO's ratio is taken against the 4-updates-old behaviour policy, so it starts far from 1: first-minibatch
    |log ratio| is 0.20-0.27 and clip fraction 0.31-0.34.
  - `target_kl` then stops almost every update after 1-2 epochs, and the value loss grows (83 -> 110).
  - Its higher SPS comes from those short updates, not from the queue.
- **With V-trace, lag 4 trains like lag 1.**
  - The ratio is taken against the learner's own policy, so `target_kl` sees only the update's own movement:
    3.5 -> 7.2 epochs and approx_kl 0.024 -> 0.017, against 3.3 -> 7.4 and 0.029 -> 0.016 at lag 1.
  - The off-policy gap goes into the importance weights instead: |log pi/mu| 0.20 -> 0.17 at lag 4 against
    0.10 -> 0.08 at lag 1, mean rho 0.90-0.92 against 0.95-0.96.
  - Value losses are not comparable between GAE and V-trace: the targets differ, and V-trace uses the learner's
    current values.
- **Win rate.** About 1,600 games per run; all four stay within 0.31-0.47 with no trend that can be separated from
  noise in 200k steps (a last-100 rate moves by about +-0.1).
- **Throughput.**
  - The queue gave no measurable speed-up here. With 7 epochs the Mac is learner-bound (update 13-14.5 s against
    rollout 11-12.5 s), so the queue fills and the collector waits anyway (median wait 2.2 s at Q=4 with V-trace).
  - On the L4 the update is already hidden (1.2-1.6 s against a 4 s rollout, benchmark.md section 4), so Q > 1
    would not raise SPS there either. Measured in section 5: lag reached 4 with `--rollout-queue 4 --vtrace` and SPS
    matched plain async within noise at 14, 16 and 32 shards. In the one learner-bound cell (1024 / 32, 8 epochs)
    the queue only postponed the wait until it filled.
  - The queue pays only when update times swing around the rollout time.
  - V-trace adds one no-grad forward over the batch per update. Estimate: about one legacy recompute pass, a few
    percent of a 7-epoch update; not measured in isolation.
- **No recommendation change.** The defaults stay Q = K = 1 without V-trace. If a run needs lag > 1, use `--vtrace`.

## Running the gates

```
tools/batched/run_suite.sh            # both groups below
tools/batched/run_suite.sh combat     # batched / combat suite
tools/batched/run_suite.sh phase1     # Phase 1 tests without the combat variables
RUN_EQUIV=0 tools/batched/run_suite.sh  # skip the trainer equivalence gates (much faster)
```

The script sets a JDK 11 (`JDK11_HOME`, else `.runtime/jdk-11*`), `POLYVISION_RUN_JAVA_TESTS=1`,
`POLYVISION_RUN_BATCHED_EQUIV=1` and the champion weights if found, and deselects the two failures that also exist
on the base branch (`test_polybots_env.py::...test_league_snapshot_plays_the_opponent_seat`,
`::test_default_interface`). It never recompiles `pol_env/Tribes/out`.

Do not export `POLYVISION_COMBAT_MODE=1` for the whole test run: Phase 1 tests such as
`test_vectorized_legal_features.py` then build a combat wrapper on a Phase 1 map pool and fail ("Combat training
requires a two-player map pool"), on this branch and on `claude/coach-v1` alike. The script runs them in a separate
process with the combat variables cleared. A plain `pytest pol_env/Tribes/py/tests tools/tests` without those
variables runs the Phase 1 tests correctly (combat-only tests then skip or need the combat group).

Test modules must not change `os.environ` at import time: pytest imports every module of `tools/tests` at
collection, even ones that `-k` deselects, so such a change holds for the whole session.
`test_v3_turn_economy_and_fishing_mask.py` used to set `POLYVISION_INFO_MODE=debug` that way, which turned the fast
encoder off and failed `test_fast_encoder.py::test_games_on_data_seeds` in full-suite runs only, and
`test_batched_wiring.py` set `POLYVISION_COMBAT_MODE=1` / `POLYVISION_ENGINE=polybots`, which put every session
into combat mode. Both now set their variables in `setUpModule` and restore the environment in `tearDownModule`.

Opt-in test switches: `POLYVISION_RUN_JAVA_TESTS=1` (JVM / engine tests), `POLYVISION_RUN_BATCHED_EQUIV=1` (T0/T1,
M5h T1, ragged trainer; minutes), `KEVINZ_CHAMPION_WEIGHTS` (champion tests), `POLYVISION_BATCHED_TRACES=dir,...`
(extra trace sets for the golden replays). CI runs none of the JVM or equivalence gates.

The standalone gate tools (`vecenv_parity.py`, `forced_fallback.py`, `slot_replay.py`, `eval_slots.py`,
`ragged_invariance.py`, `opponents_parity.py`) and their command lines are in wiring.md ("Rerun") and the
milestone docs.

## Status

| milestone | what | status |
|---|---|---|
| M0a | update extraction, grouped recompute, backend hook, T0 harness | done |
| M0b | spec, engine batch, kernel contract, golden traces, replay tools | done |
| M1 | multigame backend | done |
| M2 | slot machine, lockstep batched env, shards, batched opponents | done (L1 on 624 games, not 2000) |
| M3 | ragged scheduler, CSR store, ragged GAE | done, opt-in; with `--async-update` the fastest Mac configuration (benchmark.md section 3); M3-AB (T4) not run |
| M3 follow-ups (H3) | ragged + vec observations, sharded ragged, padded updates, resume | done |
| Ragged `--async-update` | overlapped update (policy lag 1), serial reference and bitwise gate, Mac benchmark | done (CHANGELOG 141, 142) |
| Pipelined inference | `--ragged-pipeline K` lanes per shard, min lanes, rollout forward flags | done, opt-in (CHANGELOG 144); exact (T3, trainer gate); no gain on the Mac (collect-only A/B within noise, end-to-end 6-23% slower, diagnostic); L4 0-5%, noise level (benchmark.md section 5) |
| Decoupled learner + V-trace | `--rollout-queue`, `--actor-param-refresh-updates` / `-seconds`, `--vtrace`; bitwise gates, Mac learning sanity | done, opt-in (CHANGELOG 146); L4: no speed change, lag 4 reached (benchmark.md section 5); no learning A/B |
| M4 | update throughput knobs (flat head, bf16 A/Bs, compile) | not started |
| M5a | fast encoder for the coach interface | done (`fast_encode.py` kernel wrapper and `check_fast_paths` gate not built) |
| M5b-M5g | catalog, base obs, privileged, legal features, pbx groups, threat, memory bank | done |
| Wiring (wave 3 + H1) | every component vec in the slot machine, bank per shard, lazy translate | done |
| M5h | opponents: `stacked` snapshots, faster `pairsafe` champion | done |
| M6 | opponent / transport ports (torch champion, reward SoA, sparse obs) | not started (optional) |
| M7 | acceptance replay (L7) and default switch | not started; defaults stay legacy |

## Known risks and open items

- **BLAS-dependent selftests.** `pairsafe` and `stacked` are exact only if one GEMM over many states gives the same
  bits as many small ones on the machine at hand. The selftests decide this at run time and fall back to per-state
  code if not; the threat kernel's residue model is calibrated at run time too. All of this passed on the Mac
  (Accelerate). On the first L4 run (benchmark.md section 4) the `stacked` snapshot selftest and the champion
  trunk-GEMM selftest failed on Linux. **The stacked snapshot is exact on Linux since CHANGELOG 145**
  ([linux-exact-opponents.md](linux-exact-opponents.md)). The batch-1 stem conv goes to oneDNN there, and each
  conv now picks its own exact batching. All 25 gates of `test_batched_combined.py` and `test_ragged_async.py` pass on a
  Modal CPU container. **The champion trunk GEMM still falls back on Linux, by design:** the per-board-row reference
  runs in OpenBLAS's small-matrix kernel, and no larger GEMM reproduces its bits. Single-threaded, a larger GEMM is
  also no faster on an AVX-512 host. Pairsafe batching itself runs.
- **Village rules ON** still fall back in the catalog on 23-32% of calls (early game, fewer than 2 cities with a
  village in sight). Coach v1 runs with these rules off, so this costs nothing there, but a recipe with them on
  would lose part of the catalog gain (results stay exact).
- **Ragged on the Mac: faster with `--async-update`, but much of the overlap is lost to MPS contention.**
  - Synchronous ragged trained at 0.6-0.8x lockstep under `target_kl` (benchmark.md section 2), mostly because it ran
    more epochs (about 6 against 4.5).
  - With `--async-update` (section 3), ragged 512/4 reaches 823 time-weighted SPS at a fixed 3 epochs: 2.11x
    `ppo.py`, 1.43x lockstep 512/1 and 1.14x synchronous ragged.
  - The learner thread shares MPS and the GIL with the rollout, so the rollout runs at about half its env rate while
    the update runs. A learner process is the next lever (not built). CPU policy forwards beside an MPS learner
    were tried on an Intel Mac and not kept: +3% async, +1% sync, inside the noise. The overlapped update stayed
    about 30 s without the actor on MPS, so its slowdown is CPU / GIL contention, not the MPS queue
    ([ataraxos-speedups.md](ataraxos-speedups.md) section 1).
  - Ragged should also pay off with many cores per learner (the L4); not measured.
- **Speed numbers are diagnostic.** All were measured on a shared MacBook with other jobs running (noise up to 2x).
  Vec was ahead of legacy in every pair (1.82x at N=512: 739 vs 405 env steps/s, one run of 6 vector steps, inside
  the ~2x noise band), so the plan's 1.3x gates were not established by those runs. The quiet-machine benchmark
  (benchmark.md: 3 repeats x 12 iterations, load below 2.5) measured the lockstep all-on configuration
  (N=512, 1 shard; now the conservative recommendation) at 1.64x today's `ppo.py` over the whole window, 1.43x at <= 3 epochs and 1.27x at 8 epochs. That is still one machine and diagnostic, with no L4 run.
  The second session (section 3, ragged `--async-update`) re-measured the references in its own window. Lockstep 512/1
  and synchronous ragged reproduced (582 and 425 against 574 and 429); `ppo.py` did not (418 against 350), because
  its epochs climbed differently. Hence the fixed-epoch runs.
- **Not run:** M3-AB (the 1M-step A/B that must pass before ragged can be a default), M4, M6, M7 (L7 acceptance
  replay and the default switch). Not gated: `grouped` + vec kernels. (`stacked` / `pairsafe` with `--shards 2`,
  with ragged and with FE=1 are now gated together with all=vec; see benchmark.md.) The league T1 tests ran 4-turn
  games until now, so the league rejected the horizon-20 snapshot and never played it; they now run 20-turn games.
  A T1 with the league plus the scripted champion diverges already on the plain batched path (open, benchmark.md).
- The learner still translates per slot (the largest remaining piece of the observation step at N=512).
- **Decoupled learner (CHANGELOG 146).**
  - Device memory: each queued rollout keeps its update inputs on the device, about 0.4 GB of observations per
    4.5k-row rollout plus its CSR legal rows, so Q = 4 holds roughly 2 GB more.
  - The lag is Q even when the learner keeps up; only `--actor-param-refresh-seconds` adapts, and it is not
    reproducible.
  - V-trace with `--vtrace-ratio behaviour` weights by pi/mu twice.
  - CUDA (learner stream plus snapshot copies) and MPS have not been run with Q > 1 beyond the Mac sanity runs, and
    there is no A/B.
- **Ideas combined (CHANGELOG 148).** `--ragged-pipeline`, the decoupled flags and the Linux-exact opponents run
  together (the integration smoke: 2 shards x 2 lanes, all-on, `--async-update --rollout-queue 2 --vtrace`). With
  `--rollout-autocast bf16 --vtrace`, V-trace's log rho still uses the stored bf16 behaviour logprobs (not validated).

## Milestone documents

- [linux-exact-opponents.md](linux-exact-opponents.md): why the two exact opponent selftests failed on Linux, the
  per-conv modes that make the stacked snapshot exact there, and why the champion trunk GEMM cannot be made exact
  there with a larger GEMM
- [m0a.md](m0a.md), [m0a-benchmark.md](m0a-benchmark.md): trainer extraction, recompute, update benchmark
- [m1.md](m1.md): multigame backend
- [m2.md](m2.md): slot machine, lockstep batched env
- [m3.md](m3.md): ragged scheduler, CSR store, ragged GAE, and the H3 follow-ups
- [m5a-encoder.md](m5a-encoder.md): fast encoder for the coach interface
- [m5b-catalog.md](m5b-catalog.md): legal list catalog
- [m5c-base-obs.md](m5c-base-obs.md): base and privileged observation
- [m5d-legal-features.md](m5d-legal-features.md): legal features 47 + 4
- [m5e-units.md](m5e-units.md), [m5e-cities.md](m5e-cities.md), [m5e-pbx-actions.md](m5e-pbx-actions.md),
  [m5e-f6.md](m5e-f6.md): pbx groups (terrain, territory, opponent in m5e-f6)
- [m5f-threat.md](m5f-threat.md): threat flood fill and unit safety
- [m5g-memory.md](m5g-memory.md): memory bank
- [wiring.md](wiring.md): kernels in the slot machine, ObservePipeline, gates and speed
- [m5h-opponents.md](m5h-opponents.md): stacked snapshots and the faster pairsafe champion
- [benchmark.md](benchmark.md): combined gates (everything on) and the quiet-machine trainer benchmark

The milestone documents describe the state at each merge; where a later milestone changed something, a short
"Later status" note points to it. CHANGELOG entries 123-148 summarise each step.
