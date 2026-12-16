# Ataraxos speed-ups on the batched pipeline

This page records the speed-ups from the Ataraxos Stratego paper (Sokota, Vinitsky, Hu, Fan, Kolter, Farina;
project page ataraxosai.github.io) that were tried on the ragged trainer (`ppo_batched.py --scheduler ragged`). Each
section gives the technique, the paper's version of it, what changed here, the gate, the measured result and whether
the change was kept.

**All numbers are diagnostic.** They come from Kevin's MacBook (Intel i9-9880H, 16 logical cores, Radeon Pro 5500M
through MPS, no CUDA). The setup is the coach-v1 recipe in `tools/batched/bench_combined.py`, with the learner
initialised from `coach_s11_1500k` because the worktree has no `runs/init/allfeat_1m`. Messages.app used one core the
whole time and the 1-minute load was 3-5, so expect run-to-run noise of up to about 2x. These are not canonical
evaluations, and nothing here was evaluated on any held-out seed pool.

## Summary

**Was the authors' code found? Yes, but it cannot be reused.** The paper's own code is public at
github.com/AtaraxosAI/stratego (MIT licence). The CUDA simulator is in `src/env/*.cu` and is exposed through pybind
as `pystratego.StrategoRolloutBuffer`. The trainer is in `pyengine/core`. It was read, but no code was copied, for
three reasons:

- the kernels hard-code Stratego (10x10 board, 1800 actions, a fixed board struct, the two-square and chase rules);
- it needs Linux and CUDA 11.8, and this Mac has no CUDA (Radeon Pro 5500M, 4 GB, through MPS);
- our engine's own GPU backend (engine_fast `Batch.step_device` / `device_arrays` / `restart_finished`) exists only
  in its Linux CUDA wheel.

The authors' Hanabi and Doudizhu engines are CPU engines (RELA-style batchers, a numpy `EnvBatch`), so they do not
use the GPU simulator either. The design was therefore ported onto Devin's batched pipeline, which already had the
CPU equivalents of most of the paper's techniques (table below).

**Where it stands.** Four techniques were built and measured on this branch, all opt-in with defaults unchanged:

| change | flag | exact? | measured effect here (diagnostic) | kept? |
|---|---|---|---|---|
| CPU actor beside the MPS learner (section 1) | `--actor-device cpu` | bitwise on a CPU learner | +3% async, +1% sync, inside the noise | no, reverted (commit `0c4fd35b` keeps it for a retry) |
| Advantage filtering (section 2) | `--adv-filter-quantile 0.75 --adv-filter-min 0.01` | no: it changes which rows train (q = 0, m = 0 is bitwise equal to off) | 2.30x async, 2.22x sync | yes, opt-in; **its effect on learning is untested** |
| Update-input uploads on the learner thread (section 3) | `--learner-uploads` | yes, gated bitwise | +14% update-bound, +3% (noise) rollout-bound | yes, opt-in |
| Env parallelism re-tune (section 4) | `--torch-threads 2` (no new code) | per-slot trajectories unchanged | +10% paired median once rollout-bound | yes, as a recommendation, plus bench tooling |

End to end (section 5, diagnostic, 3 rotated rounds): 292 time-weighted SPS with every kept flag, against 128 for Devin's best (2.36x paired) and 77 for plain ppo.py (3.81x). The big lever is advantage filtering, and nobody should turn
it on in a real run before a learning A/B on dev seeds shows it learns as well per sample.

### Every paper technique and its status

Status values: **done tonight** (built on this branch), **already in Devin's pipeline**, **CUDA only** (needs a CUDA
machine such as the L4; not possible on this Mac), **not worth it** (here, with the reason).

| technique (paper) | status | why |
|---|---|---|
| Actor next to the simulator, GPU for the learner only | done tonight, not kept | `--actor-device cpu` passed every gate but gained 1-3% (noise). The overlapped update's slowdown is CPU / GIL contention, not the MPS queue (section 1). |
| Advantage filtering (`adv_mask`: \|adv\| >= max(q0.75, 0.01)) | done tonight | 2.2-2.3x end to end; learning effect untested (section 2). |
| No host-device copies on the collect path | done tonight | `--learner-uploads` moves the uploads to the learner thread; +14% while update-bound (section 3). |
| Size the simulator parallelism to the hardware | done tonight | re-tuned: 512 slots / 4 shards with `--torch-threads 2`; thermal fields in `bench_combined.py` (section 4). |
| One epoch, very large minibatches | not worth it as a speed patch | a 1024-row MPS step takes 2.0-2.2x a 512-row step, so larger minibatches buy nothing on this GPU. Fewer epochs is a learning change for an A/B, not a speed patch. |
| Compact board states, expand late | not worth it tonight | lossless uint8 codebooks would work (obs are 3% nonzero), but host copies and uploads are ~0.1-0.3 s of a 12+ s iteration: 5-10% at most, 3-4 h of work. Worth it later if the 4 GB GPU runs short. |
| Simulator and rollout buffer as one object (rebuild infostates at update time) | not worth it | the encoder runs on the CPU in the shards; rebuilding observations at update time adds CPU work and heat on the critical path to save host RAM that is not scarce. |
| GPU-resident simulator (legality, step, reward, reset, observations as kernels) | CUDA only | engine_fast has a CUDA backend in its Linux wheel, but our observation encoders, opponents and slot drivers are CPU Python, and the engine itself is under 2% of shard time. An L4 project of weeks, with a CPU-vs-GPU action-equality gate. |
| Per-env auto-reset (desynchronised boards) | already in Devin's pipeline | the ragged scheduler restarts each slot's game as soon as it ends. |
| One batched actor forward per tick | already in Devin's pipeline | `ShardedRaggedScheduler._serve`, `--ragged-observe-min`, pipelined lanes. |
| GAE / TD(lambda) on the device | already in Devin's pipeline | `compute_gae_ragged` / `compute_vtrace_ragged`, under 0.1 s per iteration. |
| Hot-swapping actor weights (Hanabi model lock) | already in Devin's pipeline | `ActingNets`, acting versions, `--actor-param-refresh-*`. |
| Compressed log-probs over legal actions | already in Devin's pipeline (storage); packed scorer not worth it | the store keeps CSR legal sets and one logprob per row. A packed legal-only scorer was bitwise on MPS but no faster (269-431 vs 281-360 ms per step); a candidate for CUDA. |
| bf16 / fp16 autocast | already in Devin's pipeline (flags); not worth it here | `--update-precision`, `--rollout-autocast`. Half precision is 4.4x slower on the Radeon Pro 5500M; keep for CUDA (the L4 has bf16 tensor cores). |
| torch.compile, CUDA graphs, fixed shapes | fixed shapes already in Devin's pipeline; compile not worth it here; CUDA graphs CUDA only | bucketed rows and widths already bound the MPS shapes. Compile measured 11.9 vs 13.1 ms per forward on MPS, not bitwise; ~1-4% end to end. |
| Device-resident metrics (only logging syncs) | not worth it | ~1% (300 vs 304 ms per 512-row step). |
| No allocation after construction | mostly already in Devin's pipeline | fixed shm buffers, a reused store, `ActingNets`; freeing the MPS cache changed nothing, so the allocator is not a bottleneck. |
| RELA-style actors inside the env workers | not worth it tonight | 5-8 h, not bitwise against the central actor, and it splits 16 throttled cores further; gain uncertain (0-1.4x on the rollout). |
| Batched opponents with no per-env slow path | not done (small) | on this x86 Mac the stacked-snapshot and champion GEMM selftests fail, so opponents use per-state fallbacks; fixing it is worth ~2-5% of shard time. |
| Data-parallel learners (DDP over NCCL) | not applicable | one GPU here, one L4 in the cloud setup. |
| EMA of weights, search on the simulator buffer, Stratego rule kernels | out of scope | model quality, test-time search (Devin's lane) and Stratego-specific rules, not training speed. |
| Thermal budget (not in the paper) | advice only | the i9 throttles to a CPU speed limit of 20-31 within minutes under this load; sustained SPS is 2-4x below first-minute SPS. Quit busy background apps and raise the laptop during long runs. |

## 1. CPU actor beside the MPS learner (`--actor-device cpu`): tried, not kept

**Technique (paper).** Ataraxos runs the actor's forward pass on the same device as its simulator:

- actions are int32 CUDA tensors that go straight into the step kernels;
- observations and masks never leave the GPU;
- the only host syncs are `.item()` calls for logging.

Collection and training alternate, so actor kernels never queue behind learner kernels. Our simulator runs on the
CPU (engine_fast, plus Python encoders in the shard processes). The equivalent here is to keep the actor on the CPU
next to the simulator and give the GPU to the learner alone. The README lists this as a lever that was not built
("CPU policy forwards beside an MPS learner").

**What changed (commit `0c4fd35b`, reverted by the commit that adds this page).**

- New opt-in flag `--actor-device {learner,cpu}`, ragged scheduler only. The default is `learner`. The option was
  recorded in ropts, the sidecar (`training_batched_scheduler.actor_device`) and the resume bundle only when it was
  `cpu`.
- The rollout's `TorchRowPolicy` ran on `actor_net`, a CPU deep copy of the agent (no row bucketing, no autocast;
  `--rollout-autocast` was refused).
- Sync mode: `actor_net` loaded `agent.state_dict()` after each update.
- `--async-update`: the learner job published a CPU copy of every version that would act (`ActorCopies`, written on
  the learner thread just before `kept.put`). At the acting-version switch the main thread loaded that copy into
  `actor_net`, so it never read the device. If a copy was missing it fell back to copying the frozen device copy;
  that count was printed at the end of the run and was 0 in every run.
- The behaviour nets for the old-logprob recompute stayed in `ActingNets` on the learner's device.
- Decoupled `--rollout-queue` / `--actor-param-refresh-*` used the same published copies. They were implemented but
  not gated.
- Test diagnostic `POLYVISION_RAGGED_ROLLOUT_DIGEST=1`: a digest of each rollout's rows.
- `bench_combined.py` gained the cell suffix `_cpuact`.
- `--actor-threads` was not built. Torch's intra-op thread count is process-wide, so it would need its own design.

**Gates (`tools/tests/test_actor_device.py` in `0c4fd35b`). All passed, run with `POLYVISION_TEST_INIT` set to the
s11 checkpoint:**

- **(a) Flag absent.** The run records no `actor_device` key. A separate scratch check also ran the default path
  (no flag) from this branch and from its parent commit (a `git archive` copy), in sync and threaded
  `--async-update`, and compared them with `train_equivalence.compare_runs`: 156 items each, 0 differences.
- **(b) CPU learner.** `--actor-device cpu` was bitwise equal to the run without the flag in sync, async serial
  (`POLYVISION_RAGGED_ASYNC_SERIAL=1`) and threaded async. This covered every rollout digest, every checkpoint
  (weights, critic, Adam, RNG states, scheduler counters) and every non-timing scalar. Only the informational
  `actor_device` keys differed. The threaded run overlapped its updates and made 0 fallback copies.
- **(c) MPS learner.** The first rollout's digest equalled the all-CPU run's first rollout, which has the same initial
  parameters and runs on CPU kernels. Later rollouts differ (1 of 4 equal), as expected, because MPS training
  arithmetic differs from the CPU's.
- **Not exact on MPS.** The rollout's logits come from CPU kernels while the learner recomputes them on MPS.
  `recompute_max` (the learner's fp32 old-logprob recompute against the stored logprobs) was 3.3e-6 to 1.05e-5 in
  the gate. In the 16 benchmark updates it was 5.7e-6 to 1.43e-5, against 1.4e-6 to 3.8e-6 with the MPS actor. The
  tolerance is 0.02.

**Measured (diagnostic).** Each A/B is paired and alternating: seeds 30700-30703, the order flips each round
(ABBA...), the bench lock is held, and each run is 1 warm-up iteration plus 3 measured iterations at a fixed 3
epochs. Time-weighted SPS is the measured rows divided by the measured iteration wall time. `policy s` is the
rollout's policy-forward time per measured iteration, and `update s` is the update time per measured iteration (both
are means over 12 iterations).

ragged all-on `--async-update`, 512 slots / 4 shards, MPS learner:

| seed | time-weighted SPS, MPS actor | time-weighted SPS, CPU actor | ratio |
|---|---|---|---|
| 30700 | 134 | 145 | 1.08 |
| 30701 | 135 | 148 | 1.10 |
| 30702 | 179 | 170 | 0.95 |
| 30703 | 146 | 143 | 0.98 |
| **mean** | 148.5 | 151.5 | **1.03** (spread 0.95-1.10) |

The per-iteration breakdown for the same runs:

- policy s: 11.2 (MPS actor) against 8.4 (CPU actor), **-25%**;
- update s (overlapped): 30.9 against 30.1, -3%.

ragged all-on synchronous update, 512 / 4, MPS learner:

| seed | time-weighted SPS, MPS actor | time-weighted SPS, CPU actor | ratio |
|---|---|---|---|
| 30700 | 151 | 148 | 0.98 |
| 30701 | 149 | 136 | 0.91 |
| 30702 | 140 | 143 | 1.02 |
| 30703 | 125 | 139 | 1.11 |
| **mean** | 141 | 141.5 | **1.01** (spread 0.91-1.11) |

The per-iteration breakdown for the same runs:

- policy s: 3.3 (MPS actor) against 5.7 (CPU actor), **+73%**;
- update s: 18.6 against 16.2, -13%.

**Why it did not pay here.**

- **The update is not slowed by sharing the MPS queue.** With the CPU actor the overlapped update still took 30 s,
  against 12-25 s when it runs alone. So the async update's 1.5-3.5x slowdown comes from the CPU side: the 4 shard
  processes, the main thread's encoding and forwards, the learner thread's Python and GIL time. The 4 GB Radeon's
  queue is not the cause, and taking the actor off MPS cannot fix it.
- **The CPU forward competes with the shards.** It was 25% cheaper than an MPS forward made while an update was
  running. It was 73% dearer than an MPS forward on an idle GPU (the sync case), because it competes with the shard
  processes for cores.
- **The effects cancel.** End to end, async gained +3% (inside the noise: 2 of 4 pairs lost) and sync gained +1%.
  This is below what the task required for keeping a change, so the code was reverted. The commit stays in history
  for a retry.

**When it might be worth retrying.** A machine with many more cores than shards and a weak GPU, where the idle-GPU
forward is not faster than the CPU's. On a CUDA card such as the L4 the GPU forward is far faster than a CPU forward,
so the paper's real lesson there is the opposite direction: put the simulator on the GPU (engine_fast's CUDA
backend) rather than the actor on the CPU. The sync-mode update ran 13% faster with the actor off MPS (fewer MPS
allocations or shape compiles between updates?). That effect was not isolated and may be noise.

Raw results (scratch, not committed):

- async A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/actor/ab.jsonl`;
- sync A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/actor/ab_sync.jsonl`;
- the patch: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/actor/actor_device.patch`.

## 2. Advantage filtering (`--adv-filter-quantile q --adv-filter-min m`): kept, opt-in, learning effect untested

**Technique (paper).** After GAE, Ataraxos keeps only the transitions whose |advantage| is at least
max(quantile_0.75(|advantage|), 0.01) (`adv_filt_rate` 0.75 and `adv_filt_thresh` 0.01; the buffer builds `adv_mask`
and the learner applies the policy, value and KL losses to the masked rows only). Rows with a small advantage carry
little policy-gradient signal, so the learner skips about 75% of the rows. The paper reports about 2.5x less wall
clock per iteration with equal or better sample efficiency. That is a Stratego result.

**What changed (CHANGELOG 151).**

- `ppo.py` Args: `--adv-filter-quantile q` and `--adv-filter-min m`, both `None` by default. Filtering is on when
  either is given (the other defaults to 0). `q` must be in [0, 1) and `m` finite and >= 0. Both trainers check the
  values at start-up. They are ordinary ppo.py flags, so `ppo_batched.py` passes them through only when given.
- `ppo_update.run_ppo_update`: once the advantages are final (GAE, or V-trace under `--vtrace`) and after the
  old-logprob check, one host copy of |advantage| gives `adv_filter_rows`:
  - `thr = max(np.quantile(|adv|[:n_real], q), m)` (numpy's linear quantile, the definition torch.quantile uses);
  - the kept rows are those with |adv| >= thr, as Ataraxos' `adv_mask`;
  - to keep one minibatch shape on MPS, they are padded with the next-largest-|adv| rows up to a whole number of
    minibatches (Ataraxos keeps its minibatch count and lets each masked minibatch shrink instead; on MPS a few
    full minibatches are cheaper than many small ones of changing size);
  - if `m` is above every |adv|, one minibatch of the largest rows trains (Ataraxos would assert).
  Each epoch shuffles the kept rows instead of `np.arange(batch_size)`. The policy, value and privileged-critic
  losses (and the anchor KL or teacher loss, where used) therefore see only those rows. The old-logprob recompute,
  the critic values, GAE / V-trace, the return and observation statistics and the logged value statistics still use
  every row. `--norm-adv` normalises within each (filtered) minibatch, as before.
- Logged only when on: `losses/adv_filter_kept_frac` (rows over the threshold / rows), `losses/adv_filter_rows_frac`
  (after the padding) and `losses/adv_filter_threshold`. The sidecar gets `training_adv_filter` = {version
  `abs_adv_quantile_v1`, quantile, min} only when on. Nothing changes what a checkpoint sees or does, so there is no
  contract bump.
- Refused with fixed ragged minibatches (`--ragged-minibatch fixed`, and so `--ragged-update-rows`, which implies
  them): `ppo_ragged` exits at start-up and `run_ppo_update` raises if `UpdateBatch.minibatch_indices` is set.
- Not exact: it changes which rows train. It is an opt-in training change.

**Gate (`tools/tests/test_adv_filter.py`, 6 tests, all pass on this Mac).**

- q = 0, m = 0 is bitwise equal to the flags absent on the ragged CSR update. Every row is kept, `b_inds` is
  `np.arange(B)` and the shuffle has the same length, so the global numpy stream is drawn the same way. The test
  compares all parameters, every non-timing logged scalar and, with the privileged critic, the critic's weights,
  PopArt statistics and observation normaliser. It covers the grouped and the legacy recompute, with and without
  the privileged critic and `--norm-obs`.
- `adv_filter_rows` matches an independent reference over 300 random cases, including ties, zeros, every q and m
  and odd minibatch sizes. The reference uses torch.quantile in float64, the `>=` mask and a lexsort for the padding.
- With q = 0.75 and m = 0.01, a spy on the agent's forwards with gradients on shows exactly
  epochs x (rows / minibatch) forwards of `minibatch_size` rows, every selected row once per epoch and no other row.
  The logged fraction and threshold match the reference, and the parameters differ from the unfiltered update.
- Fixed minibatches and out-of-range values are refused.
- Existing tests: `test_ragged_update`, `test_ppo_update_extraction`, `test_gae`, `test_gae_ragged`,
  `test_batched_sidecar`, `test_learner_speed` and `test_anchor_kl` give 40 passed, 5 skipped and 1 failed. The
  failure is `test_ragged_update::test_padded_rows_equal_unpadded` (its privileged-critic + `--norm-obs` part,
  `policy.state_encoder.0.weight` differs). It fails the same way on the parent commit `37ab622d` (run from a
  `git archive` copy), so it predates this change (presumably this Intel Mac's CPU kernels). That test uses fixed
  minibatches and no filter flag, so none of the new code runs in it. On the default path the only changed line,
  `range(0, len(b_inds), ...)`, equals the old `range(0, batch_size, ...)` because `b_inds` is still
  `np.arange(batch_size)`.

**Measured (diagnostic).** Paired, alternating A/B with the bench lock held: seeds 30700-30703, the order flips each
round, 1 warm-up plus 3 measured iterations at a fixed 3 epochs. The setup is the one at the top of this page
(ragged all-on, 512 slots / 4 shards, MPS learner). The "on" arm adds `--adv-filter-quantile 0.75 --adv-filter-min
0.01`. Time-weighted SPS is the measured rows divided by the measured iteration wall time. The other columns are means
per measured iteration.

ragged all-on `--async-update`:

| seed | SPS off | SPS on | ratio | update s off / on | rollout s off / on | learner wait s off / on |
|---|---|---|---|---|---|---|
| 30700 | 137 | 342 | 2.49 | 33.0 / 6.1 | 22.7 / 12.5 | 8.5 / 0 |
| 30701 | 155 | 358 | 2.31 | 29.1 / 5.7 | 20.0 / 12.1 | 7.4 / 0 |
| 30702 | 166 | 360 | 2.17 | 27.1 / 5.8 | 18.5 / 11.7 | 7.4 / 0 |
| 30703 | 157 | 348 | 2.21 | 28.7 / 6.0 | 19.1 / 12.1 | 8.1 / 0 |
| **mean** | 153.8 | 351.9 | **2.30** (spread 2.17-2.49) | 29.5 / 5.9 | 20.1 / 12.1 | 7.9 / 0 |

ragged all-on, synchronous update:

| seed | SPS off | SPS on | ratio | update s off / on | rollout s off / on |
|---|---|---|---|---|---|
| 30700 | 135 | 315 | 2.34 | 20.0 / 4.3 | 12.9 / 9.2 |
| 30701 | 126 | 272 | 2.16 | 21.1 / 5.1 | 13.8 / 10.6 |
| 30702 | 139 | 326 | 2.34 | 19.6 / 4.1 | 12.2 / 9.0 |
| 30703 | 136 | 275 | 2.03 | 19.8 / 5.0 | 12.8 / 10.6 |
| **mean** | 133.8 | 296.8 | **2.22** (spread 2.03-2.34) | 20.1 / 4.6 | 12.9 / 9.9 |

- **Kept rows.** `adv_filter_kept_frac` was 0.250 in every update and `rows_frac` 0.250-0.2504. Of about 4.5k rows,
  about 1.15k train, which is 2 minibatches of 574 rows per epoch instead of 8, so 6 optimizer steps per update
  instead of 24. The threshold was 9.8-13.1 in advantage units, so the 0.01 floor never mattered on this reward
  scale.
- **Update.** The update fell 4.4-5x (sync 20.1 to 4.6 s, async 29.5 to 5.9 s), slightly more than the 4x fewer
  minibatches. The full-batch passes (critic values, grouped recompute) are a small part of the update here.
- **Async becomes rollout-bound.** With filtering the learner never waited (wait 0, against 7.9 s), and the
  overlapped update no longer slows the rollout as much: rollout 20.1 to 12.1 s and policy forward 10.4 to 5.2 s per
  iteration. Most of the async slowdown that section 1 traced to sharing the machine with a long update disappears
  because the update is short.
- **Sync rollouts got faster too** (12.9 to 9.9 s, policy forward 3.4 to 2.8 s), although nothing in the rollout
  changed. The likely cause is heat: this MacBook's CPU and GPU share one thermal budget, and the "on" arm runs the
  GPU about 4x less. The policy also moves less (below), so the games may differ slightly. This part is not isolated.
- Both arms slow down over the 3 measured iterations as games reach later turns, as in every earlier benchmark on
  this page. Short runs from reset overstate steady-state SPS in both arms alike.

**Learning effect: unknown, needs an A/B before anyone adopts it.** Each update now takes 6 gradient steps on the
top-25% rows instead of 24 on all rows. `approx_kl` and `clipfrac` are logged from the last minibatch of each
update. At the last update of each run they were:

- async: 0.002-0.005 and 0.04-0.05 with the filter, against 0.009-0.013 and 0.13-0.17 without;
- sync: 0.001-0.002 and under 0.005, against 0.003-0.004 and 0.02-0.03.

The means over all 4 updates were closer: 0.011-0.016 against 0.012-0.021. These numbers come from the kept rows
only, so they are not strictly comparable. Still, the policy most likely moves less per update. Whether it learns as much per sample (the paper's claim for Stratego) has to be measured on the coach recipe
with dev-seed win-rate diagnostics. Possible follow-ups: more epochs (they are cheap now), or a lower q such as 0.5.

**Verdict.** Kept as an opt-in flag (default off, default path unchanged, gate passes). It is a large and consistent
speed-up on this Mac: 2.2-2.3x end to end in both sync and async, and every pair gained at least 2.03x. Do not turn
it on in a real run until the learning A/B is done.

Raw results (scratch, not committed):

- async A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/advf/ab.jsonl`;
- sync A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/advf/ab_sync.jsonl`;
- the driver: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/advf/ab.sh`. It runs
  `bench_combined.py` through the s11 wrapper with `BENCH_EXTRA_ARGS="--adv-filter-quantile 0.75
  --adv-filter-min 0.01"` for the "on" arm.

## 3. Update-input uploads on the learner thread (`--learner-uploads`): kept, opt-in, exact

**Technique (paper).** Ataraxos allocates its rollout buffer on the GPU once (the simulator and the buffer are one
object) and never moves rollout data between host and device during training, so neither collection nor the update
waits on transfers. Our simulator and rollout store live on the host, so the copies cannot disappear. What can be
done is to keep them off the thread that drives collection.

**Where it stood.** Under `--async-update`, `ragged_update_inputs` ran on the main thread every iteration: numpy
gathers in segment order (obs, privileged obs, the scalar columns, padding), then `torch.as_tensor(...).to(device)`
for eight buffers, `CSRLegalOnDevice` (its own uploads), the bootstrap tensors and the segment slots (and
`ragged_vtrace_fn` its own copy of those). The main thread did this right after a collect, while the previous
update's kernels filled the MPS queue. Devin's bench runs show `inputs_s` of 0.53-3.31 s per iteration (diagnostic).
The same copies take 0.06-0.10 s on an idle MPS, so most of that is waiting behind the learner.
`--rollout-pin-memory` exists but acts only on CUDA.

**What changed (CHANGELOG 152).**

- `ragged_update_inputs` is split into `ragged_update_host` (numpy only: it reads the RolloutStore, gathers, pads and
  builds the CSR legal arrays with `csr_legal_host`) and `ragged_update_device` (every upload, `CSRLegalOnDevice
  .from_host`, the bootstraps, the segment slots and the `gae_fn` closure). `ragged_vtrace_fn` is split the same way.
  The default path calls the halves back to back, so it builds the same tensors in the same order.
- New opt-in flag `ppo_batched.py --learner-uploads` (ragged only; `ppo_ragged` exits without `--async-update`). The
  main thread runs only the host half. It must finish before the next collect reuses the store, so it runs with
  `own=True` and also copies the bootstrap arrays. The main thread then hands the learner job a `DeferredUpdateBatch`.
  The job's first step, on the learner thread and inside the CUDA learner stream where there is one, is `build(device)`:
  it runs the device half and returns the `UpdateBatch` the main thread would have built. `build()` drops the host
  arrays once they are uploaded.
- One update's inputs sit on the device at a time instead of two. Without the flag, the main thread uploads rollout
  k+1's inputs while update k still holds rollout k's.
- With the flag the `[RAGGED]` line ends with `learner_inputs_s` (the learner thread's build time) and TensorBoard
  gets `perf/learner_inputs_s`. The sidecar records `training_batched_scheduler.learner_uploads: true`
  (informational). It is not a resume option, so a run can be resumed with or without it. `bench_combined.py` parses
  the new field.
- The CPU actor (section 1) was reverted, so the main thread still runs the rollout's policy forwards on MPS. The
  flag takes only the update-input copies off it.

**Gates (`tools/tests/test_learner_uploads.py`). All pass on this Mac (7 tests, 16 subtests).**

- `DeferredUpdateBatch.build()` equals the main-thread `UpdateBatch` from `ragged_update_inputs`, tensor by tensor and
  bitwise: R, boot, forward groups, real_rows, the CSR legal rows densified at widths 32, 64 and 512, `slot_gid`,
  and `gae_fn` / `vtrace_fn` outputs on the same random inputs. This holds with and without privileged observations,
  padding rows and V-trace (both ratio modes), on the CPU and on MPS.
- One `run_ppo_update` from each (CPU, with and without the privileged critic) gives bitwise equal parameters, critic
  and every non-timing logged scalar.
- The host half survives the next collect: after the store is cleared and refilled and the batch's bootstrap
  arrays are overwritten, `build()` still produces the original tensors.
- Trainer gates (opt-in; run with `POLYVISION_TEST_INIT` set to the s11 checkpoint, CPU, 8 slots, 4 iterations,
  `POLYVISION_RAGGED_PARAM_DIGEST=1`):
  - the serial reference with the flag equals the serial reference without it;
  - threaded `--async-update --learner-uploads` equals the serial reference without the flag.
  The comparison covers every checkpoint (weights, critic, Adam, RNG states, scheduler counters), every non-timing
  TensorBoard scalar, and every update's acting and learner-start parameter digests. Only the informational sidecar
  key differs. The threaded run overlapped every update but the last with the next collect, and printed
  `learner_inputs_s` for every update. Both gates ran plain and with `--vtrace --ragged-update-rows -1`.
- Default path against the parent commit (a `git archive` copy of `9a3a2531`; scratch check
  `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/lu/default_vs_head.py`): sync, threaded async, and
  threaded async with `--vtrace --ragged-update-rows -1` give 156, 156 and 172 compared items and 0 differences.
- Existing suites: `test_ragged_update`, `test_ragged_async`, `test_ragged_decoupled`, `test_gae_ragged`,
  `test_batched_sidecar`, `test_ragged_resume`, `test_ragged_ideas_combined`, `test_adv_filter`,
  `test_ragged_pipeline` and `test_ppo_update_extraction` give 48 passed, 29 skipped (trainer gates that need
  `runs/init/allfeat_1m`) and 1 failed. The failure is `test_ragged_update::test_padded_rows_equal_unpadded`, which
  fails the same way on the parent commit (section 2).

**Measured (diagnostic).** Paired, alternating A/B with the bench lock held: the order flips each round, and each run
is 1 warm-up iteration plus 3 measured iterations at a fixed 3 epochs. The setup is ragged all-on `--async-update`,
512 slots / 4 shards, MPS learner, as at the top of this page; the "on" arm adds `--learner-uploads`. Time-weighted
SPS is the measured rows divided by the measured iteration wall time. The other columns are means per measured
iteration: `inputs` is the main thread's update-input time (`inputs_s`), `learner` the learner thread's build time
(`learner_inputs_s`). Dropbox, Messages and Spotlight kept the 1-minute load at 5-6.5 during this session, so the
first rounds waited for the load limit and the later ones ran with it raised to 7.5.

Update-bound (no advantage filter), 4 pairs, seeds 30700-30703:

| seed | SPS off | SPS on | ratio | inputs s off / on | learner s on | update s off / on | rollout s off / on |
|---|---|---|---|---|---|---|---|
| 30700 | 149 | 182 | 1.22 | 1.71 / 0.51 | 0.45 | 30.6 / 24.2 | 20.5 / 17.5 |
| 30701 | 127 | 155 | 1.22 | 2.51 / 0.42 | 0.47 | 35.6 / 28.2 | 25.5 / 20.3 |
| 30702 | 156 | 170 | 1.09 | 1.08 / 0.83 | 0.55 | 28.9 / 26.3 | 19.9 / 18.5 |
| 30703 | 174 | 176 | 1.01 | 1.42 / 0.64 | 0.46 | 25.9 / 25.3 | 17.8 / 18.8 |
| **mean** | 151.3 | 170.6 | **1.14** (spread 1.01-1.22) | 1.68 / 0.60 | 0.48 | 30.2 / 26.0 | 20.9 / 18.8 |

Rollout-bound (with `--adv-filter-quantile 0.75 --adv-filter-min 0.01` in both arms), 8 pairs, seeds 30700-30707:

| | SPS off | SPS on | ratio | inputs s off / on | learner s on | update s off / on | rollout s off / on |
|---|---|---|---|---|---|---|---|
| **mean** | 343.7 | 351.3 | **1.03** (spread 0.92-1.15; 4 of 8 pairs gained) | 1.06 / 0.60 | 0.45 | 6.1 / 5.8 | 12.2 / 12.4 |

- **The main thread's input time fell by 0.5-1.1 s per iteration** (median 1.60 to 0.47 s update-bound, 1.06 to
  0.71 s rollout-bound). The learner thread pays 0.41-0.55 s for the uploads, now off the critical path.
- **What stays on the main thread is the host gather itself**, 0.2-1.25 s per iteration: numpy fancy indexing of
  about 4.5k rows of observations and privileged observations, plus the CSR copies that `own=True` needs. It must
  finish before the next collect reuses the store. Moving it as well would need a double-buffered RolloutStore, so
  the collect can write one store while the learner gathers from the other.
- **Update-bound, every pair gained (+1% to +22%, mean +14%).** That is more than the 1.1 s saved on the main
  thread. The overlapped update (30.2 to 26.0 s) and the rollout's policy forwards (11.1 to 9.8 s) were both faster.
  A plausible cause is that only one update's inputs now sit on the 4 GB Radeon at a time, where before the main
  thread uploaded rollout k+1's inputs while update k still held rollout k's. The upload calls also no longer queue
  the main thread behind the learner's MPS work. Neither effect was isolated. Pair 30703 gained only 1%, so the size
  of the gain is uncertain.
- **Rollout-bound, no measurable gain (+3%, inside the noise, 4 of 8 pairs lost).** With advantage filtering the
  update is short (6 s), so the uploads were rarely stuck behind it. The 0.5 s saved is about 4% of a 13 s
  iteration, and the run-to-run noise here is larger than that. The task's estimate of +5-20% once rollout-bound did
  not hold, because the host gather (most of `inputs_s` in that regime) still runs on the main thread.

**Verdict.** Kept as an opt-in flag. It is exact (gated bitwise), lowers peak GPU memory, and gave a consistent gain in
the update-bound configuration this Mac runs by default (+14%, every pair positive). It does nothing measurable once
advantage filtering makes the run rollout-bound. A follow-up with more effect there is a double-buffered RolloutStore
that also moves the host gather off the main thread.

Raw results (scratch, not committed):

- update-bound A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/lu/ab_plain.jsonl`;
- rollout-bound A/B: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/lu/ab_advf.jsonl`;
- the driver: `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/lu/ab.sh`, and the summary script
  `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/lu/summ.py`.

## 4. Size env parallelism to the hardware (shards, lanes, torch threads): re-tuned, tooling kept, no pipeline code

**Technique (paper).** Ataraxos sizes its simulator to saturate the device it runs on: 1536 environments per GPU,
202 plies per iteration, about 5M transitions per iteration over 16 GPUs, and its environment profiler targets about
10M state updates per second. The point is not a particular number but that the amount of parallel simulation is
chosen for the hardware, not carried over from another machine.

**Where it stood.** The knobs already exist: slots and shards (`bench_combined.py` cells `CONFIG:N:S`),
`--ragged-pipeline K` with `--ragged-pipeline-min-lanes`, and `--torch-threads`. The README's Mac recommendation
(ragged all-on async, 512 slots / 4 shards) was tuned on Devin's M5 with an update-bound run; on the L4 the big lever
was more shards (32 on `cpu=16`). On this Intel Mac the run is update-bound by default, but with advantage filtering
(section 2) the update shrinks to about 6 s against a 12-14 s rollout and the learner never makes the main thread
wait (`wait_s` 0.0 in every run below), so only the rollout side can move the SPS.

**What changed (CHANGELOG 153).** Tooling only:
- every `bench_combined.py` record carries `cpu_speed_limit_before` / `cpu_speed_limit_after`, the
  `CPU_Speed_Limit` percentage from `pmset -g therm` (100 = not throttled; `None` off macOS), next to
  `load_before` / `load_after`;
- a config suffix `_t<T>` (before `_wide`) replaces the recipe's `--torch-threads 4` with T.

**Protocol.** Ragged all-on `--async-update`, MPS learner, 3 fixed epochs, every cell with
`--adv-filter-quantile 0.75 --adv-filter-min 0.01 --learner-uploads` (the branch's rollout-bound configuration).
Each run is 1 warm-up iteration plus 3 measured iterations from reset; the figure per run is the time-weighted SPS
(measured rows over measured iteration walls). Six rounds (seeds 30710-30715), the cell order rotated and reversed
from round to round, a 45 s cool-down between runs, the bench lock held, and a run starts only once the 1-minute load
is below 4.5. Rounds 0-2 ran 6 cells; rounds 3-5 dropped 768 / 8 and added 512 / 8 with 2 threads. Paired ratios are
against 512 / 4 with 4 threads in the same round. The CPU speed limit was 75-100 when a run started and 22-31 when it
ended in every run: under this load the i9 runs thermally capped at roughly a quarter to a third of its limit, and the
8-shard cells ended lowest (22-25).

| cell (all ragged async + adv filter + learner uploads) | runs | time-weighted SPS per run, median (range) | pooled time-weighted SPS | paired ratio vs 512/4 t4, median (range) | rollout s | update s | policy s / iteration | speed limit at end |
|---|---|---|---|---|---|---|---|---|
| 512 slots / 4 shards, 4 threads (README) | 6 | 317 (259-357) | 312 | 1 | 13.7 | 6.4 | 5.8 | 25-31 |
| 512 / 4, `--torch-threads 2` | 6 | 352 (338-363) | **352** | 1.10 (1.02-1.37), 6 of 6 above | 12.4 | 5.8 | 5.4 | 29-31 |
| 512 / 4, `--torch-threads 6` | 6 | 355 (307-366) | 348 | 1.09 (0.99-1.40), 5 of 6 above | 12.3 | 5.9 | 5.4 | 25-31 |
| 512 / 8 | 6 | 361 (286-378) | 336 | 1.08 (0.85-1.46), 4 of 6 above | 12.0 | 7.0 | 7.0 | 22-25 |
| 512 / 8, `--torch-threads 2` | 3 | 349 (336-350) | 345 | 1.05 (0.98-1.06) | 12.7 | 7.5 | 7.0 | 25 |
| 512 / 4, `--ragged-pipeline 2 --ragged-pipeline-min-lanes 2` | 6 | 328 (311-354) | 328 | 1.06 (0.93-1.21) | 13.4 | 6.3 | 6.1 | 27-29 |
| 768 / 8 | 3 | 305 (299-320) | 308 | 1.06 (0.96-1.16) | 14.2 | 9.5 | 7.7 | 25-27 |

(Rollout, update and policy seconds are medians of the per-run means; all numbers diagnostic. The position of a run
inside its round moved its SPS by about -4% to +3% on average, which the rotation spreads over the cells.)

**What the numbers say.**
- **Nothing here is a large lever on this Mac.** All cells but 768 / 8 sit within about 10% of each other, which is
  the run-to-run noise of this machine (the baseline cell alone ranged 259-357).
- **More shards (8) shortened the rollout (13.7 to 12.0 s) but cost the update and the forwards**: the update grew
  from 6.4 to 7.0 s and the policy forwards from 5.8 to 7.0 s per iteration, because eight shard processes compete
  with the main and learner threads for 16 logical cores that are already thermally capped. Its runs were bimodal
  (two of six at 286-292 SPS, below every 2-thread run). Unlike the L4, where 32 shards on 16 cores was the big win,
  the Intel Mac has no spare cores or thermal headroom to give them.
- **768 slots / 8 shards gave nothing**: more slots mean more open segments and a longer update (9.5 s).
- **Pipelined inference stays within noise** (as in the README's collect-only A/B on the M5): two lanes per shard
  double the forwards, and the main process is still the busiest part of the rollout.
- **Torch threads: 2 and 6 both beat 4**, 2 in every pair. Since the effect is not monotonic, part of it is probably
  the baseline cell's bad luck (its 259 SPS run). Fewer intra-op threads do mean fewer spinning threads beside the
  shards on a throttled CPU, and the 2-thread runs had the tightest spread.

**Verdict.** No pipeline code was needed; the thermal fields and the `_t<T>` suffix stay in `bench_combined.py`.
The Intel Mac recommendation (README) becomes ragged all-on `--async-update`, 512 slots / 4 shards with
`--torch-threads 2` once the run is rollout-bound (advantage filtering on): the highest pooled time-weighted SPS,
every pair above the 4-thread baseline, and fewer cores and less heat than 8 shards, whose per-run median is about the
same but whose spread is about four times as wide. The M5 and L4 recommendations are not changed by this; they were not
re-measured.

Raw results (scratch, not committed):
- `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/tune/ab.jsonl` (all 36 runs, with the speed limits);
- the driver `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/tune/ab.sh` and the summary
  `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/tune/summ.py`.

## 5. Final end-to-end benchmark and the recommended command

**Protocol (diagnostic).** Three cells on this Intel Mac, MPS learner, coach-v1 recipe from `bench_combined.py`,
3 fixed epochs, 1 warm-up plus 3 measured iterations per run, 3 rounds (seeds 30720-30722), cell order rotated and
reversed each round, 45 s cool-down, a run starts only once the 1-minute load is under 5, bench lock held. The figure
per run is the time-weighted SPS over the 3 measured iterations.

- **plain ppo.py**: `bench_combined.py` cell `async:32:1` (ppo.py, async env backend, N = 32 x 128 steps,
  `--shm-privileged-obs`) with `--old-logprob-recompute-mode grouped --no-async-update`. The grouped recompute avoids
  an MPS out-of-memory in the legacy dense recompute. The update runs synchronously because ppo.py's own
  `--async-update` fails on this Mac (see the note below).
- **Devin's best**: cell `ragged_async:512:4`, the README's fastest measured configuration (ragged all-on,
  `--async-update`, 512 slots / 4 shards, 4 torch threads).
- **Devin's best + every kept flag**: cell `ragged_async_t2:512:4` plus `--adv-filter-quantile 0.75
  --adv-filter-min 0.01 --learner-uploads`.

| configuration | time-weighted SPS per run | median | vs plain ppo.py, paired median (range) | vs Devin's best, paired median (range) | rollout s | update s | learner wait s | CPU speed limit start -> end |
|---|---|---|---|---|---|---|---|---|
| plain ppo.py (sync update, N = 32) | 77 / 82 / 75 | 77 | 1 | 0.62x (0.54-0.64) | 38.2 | 15.4 | - | 75->31, 75->33, 75->29 |
| Devin's best: ragged async 512/4 | 123 / 128 / 139 | 128 | 1.61x (1.56-1.86) | 1 | 24.9 | 35.4 | 8.2 | 72->20, 72->22, 89->20 |
| Devin's best + kept flags | 292 / 307 / 287 | **292** | **3.81x (3.73-3.83)** | **2.36x (2.06-2.39)** | 14.8 | 7.0 | 0.0 | 75->25, 75->27, 81->25 |

(Rollout, update and wait seconds are medians of the per-run means over the measured iterations. All numbers
diagnostic.)

**What the numbers say.**
- Devin's best collapses within a run on this Mac. Per-iteration SPS went from 361-426 in the warm-up to 91-99 in
  the last measured iteration, while the CPU speed limit fell to 20-22. The overlapped 3-epoch update grows to ~35 s
  and the rollout waits for it. That is the update-bound regime of sections 2-3.
- With the kept flags the update is ~7 s, the learner never makes the rollout wait, and the last iteration still runs
  at 229-256 SPS. Almost all of the 2.36x comes from advantage filtering (training on a quarter of the rows); the
  learner-thread uploads and 2 torch threads add up to about 10% together (sections 3-4).
- Plain ppo.py is steady at 75-82 SPS, slow but with no overlap to lose.

**Note: ppo.py `--async-update` on this Mac.** With the s11 recipe (`async:32:1`, `--async-update`, MPS), ppo.py stops
at its second or third update with `Pre-update old_logprob invariant failed` (max |diff| 6.8-8.8 against tol 0.02).
With the tolerance raised it fails instead with "Each policy decision requires at least one valid legal action". It
also happened in the design-phase runs on the branch base (before any commit here), so it predates this branch. It
looks like a race between ppo.py's learner thread and the main thread on MPS, but it was not investigated. Devin's
ragged `--async-update` path is not affected (it ran every benchmark here).

**Recommended command.** For a real run today, use only exact changes (no learning effect):

```
POLYVISION_FAST_ENCODER_EXTRA=1 python py_rl/cleanrl/cleanrl/ppo_batched.py \
    --kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool \
    --scheduler ragged --slots 512 --num-envs 512 --num-steps 8 --rows-per-rollout 4096 --shards 4 \
    --num-minibatches 8 --async-update --learner-uploads \
    <the usual coach ppo.py flags: --mps, --trim-legal-padding, --update-epochs 8, --target-kl 0.02, ...>
```

Once a learning A/B (dev-seed win-rate diagnostics against the command above, equal samples) shows advantage
filtering learns as well per sample, use the fastest measured command, which is the one benchmarked as "Devin's best
+ kept flags" (keep the usual flags, with `--torch-threads 2` instead of 4):

```
POLYVISION_FAST_ENCODER_EXTRA=1 python py_rl/cleanrl/cleanrl/ppo_batched.py \
    --kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool \
    --scheduler ragged --slots 512 --num-envs 512 --num-steps 8 --rows-per-rollout 4096 --shards 4 \
    --num-minibatches 8 --async-update --learner-uploads \
    --adv-filter-quantile 0.75 --adv-filter-min 0.01 --torch-threads 2 \
    <the usual coach ppo.py flags: --mps, --trim-legal-padding, --update-epochs 8, --target-kl 0.02, ...>
```

Advantage filtering needs the default `--ragged-minibatch ceil` (it is refused with `--ragged-minibatch fixed` and
`--ragged-update-rows`). On the L4 none of this was measured; keep the README's L4 recommendation (32 shards) and add
`--learner-uploads` there only after an A/B.

Raw results (scratch, not committed): `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/final/ab.jsonl`,
the driver `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/final/run.sh`, the summary
`/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/final/summ.py`, and the failing ppo.py `--async-update`
probe `/private/tmp/claude-501/s/663901826866/scratchpad/ataraxos/final/probe_ppo.jsonl`.

## 6. Learning A/B for advantage filtering (Dec 14, diagnostic)

The question from section 2: does training with the kept flags learn as well per sample?
- **Arms:** A is Devin's best (ragged_async 512/4, 4 torch threads). B is A plus `--adv-filter-quantile 0.75 --adv-filter-min 0.01 --learner-uploads --torch-threads 2`.
- **Shared setup:** same init (coach_s11_1500k), same seed 1, the real recipe (8 epochs, target_kl 0.02), 524k steps per arm, run one after the other on Kevin's Mac (MPS, CPU speed limit mostly 20-35).
- **Env:** record_traces.COACH_ENV plus `POLYVISION_POLYBOTS_MONUMENTS=1` and `POLYVISION_POLYBOTS_DIPLOMACY_TECH=1` (CHANGELOG 155/157).
- **Evaluation:** every 132k checkpoint and s11, against champion_polybots (argmax, Bardur) and rush. Oumaji, dev seeds 5001-5040, both seats, argmax: 80 games per opponent, paired by seed and seat. Folders: `outputs/evaluations/kevin_abfull_*_dev5001x40`.

Results:

| checkpoint | vs champion | paired vs s11 | vs rush | monuments per game (vs champion) |
|---|---|---|---|---|
| s11 (start) | 23.8% | - | 97.5% | 0.01 |
| A 132k | 30.0% | +6.2 ± 6.2 | 98.8% | 0.64 |
| A 264k | 31.2% | +7.5 ± 5.8 | 96.2% | 0.42 |
| A 396k | 23.8% | +0.0 ± 6.2 | 95.0% | 0.44 |
| A 528k | 26.2% | +2.5 ± 6.4 | 93.8% | 0.45 |
| B 133k | 32.5% | +8.8 ± 5.4 | 97.5% | 0.56 |
| B 265k | 18.8% | -5.0 ± 5.6 | 98.8% | 0.54 |
| B 393k | 32.5% | +8.8 ± 6.5 | 96.2% | 0.57 |
| B 526k | 25.0% | +1.2 ± 5.8 | 98.8% | 0.51 |

- **Per sample:** no difference. Averaged over the four checkpoints, A won 27.8% and B 27.2% against the champion. Every checkpoint is within noise of s11 (|paired| < 1.7 SE, and that is before correcting for picking among 8).
- **Per hour:** B is faster. Wall clock was A 2 h 35 min and B 1 h 28 min (1.76x). In the first run without checkpoints it was 2 h 45 min against 1 h 15 min, and B's KL stayed below 0.06 while A spiked to 0.50.
- **Monuments:** both arms now build them (0.4-0.6 per game against s11's 0.01). Win rate did not move.
- **Verdict:** advantage filtering is safe to turn on. It is the same learning per sample in 1.8x less time, from one seed per arm at 80 games per checkpoint. Neither arm beat s11 in 0.5M steps, consistent with every shaped continuation since s11.
