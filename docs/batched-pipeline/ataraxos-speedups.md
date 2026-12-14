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
  processes, the main thread's encoding and forwards, the learner thread's Python and GIL time. The 8 GB Radeon's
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
