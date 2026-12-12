# Kernel wiring: the vec kernels inside the slot machine

Status: implemented, opt-in, default off (`--kernels all=legacy` is unchanged and runs the oracle's per-slot
`_observe` exactly as before). With every available vec kernel on (`--kernels all=vec`), L1, L3, T0/T1 and the
P7 DEV-episodes check stay bitwise equal to legacy, with **0 fallbacks** on every gate. Every speed number below
is a **diagnostic** measured on the shared 10-core MacBook (load average 5-7 from other agents during the runs).

## What was built

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/wiring.py` (new) | `resolve(flag)`, `ObservePipeline` (the shard-wide observation step), `WiredKernelSet` and the wired legacy kernels (`WIRED_LEGACY`), `policy_seat_move_gen` (PolicySeat with a batched encode), `fallback_report` |
| `pol_env/Tribes/py/batched/slot_machine.py` | `SlotEnv._observe_gen` (yields `("observe", ObsRequest)` when wiring is on, else calls the oracle `_observe`), `SlotEnv._info` (uses the pipeline's privileged vector), snapshot moves through the wired PolicySeat; `SlotMachine.run` answers observe requests; `build_shard(kernels=...)` / `attach_kernels`; `_observe` and `_info` added to `ORACLE_SOURCE_SHA256` |
| `tools/batched/ppo_batched_kernels.py` (new) | ppo_batched.py with `--kernels` vec allowed (see "For the integrator") |
| `tools/batched/eval_slots.py` | `--kernels`: the evaluator's learner `PolicySeat.move` becomes the wired coroutine (a second one-line source transform) |
| `tools/batched/vecenv_parity.py`, `train_equivalence_batched.py` | `--kernels` |
| `tools/batched/bench_vecenv.py` | `--kernels`, and a per-learner-row profile (machine, engine, observe, each kernel, fallbacks) |
| `tools/batched/bench_wiring.py` (new) | trainer SPS matrix (slots x shards x kernels) |
| `pol_env/Tribes/py/tests/test_batched_wiring.py` (new) | flag resolution, wired kernel set, the PolicySeat pin; JVM: a short L3 with `all=vec` and a 0.1% fallback ceiling |
| `tools/tests/test_train_equivalence_batched.py` | `test_t0_vec_kernels`, `test_t1_vec_kernels`, `test_t1_vec_kernels_two_shards`, `test_t1_vec_kernels_champion_pairsafe` |

Not edited: `kernels/__init__.py`, `CHANGELOG.md`, `scheduler.py`, `rollout_store.py`, `ppo_batched.py`, any
oracle file, any kernel module.

## How it works

**Flag.** `--kernels` / `POLYVISION_BATCHED_KERNELS` (kernels/__init__.py syntax). `wiring.resolve` imports
`kernels/legacy.py` and then the vec modules (they self-register; there is no autoload hook in
`kernels/__init__.py`), and downgrades `vec` to `legacy` for every component without a registered vec kernel.
So `all=vec` means "every available vec kernel": catalog, base_obs, privileged, pbx.{units, cities, territory,
terrain, opponent, actions}. Legal features (47 + 4), pbx.threat and pbx.memory stay legacy. Reward, unit ids,
rush, champion and snapshot are not part of the observation and are untouched. Wiring is active when at least one
encode component is `vec`; shard processes read the environment variable, so `--shards S` works unchanged.

**Batched observation points.** The oracle's `_observe` (translate + `polybots_extra.attach` + `encode`) runs
inline per slot. With wiring on, `SlotEnv._observe_gen` yields `("observe", ObsRequest(turn, turns_ended,
encoder, memory, game, want_priv))` instead. League snapshot opponents and the evaluator's learner do the same
through `wiring.policy_seat_move_gen` (PolicySeat._move line for line, pinned by `POLICY_SEAT_MOVE_SHA256`).
`SlotMachine.run` holds observe requests while any slot still has an engine move to play (observing reads the
state, so waiting changes nothing), then answers all of them with one `ObservePipeline` call. One call:

1. `EngineBatch.fetch()` once; per slot `ab.translate` (still needed: the step reads `tr.legal` and
   `arena_index`, the reward reads `tr.obs` / `tr.legal`, the infos read stars and counts).
2. Groups the requests by encoder settings (`CatalogSpec` + `BaseObsConfig` from the wrapper), then per group runs,
   through `KernelSet.run` (per-slot legacy fallback where a vec kernel says not ok):
   catalog -> base_obs -> legal_features -> the 8 pbx groups -> privileged (learner slots only).
3. Rebuilds exactly what `_observe` leaves: the Translation, an `Encoded` (vec, ids int64[512], valid,
   feats float32[512,161], `id_to_raw` in translation order, `queued`), the wrapper fields `encode` writes, and the
   privileged vector. `SlotEnv._info` uses that vector only when the oracle would compute it at the same state
   (learner to move, the same `_turn`), otherwise it runs the oracle `_info`. Same keys, same order.

**Legacy pieces without a full encode.** The registry's legacy kernels (`kernels/legacy.py`) copy slices of a full
legacy encoding, which would defeat the purpose. `WiredKernelSet` replaces them, for the choice and for the
fallback, by kernels that compute one component from the slot's own translation with the code `encode` and
`attach` run: the encoder's mapping (`fast_encoder.legal_mapping` or the wrapper's), the fast or slow observation
vector (base columns), the fast or slow legal features (columns 0-50), and each group's `compute` on a shared
`polybots_extra.Ctx` (so threat and memory run once per observation, with the slot's memory dict). Stateful vec
groups (terrain, territory, opponent) decide `ok` before touching memory (M5e), so a fallback slot updates its
memory once.

**Interface quirks handled** (from each kernel's doc): the catalog returns variable-length parts
(`run_catalog` / `assemble_legal`); `pbx.actions` computes rows in translate order and gathers by `raw_row`;
`pbx.cities` re-translates move rows and gathers by `raw_row`; `pbx.units` cuts the per-output-row CSR to `sel`;
base_obs / privileged read `turns` from `ctx.extras["turns"]`; the M5e groups read `extras["turns_ended"]`,
`extras["pbx_memory"]` and `extras["engine_names"]`. The vec catalog never produces village-capture `queued`
units (it refuses every slot when a village rule is on), so `queued` is empty for vec-catalog slots, as legacy's.
`polybots_extra.compute_all`'s non-finite check is reproduced on the pbx block.

**Eligibility.** Only wrappers with the certified layout (polybots_extra on, unit status on, fog memory off,
obs 22423, 161 legal columns, 512 legal slots) use the pipeline. An older snapshot without extras, or a
unit-safety seat, keeps the legacy inline path.

## Gates (all with `--kernels all=vec`)

| gate | what | result |
|---|---|---|
| L1 smoke / edge / full | `slot_replay.py` vs recorded legacy episodes (traces from the batched-D worktree), 40 slots | 3,896 / 3,721 / 89,744 comparisons, **0 mismatches**; full: 18,394 pipeline observations, 0 fallbacks |
| L1 live | 400 fresh legacy games (seeds 31000+) | 92,248 comparisons, 0 mismatches; 18,985 observations, 0 fallbacks |
| L3, 1 shard, N=8 | `vecenv_parity.py` vs AsyncVectorEnv of legacy envs, obs / rewards / flags / whole info dict every step, global RNG leak check | league 300 steps, 68 episodes (snapshot 20, champion 34, rush 14), 3,605 observations; champion_shm 250 steps, 122 episodes, 2,076 obs; rush_padded 60 steps, 36 episodes, 506 obs: **all OK, no RNG leak, 0 fallbacks** |
| L3, 2 shards, N=8 | the same through `ShardedVecEnv` | identical counts, all OK, 0 fallbacks |
| L3 with `POLYVISION_FAST_ENCODER_EXTRA=1` | league 150 steps (both sides on the M5a fast encoder) | OK, 31 episodes, 1,828 observations, 0 fallbacks |
| T0 / T1 | `test_train_equivalence_batched.py`: ppo.py (async) vs the batched trainer with all=vec, N=4, 384 steps, checkpoints + resume bundle + sidecar + scalars | **8 passed** (the 4 legacy tests and the 4 new vec tests: T0, T1, T1 2 shards, T1 champion pairsafe); a direct T1 vec run: PASS, 3,006 items bitwise equal, 18 games |
| P7 DEV episodes | `eval_slots.py --kernels all=vec`, DEV seeds 1-20, both seats, rush + champion_polybots, argmax, 8 slots | allfeat 1M: **80/80 rows identical**, 8,167 learner observations, 0 fallbacks; s11 1.5M: **80/80 identical**, 7,017 observations, 0 fallbacks. Diagnostic, not canonical |
| regression, legacy path | test_batched_slot_machine (incl. the oracle pin with `_observe` / `_info`), eval_slots, vecenv_parity (L3 + L6), snapshot, shards, wiring | 26 passed, 2 skipped (opt-in long L1 sets) |

Fallback rate: 0 of every count above for every encode component (ceiling 0.1%).

Rerun:

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
python tools/batched/vecenv_parity.py --num-envs 8 --kernels all=vec [--shards 2]
POLYVISION_BATCHED_KERNELS=all=vec python tools/batched/slot_replay.py --trace-set <dir> --slots 40
POLYVISION_RUN_BATCHED_EQUIV=1 python -m pytest tools/tests/test_train_equivalence_batched.py
python tools/batched/eval_slots.py --kernels all=vec --model-path <ckpt> --opponents rush champion_polybots \
    --seed-start 1 --seeds 20
POLYVISION_RUN_JAVA_TESTS=1 python -m pytest pol_env/Tribes/py/tests/test_batched_wiring.py
```

## Speed (diagnostic)

### Env only (`bench_vecenv.py --config league`, coach mix, random legal actions)

Env steps/s (learner rows/s). Steps per config: 40 (N=32), 15 (N=128), 6 (N=512) after 3 warm-up steps, so
expect 10-20% noise.

| N | shards | legacy | vec | vec / legacy |
|---|---|---|---|---|
| 32 | 1 | 165 | 257 | 1.55x |
| 32 | 2 | 243 | 299 | 1.23x |
| 32 | 4 | 407 | 375 | 0.92x |
| 128 | 1 | 158 | 321 | 2.03x |
| 128 | 2 | 266 | 439 | 1.65x |
| 128 | 4 | 453 | 565 | 1.25x |
| 512 | 1 | 230 | 326 | 1.41x |
| 512 | 2 | 342 | 565 | 1.65x |
| 512 | 4 | 530 | 842 | 1.59x |
| 512 | 1, `FAST_ENCODER_EXTRA=1` | 450 | 626 | 1.39x (2.7x over the default legacy) |

The gain grows with the width of the observation batch (slots per pipeline call: 5.6 at N=32, 18 at N=128,
65 at N=512 in one shard; it shrinks with more shards, since each shard holds N/S slots). At N=32 with 4 shards
the batches are ~4 slots, where the vec kernels' fixed numpy cost per call dominates.

### Trainer SPS (`bench_wiring.py`, `--mps --async-update`, coach mix from allfeat 1M, 4096 samples/iteration)

ppo.py's `sps_now`, median of iterations 2-4 (iteration-to-iteration spread is about ±25%, partly because games get
longer as they progress; every configuration starts from the same seed, so the pairs are matched).
T = 4096 / N (128, 32, 8).

| N | shards | legacy SPS | vec SPS | vec / legacy | update s (legacy / vec) |
|---|---|---|---|---|---|
| 32 | 1 | 123 | 158 | 1.28x | 4.3 / 5.6 |
| 32 | 2 | 215 | 237 | 1.10x | 3.0 / 3.1 |
| 32 | 4 | 251 | 369 | 1.47x | 2.9 / 2.3 |
| 128 | 1 | 248 | 258 | 1.04x | 4.1 / 4.5 |
| 128 | 2 | 297 | 334 | 1.12x | 3.7 / 3.9 |
| 128 | 4 | 320 | 329 | 1.03x | 3.8 / 5.0 |
| 512 | 1 | 234 | 348 | 1.49x | 4.0 / 7.5 |
| 512 | 2 | 326 | 520 | 1.60x | 3.4 / 3.4 |
| 512 | 4 | 402 | 515 | 1.28x | 5.0 / 6.7 |

With `POLYVISION_FAST_ENCODER_EXTRA=1` (the M5a fast encoder, which legacy and the wired legacy pieces both use):

| N | shards | legacy SPS | vec SPS | vec / legacy | vs the default legacy row above |
|---|---|---|---|---|---|
| 512 | 1 | 418 | 550 | 1.32x | 2.35x (234 -> 550) |
| 512 | 2 | 524 | 621 | 1.19x | 1.90x (326 -> 621) |

The rollout is the bottleneck in every run (the async update takes 3-7 s of a 10-30 s iteration). Best observed:
621 SPS (N=512, 2 shards, vec + FAST_ENCODER_EXTRA) and 520 without the fast encoder, against 402 for the best
default-legacy configuration (N=512, 4 shards) and 205-279
for M1's async / multigame trainers at N=32. The plan's 1.3x acceptance gate is met at N=512 (1.49x / 1.60x with
1 / 2 shards) but not at N=128; the default stays `all=legacy` (a human decision).

### What remains per learner row

`bench_vecenv.py` profile, N=512, 1 shard, all=vec (ms of CPU per learner row; the profile counts the
observations of league-snapshot opponents too: 1.34 observations per learner row):

| part | ms / row |
|---|---|
| slot machine total | 2.96 |
| engine steps | 0.02 |
| observation pipeline | 1.28 |
| - translate (legacy, per slot) | 0.38 |
| - legal features 47 + 4 (legacy, wrapper slow path) | 0.30 |
| - pbx.threat (legacy) | 0.18 |
| - pbx.memory (legacy) | 0.13 |
| - all vec kernels together (catalog 0.005, base_obs 0.02, units 0.04, cities 0.02, territory 0.04, terrain 0.04, opponent 0.02, actions 0.02, privileged 0.04) | 0.24 |
| outside the pipeline (opponents, reward, combat states, bookkeeping) | ~1.7 |

A cProfile of N=128 (inflated by the profiler, but the proportions hold) puts the non-observation time in the
champion's `move_game` (about 40% of it), the league snapshot's network forward (`SnapshotOpponent.act`, ~25%),
the env's step body and `CombatReward.step` (~10%) and `_combat_states` (~6%). With
`POLYVISION_FAST_ENCODER_EXTRA=1` the legal-feature piece drops from 0.30 to 0.12 ms and translate to 0.22 ms
(machine total 1.54 ms per row).

Next levers, in order: legal features 47 + 4 as a vec kernel (M5d) or at least `FAST_ENCODER_EXTRA=1` in the
batched recipe (certified by M5a); translate (needed until the reward, `chosen` and the infos read arrays);
threat (M5f) and memory (M5g); then the opponents (batched champion `pairsafe`, grouped snapshots, M6).

## For the integrator

- **ppo_batched.py** still refuses vec kernels (`prepare`: the three lines after `choice = parse_flag(ns.kernels)`).
  Dropping them is the only change needed; `--kernels` already flows to `POLYVISION_BATCHED_KERNELS`, which every
  shard reads. Until then `tools/batched/ppo_batched_kernels.py` is the launcher (used by the T0/T1 vec tests and
  the trainer benchmark).
- `kernels/__init__.py` has no autoload hook; `wiring.load_vec_kernels` imports `kernels/legacy.py` first, then
  the vec modules, so M2's legacy kernels keep owning the registry's legacy entries (otherwise the vec modules'
  stand-in legacy kernels would win, which broke `test_legacy_kernels_reproduce_the_slot_encoding` when the vec
  modules were imported first).
- The ragged scheduler (parallel work) drives the same `SlotMachine.run`; observe requests are answered there, so
  it gets the wiring as long as it keeps calling `run` (or answers `("observe", ...)` with `machine.observer`).

## Changelog note (to fold into CHANGELOG.md)

> Batched pipeline kernel wiring: `--kernels` / `POLYVISION_BATCHED_KERNELS` now runs the vec kernels (catalog,
> base_obs, privileged, pbx units / cities / territory / terrain / opponent / actions) over every waiting slot
> of a shard per tick, with per-slot legacy fallback; legal features, threat and memory stay legacy. Opt-in,
> default `all=legacy` (unchanged path). Bitwise equal to legacy with every available vec kernel on (L1, L3,
> T0/T1, P7), 0 fallbacks. No change to the environment, observation, action space, reward or network; no
> contract bump.

## Incomplete

- ppo_batched.py itself does not accept vec kernels yet (see above).
- Legal features 47 + 4, threat and memory have no vec kernel; translate still runs per slot.
- Snapshot opponents in `grouped` mode go through the wired coroutine, but that combination (`--snapshot-batch
  grouped` + vec) was not gated separately (L3 league ran batch1; T1 ran with the league off).
- The env-only benchmark's sharded profile counts the reset's observations too (shard counters cannot be zeroed
  remotely); the in-process numbers do not.
- Small observation batches (few slots per call: many shards, or the tail of opponent turns in lockstep) lose
  much of the gain; the ragged scheduler should widen them.
- Pre-existing test-order issue (not from this change): running `test_batched_spec.py` (it clears the kernel
  registry) before `test_batched_base_obs.py` in one pytest process, after another file imported `base_obs`, fails
  two base_obs dispatch tests ("no vec kernel registered"). Each file passes alone and in alphabetical order.
  `test_batched_wiring.py` restores the registry and module table it found, and `wiring.load_vec_kernels`
  re-registers vec kernels after such a clear.
