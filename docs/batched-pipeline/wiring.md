# Kernel wiring: the vec kernels inside the slot machine

Status: implemented, opt-in, default off (`--kernels all=legacy` is unchanged and runs the oracle's per-slot
`_observe` exactly as before). `--kernels all=vec` now runs a vec kernel for **every** encode component (catalog,
base_obs, legal features 47 + 4, the 8 pbx groups including threat and memory, privileged), with a per-slot
legacy fallback. With it, L1, L3 (1 and 2 shards), forced-fallback L3, T0/T1 and the P7 DEV-episodes check stay
bitwise equal to legacy, with **0 fallbacks** on every coach-v1 gate. Every speed number below is a **diagnostic**
measured on the shared 10-core MacBook (other agents running, load average 3-6). Run-to-run noise is about **2x**
(two env-only runs doing identical vec work differed 2x in every timer), so only large ratios mean anything.

## What was built

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/wiring.py` | `resolve(flag)`, `ObservePipeline` (the shard-wide observation step, one per shard, owning that shard's `MemoryBank`), `WiredKernelSet` (per-pipeline fallback counts) and the wired legacy kernels (`WIRED_LEGACY`, bank-aware for the stateful pbx groups), `policy_seat_move_gen` (PolicySeat with a batched encode), `RowTranslation` (PolicySeat without translate), `fallback_report` |
| `pol_env/Tribes/py/batched/slot_machine.py` | `SlotEnv._observe_gen` (yields `("observe", ObsRequest)` when wiring is on, else calls the oracle `_observe`), `SlotEnv._info` (uses the pipeline's privileged vector), snapshot moves through the wired PolicySeat; `SlotMachine.run` answers observe requests; `build_shard(kernels=...)` / `attach_kernels` |
| `pol_env/Tribes/py/batched/kernels/legacy.py` | `AutoLegacy`: one registered legacy kernel per encode component that picks, per call, the bank-aware M5g kernel (bank mode, stateful group), M2's copy kernel (`ctx.games` holds encodings) or the vec module's stand-in (the encoder is taken from the slot env when `extras` lacks it). The registry no longer depends on import order |
| `pol_env/Tribes/py/batched/kernels/catalog.py` | village rules / unit-2 backtrack rule ON: per-slot gates instead of refusing every slot (see "Village rules ON") |
| `py_rl/cleanrl/cleanrl/ppo_batched.py` | the vec refusal in `prepare` is gone: `--kernels all=vec` works from the trainer directly (flows to `POLYVISION_BATCHED_KERNELS`, which every shard reads) |
| `tools/batched/ppo_batched_kernels.py` | now a thin alias of `ppo_batched.main` (kept for older commands) |
| `tools/batched/forced_fallback.py` (new) | forced-fallback L3: wraps every vec kernel so it refuses every second slot (`half`) or every slot (`all`) |
| `tools/batched/eval_slots.py`, `vecenv_parity.py` (+ `rush_villages` config), `train_equivalence_batched.py` | `--kernels`; the T0/T1 vec tests run `ppo_batched.py --kernels` directly |
| `tools/batched/bench_vecenv.py` | `--kernels`, per-learner-row profile (machine, engine, observe, translate, each kernel, translations per row, fallbacks; the pipeline's own counts are reset after the env reset, in-process shard only) |
| `tools/batched/bench_wiring.py` | trainer SPS matrix (slots x shards x kernels x `--fast-encoder 0/1/both`) through `ppo_batched.py` |
| tests | `test_batched_wiring.py` (flag resolution, registry order independence, bank mode, PolicySeat pin; JVM: L3 rush all=vec with 0 fallbacks, L3 league with lazy translate, forced fallback half / all), `test_batched_spec.py` (restores the registry it clears), `test_batched_pbx_memory.py`, `test_batched_catalog.py` (village / backtrack gates), `tools/tests/test_train_equivalence_batched.py` (T0 / T1 / T1 2 shards / T1 champion pairsafe with all=vec) |

Not edited: `kernels/__init__.py`, `CHANGELOG.md`, `scheduler.py`, `ppo_ragged.py`, `opponents/`, champion code, any
oracle file, the vec kernel modules other than the catalog's gates.

## How it works

**Flag.** `--kernels` / `POLYVISION_BATCHED_KERNELS` (kernels/__init__.py syntax). `wiring.resolve` imports
`kernels/legacy.py` and then the vec modules (they self-register; there is no autoload hook in
`kernels/__init__.py`) and downgrades `vec` to `legacy` for any component without a registered vec kernel; `all=vec`
now resolves to vec for all 12 encode components. Reward, unit ids, rush, champion and snapshot are not part of the
observation and are untouched. Wiring is active when at least one encode component is `vec`; shard processes read
the environment variable, so `--shards S` works unchanged.

**Batched observation points.** The oracle's `_observe` (translate + `polybots_extra.attach` + `encode`) runs
inline per slot. With wiring on, `SlotEnv._observe_gen` yields `("observe", ObsRequest(turn, turns_ended,
encoder, memory, game, want_priv, role, need_tr))` instead. League snapshot opponents and the evaluator's learner
do the same through `wiring.policy_seat_move_gen` (PolicySeat._move line for line, pinned by
`POLICY_SEAT_MOVE_SHA256`). `SlotMachine.run` holds observe requests while any slot still has an engine move to
play, then answers all of them with one `ObservePipeline` call:

1. `EngineBatch.fetch()` once; `ab.translate` per slot whose requester needs the Translation (the learner's
   SlotEnv, see "Translate"); PolicySeat requests skip it when every encode component is vec.
2. Groups the requests by encoder settings (`CatalogSpec` + `BaseObsConfig` from the wrapper), then per group runs,
   through `KernelSet.run` (per-slot legacy fallback where a vec kernel says not ok):
   catalog -> base_obs -> legal_features (51 columns) -> the 8 pbx groups -> privileged (learner slots only).
3. Rebuilds exactly what `_observe` leaves: the Translation, an `Encoded` (vec, ids int64[512], valid,
   feats float32[512,161], `id_to_raw` in translation order, `queued`), the wrapper fields `encode` writes, and the
   privileged vector. `SlotEnv._info` uses that vector only when the oracle would compute it at the same state.

**Memory bank (M5g).** When any stateful pbx group (memory, terrain, territory, opponent) is vec, the pipeline
owns one `MemoryBank(G, roles=2)` per shard and passes it as `ctx.extras["pbx_bank"]` with `ctx.extras["pbx_role"]`
(int64[G]: 0 the learner, 1 a league snapshot seat, -1 a seat without memory or a slot outside the selection);
`extras["pbx_memory"]` is then absent, so terrain / territory / opponent run in bank mode. Row (role, slot) belongs
to the seat's memory dict: the oracle starts a game with a new dict (`_pbx_memory = {}`, a new PolicySeat or
`seat.reset()`), and a new dict resets the row, so the bank resets exactly when the legacy memory does (retried
starts included). The memory group's once-per-turn-object guard is reproduced with `bank.mark` / the observed
sequence. A fallback slot of a stateful group runs the bank-aware legacy kernel: export the group's state from the
bank, run the oracle `compute` on the slot's own translation, import the state back and mark it observed.

**Legacy pieces without a full encode.** The registry's M2 legacy kernels copy slices of a full legacy encoding,
which would defeat the purpose. `WiredKernelSet` replaces them, for the choice and for the fallback, by kernels
that compute one component from the slot's own translation with the code `encode` and `attach` run (the encoder's
mapping, the fast or slow observation vector, the fast or slow legal features, each pbx group's `compute`).
`WiredKernelSet.stats` holds this pipeline's own call / slot / fallback counts; `kernels.STATS` is process-wide,
so `ObservePipeline.report`, `fallback_report(stats)` and the tests read the pipeline's counts and do not depend
on test order.

**Translate (task 4).** 0.15-0.35 ms per learner row; at N=512 in one shard it is the largest piece of the
observation step (0.18 of 0.46 ms). No *kernel* reads the translated list any more (they read the engine tick and
the LegalCSR), but the learner's SlotEnv (oracle code, pinned by `ORACLE_SOURCE_SHA256`) reads the Translation
after the encode: `tr.legal[raw]` (the chosen action dict: its type drives deferred captures and the decision
counter, and it goes to the reward), `tr.arena_index`, `tr.obs` / `tr.legal` (`CombatReward.step(post, chosen,
legal, start_obs, ...)` works on the dicts), `tr.unmapped` (counters) and `tr.obs["unit"]` (first contact). Those
consumers cannot take a LegalCSR without re-expressing the reward and the step on arrays, so **the learner keeps
its translate**. PolicySeat (league snapshot opponents, the evaluator's learner) reads only whether `tr.legal` is
empty and `tr.arena_index[raw]`, so when every encode component is vec its request carries `need_tr=False` and
the answer carries a `RowTranslation` built from the CSR (`arena_index` = the CSR rows' engine moves, `id_to_raw` =
gid -> CSR position). A fallback of any component builds the real translation on demand (`SlotObs.tr` is lazy)
and that slot takes the translated path. Exactness: the catalog's rows are certified equal to the translated
legal actions (the wiring raises when a translated slot's CSR row is not one); an empty CSR gives the heuristic
move, as an empty `tr.legal` or an all-false `valid` does in legacy; L3 league, L1 and P7 (whose learner is a
PolicySeat) stay bitwise. Measured: 1.0 translations per learner row with all=vec at 1.34-1.37 observations per
row (league coach mix), against one per observation before (-27% translate). `POLYVISION_BATCHED_LAZY_TRANSLATE=0`
turns it off.

**Village rules ON.** Coach v1 runs with the wrapper's village rules and the unit-2 backtrack rule off. With them
on, the vec catalog used to refuse every slot. It now refuses only where a rule can act: the village rules act
when the viewer owns fewer than 2 cities **and** a visible uncaptured village exists (the wrapper's forced
captures, forced moves and progress moves all need a position in `_get_visible_uncaptured_village_positions`; the
gate uses every explored village tile, a superset); the backtrack rule acts only at turn counts 1 and 2. Every other
slot's list (and its empty `queued`) is the rules-off list. Only the catalog falls back on those slots; the other
components stay vec.

**Interface quirks handled** (from each kernel's doc): the catalog returns variable-length parts
(`run_catalog` / `assemble_legal`); `pbx.actions` computes rows in translate order and gathers by `raw_row`;
`pbx.cities` re-translates move rows and gathers by `raw_row`; `pbx.units` cuts the per-output-row CSR to `sel`;
base_obs / privileged read `turns` from `ctx.extras["turns"]`; the M5e groups read `extras["turns_ended"]` and
`extras["engine_names"]`; legal features read `extras["legal_feature_tables"]`. `polybots_extra.compute_all`'s
non-finite check is reproduced on the pbx block.

**Eligibility.** Only wrappers with the certified layout (polybots_extra on, unit status on, fog memory off,
obs 22423, 161 legal columns, 512 legal slots) use the pipeline. An older snapshot without extras, or a
unit-safety seat, keeps the legacy inline path.

## Gates (all with `--kernels all=vec`, every component vec)

| gate | what | result |
|---|---|---|
| L1 smoke / edge / full | `slot_replay.py` vs recorded legacy episodes (traces from the batched-D worktree), 40 slots | 3,896 / 3,721 / 89,744 comparisons, **0 mismatches**; full: 18,394 pipeline observations (14,424 translations), 0 fallbacks |
| L3, 1 shard, N=8 | `vecenv_parity.py` vs AsyncVectorEnv of legacy envs: obs / rewards / flags / whole info dict every step, global RNG leak check | league 300 steps, 68 episodes (snapshot 20, champion 34, rush 14), 3,605 observations (2,412 translations); champion_shm 250 steps, 122 episodes, 2,076 obs; rush_padded 60 steps, 36 episodes, 506 obs: **all OK, no RNG leak, 0 fallbacks** |
| L3, 2 shards, N=8 | the same through `ShardedVecEnv` | identical counts, all OK, 0 fallbacks |
| forced-fallback L3, N=8 | `forced_fallback.py`: every vec kernel refuses every second slot (`half`) or every slot (`all`); the wired / bank-aware legacy kernels redo them | rush_padded half (253 of 506 per component) and all (506/506); league half (~1,148 of 2,296) and all (2,296/2,296), 45 episodes; champion_shm half (~623 of 1,245), 72 episodes: **all OK, no RNG leak**, bank mode on |
| village rules ON | `vecenv_parity --config rush_villages` (village rules + backtrack ON), N=8 | max 30 turns, 200 steps, 26 episodes: OK, catalog fallback **374 / 1,608 (23%)** (was 1,204 / 1,608 = 75% with the cities-only gate, 100% before); max 12 turns, 300 steps, 59 episodes: OK, catalog 769 / 2,430 (32%); every other component 0 |
| T0 / T1 | `test_train_equivalence_batched.py`: ppo.py (async) vs the batched trainer, now `ppo_batched.py --kernels all=vec` directly, N=4, checkpoints + resume bundle + sidecar + scalars | **8 passed** (4 legacy, 4 vec: T0, T1, T1 2 shards, T1 champion pairsafe); the vec tests now also read the candidate log and require `observer_on` = every slot in every shard and 0 fallbacks (e.g. T0: 4/4 slots, 400 observes, 4,800 component slots, 0 fallbacks) |
| P7 DEV episodes | `eval_slots.py --kernels all=vec`, DEV seeds 1-20, both seats, rush + champion_polybots, argmax, 8 slots (diagnostic, not canonical) | allfeat 1M: **80/80 rows identical**, 8,167 learner observations, 0 fallbacks; s11 1.5M: **80/80 identical**, 7,017 observations, 0 fallbacks |
| unit + JVM suite | every `pol_env/Tribes/py/tests/test_batched_*.py` and `tools/tests/test_batched_*.py` file, the ragged tests and `test_train_equivalence_batched.py` in **one** pytest process, `POLYVISION_RUN_JAVA_TESTS=1 POLYVISION_RUN_BATCHED_EQUIV=1`, champion weights set | at the review-fix commit: **223 passed, 3 skipped** (long L1 sets / unrecorded edge traces), 0 failed; includes the lazy-translate L3 test (now requires a snapshot seat), the league forced-fallback test (lazy-translate fallback), the rush_villages L3 test and `RaggedFlagTest` |

Evidence note: the earlier filed logs for P7, forced fallback and the first suite run predate the lazy-translate
commit (06a7c5f4), and the suite rerun after ae114205 skipped the JVM tests. The suite row above is a full rerun with
JVM and equivalence tests at the review-fix commit; the L3 league N=8 row was rerun there too (300 steps: 68
episodes, 3,605 observations, 2,412 translations, 0 fallbacks, OK). The P7 and N=8 forced-fallback / 2-shard rows
were not rerun after 06a7c5f4 (the committed N=4 league forced-fallback and 2-shard T1 tests cover the same paths).

Fallback rate: 0 for every encode component on every coach-v1 gate (the test ceiling is 0.1%).

Rerun:

```
export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
python tools/batched/vecenv_parity.py --num-envs 8 --kernels all=vec --config league [--shards 2]
python tools/batched/forced_fallback.py --config league --mode half --steps 200
POLYVISION_BATCHED_KERNELS=all=vec python tools/batched/vecenv_parity.py --config rush_villages --num-envs 8
POLYVISION_BATCHED_KERNELS=all=vec python tools/batched/slot_replay.py --trace-set <dir> --slots 40
POLYVISION_RUN_BATCHED_EQUIV=1 python -m pytest tools/tests/test_train_equivalence_batched.py
python tools/batched/eval_slots.py --kernels all=vec --model-path <ckpt> --opponents rush champion_polybots \
    --seed-start 1 --seeds 20
POLYVISION_RUN_JAVA_TESTS=1 python -m pytest pol_env/Tribes/py/tests/test_batched_*.py
```

## Speed (diagnostic)

### Env only (`bench_vecenv.py --config league`, coach mix, random legal actions)

Env steps/s. 15 steps (N=128) / 6 steps (N=512) after 3 warm-up steps; 1 shard = in-process `batched`, 2 shards =
`sharded`. FE = `POLYVISION_FAST_ENCODER_EXTRA` (affects legacy and the wired legacy pieces only).

| N | shards | FE | legacy | vec | vec / legacy |
|---|---|---|---|---|---|
| 128 | 1 | 0 | 190 | 221 | 1.16x |
| 128 | 1 | 1 | 250 | 466 | 1.87x |
| 128 | 2 | 0 | 548 | 786 | 1.43x |
| 128 | 2 | 1 | 483 | 626 | 1.30x |
| 512 | 1 | 0 | 288 | 642 | **2.23x** |
| 512 | 1 | 1 | 405 | 739 | 1.82x |
| 512 | 2 | 0 | 418 | 743 | 1.78x |
| 512 | 2 | 1 | 475 | 860 | 1.81x |

(The two N=128 single-shard vec runs do identical work (same rows, 1.0 translations per row, 0 fallbacks) yet
differ 2x in env steps/s and in every kernel timer: that is the machine noise, and it bounds what this table can
show. Ratios under ~2x, e.g. 1.16x and 1.30x, are not established. The N=512 runs are only 6 vector steps.) Against the previous wiring (legal
features, threat and memory legacy): N=512, 1 shard, vec 326 -> 642 env steps/s.

### Trainer SPS (`bench_wiring.py`, `ppo_batched.py --kernels`, `--mps --async-update`, coach mix from allfeat 1M, 4096 samples/iteration)

ppo.py's `sps_now`, median of iterations 2-4 (iterations slow down as games get longer, and the machine load rose
from ~3 to ~6 during the matrix; pairs ran back to back from the same seed). T = 4096 / N.

| N | shards | FE | legacy SPS | vec SPS | vec / legacy | update s (legacy / vec) |
|---|---|---|---|---|---|---|
| 128 | 1 | 0 | 218 | 350 | 1.61x | 4.7 / 4.0 |
| 128 | 1 | 1 | 210 | 243 | 1.16x | 4.6 / 4.7 |
| 128 | 2 | 0 | 320 | 397 | 1.24x | 3.5 / 2.5 |
| 128 | 2 | 1 | 343 | 404 | 1.18x | 2.7 / 3.9 |
| 512 | 1 | 0 | 185 | 373 | **2.02x** | 8.6 / 8.2 |
| 512 | 1 | 1 | 164 | 204 | 1.24x | 15.0 / 15.5 |
| 512 | 2 | 0 | 122 | 269 | **2.20x** | 9.6 / 9.5 |
| 512 | 2 | 1 | 167 | 292 | 1.75x | 12.4 / 10.1 |

The N=512 rows ran under the higher load (legacy 1 shard 185 here vs 234 in the previous wiring's run; the FE=1
pair's update time doubled, a sign of CPU contention, not of the encoder). Each SPS is the median of only 3
post-startup iterations from fresh games, and SPS falls every iteration (games get longer; e.g. 128/1 vec
569, 372, 350, 225). With ~2x noise this matrix does **not** establish a speedup: vec is ahead in every pair, but
the small ratios (1.16-1.3x) are inside the noise and even the ~2x ones are single runs. Whether the plan's 1.3x
gate is met is open until a quiet-machine rerun with more iterations and repeats. The default stays `all=legacy`
(a human decision).

### What remains per learner row

`bench_vecenv.py` profile, N=512, 1 shard, all=vec (ms of CPU per learner row; 1.34 observations per learner row,
the league snapshot opponents' included; 1.0 translations per row):

| part | ms / row |
|---|---|
| slot machine total | 1.54 (legacy at the same N: 3.31) |
| engine steps | ~0.02 |
| observation pipeline | 0.46 |
| - translate (learner rows only) | 0.18 |
| - pbx.threat | 0.053 |
| - privileged | 0.030 |
| - pbx.units / territory / terrain / memory | 0.026 / 0.024 / 0.024 / 0.023 |
| - pbx.actions / base_obs / cities / legal_features / opponent / catalog | 0.016 / 0.015 / 0.012 / 0.011 / 0.009 / 0.004 |
| - grouping, Encoded assembly, bank roles | ~0.03 |
| outside the pipeline (opponents, reward, combat states, bookkeeping) | ~1.07 |

Next levers, in order: the opponents (champion `move_game` and the league snapshot's forward dominate the ~1.07 ms
outside the pipeline: batched champion `pairsafe`, grouped snapshots, M6); then the learner's translate (needs the
step's `chosen` dict and `CombatReward.step` on arrays); then threat (the most expensive vec kernel, ~2x the next).
Small observation batches (many shards, the tail of opponent turns in lockstep) lose much of the gain; the ragged
scheduler should widen them.

## For the integrator

- `ppo_batched.py --kernels all=vec` works directly; `tools/batched/ppo_batched_kernels.py` is a thin alias.
- `kernels/__init__.py` has no autoload hook; `wiring.load_vec_kernels` imports `kernels/legacy.py` first, then the
  vec modules. `AutoLegacy` (kernels/legacy.py) now owns the legacy entry of every encode component whatever the
  import order, so the old order hazard (`test_legacy_kernels_reproduce_the_slot_encoding`, the base_obs dispatch
  tests after `test_batched_spec`, `test_batched_pbx_threat` in a shared process) is gone.
- The ragged scheduler does not go through `SlotMachine.run`. At the H1 commit its loop served only `decide` /
  `learner` / `play`, so H1 made `ppo_batched.prepare` refuse `--scheduler ragged` with vec encode kernels. The
  integration merge resolved this in favour of H3 (m3.md, "Follow-ups (H3)"): the ragged scheduler now answers
  `("observe", ObsRequest)` with one `machine.observer` call per tick, the refusal is gone, and `RaggedFlagTest`
  (tools/tests/test_ragged_trainer.py) checks that ragged accepts vec and legacy kernels.
- Every vec run prints `[BATCHED] kernel pipeline: flag=... observer_on=k/G vec=...` per shard at start and
  `[BATCHED] kernel report: component_slots=... fallbacks=... observes=... translations=...` at close; the T0/T1
  vec tests read these from the candidate log and require every slot on the pipeline and 0 fallbacks.
- `MemoryBank.unmark(roles, slots, groups=None)` (new, tested) replaces the wiring's write to the private
  `_seen_seq`.
- `AutoLegacy`'s stand-in branch now uses each slot's own encoder (one call per encoder) when the context has none,
  and leaves the tick's extras as it found them (it used to keep slot `sel[0]`'s encoder for the whole tick).

## Changelog note (folded into CHANGELOG.md, entry 138)

> Batched pipeline kernel wiring: `--kernels all=vec` (ppo_batched.py, POLYVISION_BATCHED_KERNELS) now runs a vec
> kernel for every encode component (catalog, base_obs, legal features 47 + 4, pbx units / cities / territory /
> terrain / threat / memory / opponent / actions, privileged) over every waiting slot of a shard, with per-slot
> legacy fallback and one M5g MemoryBank per shard (bank-aware fallback). League snapshot seats skip translate when
> every component is vec. The catalog's village / backtrack refusal is per slot. Opt-in, default `all=legacy`
> (unchanged path). Bitwise equal to legacy (L1, L3 1/2 shards, forced-fallback L3, T0/T1, P7), 0 fallbacks on
> coach v1. No change to the environment, observation, action space, reward or network; no contract bump.
> (Folded into CHANGELOG.md as entry 138. Its original last sentence, that `--scheduler ragged` with vec encode
> kernels is refused, is stale since the H3 merge: ragged now serves observe requests, entry 140.)

## Incomplete

- The learner's translate still runs per slot (see "Translate"); removing it means re-expressing
  `SlotEnv`'s `chosen` / counters and `CombatReward.step` on arrays (oracle code).
- Village rules ON still fall back on 23-32% of catalog calls (early game: fewer than 2 cities with a village in
  sight). A vec port of the wrapper's village filters (forced captures / forced moves / progress moves, and the
  `queued` set) would remove it; coach v1 has these rules off, so it was not done.
- `--snapshot-batch grouped` + vec was not gated separately (L3 league ran batch1; T1 ran with the league off).
- The sharded env-only profile counts the reset's observations too (shard counters cannot be zeroed remotely);
  the in-process numbers do not.
- Trainer numbers are single runs under varying load; a quiet-machine rerun of `bench_wiring.py --slots 128 512
  --shards 1 2 --fast-encoder both` would firm up the ratios.
