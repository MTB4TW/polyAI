# M5b: catalog + legal sort as array code

Status: implemented, opt-in (`--kernels catalog=vec`; the default stays `all=legacy`). All gates below pass.
The speed numbers are a **diagnostic** (one shared 10-core Mac, about 8 agents running, so expect noise of
10-50%).

## What it does

`pol_env/Tribes/py/batched/kernels/catalog.py`:
`legal_from_moves(ta: TickArrays, sel, tables=None) -> LegalCSR` turns the engine moves of many slots into each
slot's legal list in one pass. For each slot you get the catalog global ids in ascending order (int32), the
composed-net type index (int16) and the engine move row (int32, the env's `arena_index[id_to_raw[gid]]`). The
legacy code it replaces runs one game at a time: `ab.translate_moves`, the wrapper's
`_build_action_mask_and_mapping` (or its fast twin `polybots_fast_encoder.legal_mapping`), and
`legal_slot_tensors`.

How it works:
- A `[kind, option]` table gives each row its family and the geometry condition of translate's branch. Branch
  order is kept: within one engine kind the option sets are disjoint, and a row whose condition fails never falls
  through to a different family.
- Three plane reads decide the state-dependent cases: `unit_kind[source]` (CONVERT vs ATTACK), the captured
  tile's improvement / owner / ruling_city (CITY vs VILLAGE, `ab.is_city`), and the `ruling_city >= 0` gates.
- One flat table, built with the catalog's own `id_*` methods for every tile, tile pair and option, gives the id
  of each row. It holds `-1` where the canonicalizer would return None and `-2` where the wrapper drops the row
  first: a type outside ALLOWED_ACTION_TYPES, FISHING research on drylands (`fishing_mask`), or CITY_WALL when
  `city_wall_mask` is on.
- A segment sort by (slot, gid) follows, then the 512 cap. The type index comes from a dense `gid -> type`
  table, which equals the network's `torch.bucketize(ids, action_type_starts, right=True) - 1` (tested).

Configuration is held in `CatalogSpec`:
- `from_wrapper(w)` is authoritative.
- `from_env()` needs no JVM: it uses `action_types.build_global_action_catalog` plus the wrapper's own
  environment variables. A test checks that both give the same spec for coach v1 (fingerprint `95ed4800...`).
- `CatalogTables.build(spec, engine_names)` takes about 0.2-0.5 s once, and the result is cached by `tables_for`.

### Where `ok` is False (those slots go to the legacy kernel)

| case | coach v1 | why not ported |
|---|---|---|
| `_resource_gather_upgrade_filter` on, and the slot has a RESOURCE_GATHERING row that reaches it | off (default), so never | no trace exercises it (plan: ok=False wherever it could fire) |
| a village rule or `unit2_backtrack` active | all off, so never | the kernel then refuses every slot |
| more than 9 owned cities (translate hides the extra cities' actions) | not seen in 20 turns on 11x11 | rare; checked with a cheap superset first |
| a kept row with no catalog id (for example Train SUPERUNIT / DAGGER), a duplicate id, or more than 512 kept rows | not seen in play | legacy raises here; the fallback raises the same error |

Measured fallback rate: **0** on every trace state and every fuzz decision (gate: at most 0.1%).

## Kernel contract and registration (no edit to `kernels/__init__.py`)

Importing `kernels/catalog.py` registers `("catalog", "vec") -> VecCatalog`. It also registers
`("catalog", "legacy") -> LegacyCatalog`, but only if nothing else has registered one; M2's `kernels/legacy.py`
may replace it with `register`.

A legal list has a length that depends on the data, so it cannot be written into a preallocated `KernelOut`
slice. Instead, both catalog kernels append `(sel, LegalCSR)` to `out.extras["legal_parts"]`, and
`assemble_legal(out, sel)` merges the parts in output-row order. For each slot, the last part where it is ok
wins, so the dispatcher's legacy redo overrides the vec part. `run_catalog(kset, ctx, sel, out)` runs the
dispatcher, assembles the list and sets `ctx.legal`.

Inputs:
- `VecCatalog` reads `ctx.tick`. It can also take `ctx.extras["catalog_tables" | "catalog_spec" | "encoder" |
  "engine_names"]`; without them it uses `CatalogSpec.from_env()` and the installed engine's names.
- `LegacyCatalog` needs `ctx.extras["encoder"]`, a `WrapperEncoder` with the seat's settings.
  `ctx.extras["turns_ended"]` is optional, because only the backtrack rule reads it.

Hook suggestion for the integrator: if the dispatcher should know about variable-length outputs, a
`KernelOut.legal_parts` field (or treating `extras["legal_parts"]` as the convention) is the only addition
needed. Nothing in `kernels/__init__.py` has to change for this milestone.

## Gates

| gate | data | result |
|---|---|---|
| L2 traces vs recorded env lists (no JVM) | committed smoke: 8 games, 628 learner observation points; plus the B worktree's `full` (200 games, 14,424 points) and `edge` (16 games, 573 points that were not fault-injected) via `POLYVISION_BATCHED_TRACES` | 15,625 points, **0 mismatches** (ids, engine rows, dtypes) |
| L2 traces, every state of both seats vs the legacy per-slot code (JVM) | smoke + full + edge: 1,322 + 35,135 + 1,545 = 38,002 states, 965,609 legal rows | **0 mismatches**, 0 fallbacks; the legacy code also equals the recorded env lists |
| fuzz, batch driver (`tools/batched/fuzz_catalog.py --mode batch`): 32-slot EngineBatch, random / rush / champion in every pairing and both seat orders, oracle `ab.translate` + `WrapperEncoder.encode` on every decision of both seats | run 1: seeds from 31000, 120,000 decisions, 3,175,115 legal rows, 613 games; run 2 (final `legal_from_moves`): seeds from 40000, 120,000 decisions, 3,281,512 rows, 608 games (67-68 per pairing), longest list 306 | **0 mismatches, 0 fallbacks** |
| fuzz, env driver (`--mode env`): the legacy `PolybotsCombatEnv` itself (random learner vs rush / champion, both learner seats), vec on `env._turn` vs the env's own `info` ids, `_enc`, `_tr.arena_index` | run 1: seeds from 32000, 30,035 steps, 460,869 rows, 761 games; run 2 (final code): seeds from 45000, 30,013 steps, 456,610 rows, 777 games (194-195 per opponent and seat) | **0 mismatches, 0 fallbacks** |
| synthetic rows (`--mode synthetic`): made-up move lists on trace boards (every engine kind, -1 source / target, every option, planted mind benders) vs the legacy per-slot code wherever vec is ok | 10,000 lists on `full` boards (seed 33000): 9,236 compared (114,056 rows); 764 lists where legacy raises (an id-less row such as Train SUPERUNIT / DAGGER), and vec refused every one; vec refused 0 lists that legacy accepted. Rows per family include CONVERT 2,741, HEAL_OTHERS 10,931, DESTROY 3,397, BREAK_PEACE 6,894, BURN_FOREST 99 and every other family | **0 mismatches** |
| L2b batch hygiene | each trace state alone (G=1) vs inside a 1024-slot tick (selected alone and with all), a random permutation, subsets in both orders, the empty selection, no moves, the longest list (240 rows in full), 511 + EndTurn = 512 (ok), 512 + EndTurn = 513 (not ok), a duplicate row (not ok) | pass |
| finite / well formed | ids strictly ascending per slot, within `[0, 108821)`, engine rows within each slot's move count, at most 512 per slot | pass |
| dispatcher fallback (JVM) | resource-gather filter forced on: the refused slots come back from the legacy kernel and equal the vec lists; 513 rows: legacy's own `max_legal_actions` RuntimeError comes through | pass |

Total fuzzed decisions compared: 300,048 played decisions (240,000 batch + 60,048 env; 150,013 on the final code), plus 10,000 synthetic lists (gate: at least 100k).

Family coverage. The played games never offer CONVERT, HEAL_OTHERS, DESTROY or BREAK_PEACE, and the traces have
only 57 BURN_FOREST rows. The synthetic mode compares all of these (counts above). The run-1 fuzzes ran on an
earlier revision of `legal_from_moves` (it used `np.select` before the table rewrite); the run-2 fuzzes and the
synthetic run used the final code. The JVM test file also runs a
short fuzz on whatever code it is given.

Tests: `pol_env/Tribes/py/tests/test_batched_catalog.py`. There are 8 tests that need no JVM, each run in a few
seconds. Another 6 need `POLYVISION_RUN_JAVA_TESTS=1` with JDK 11 on PATH; their fuzz length is set by
`POLYVISION_BATCHED_CATALOG_FUZZ` (default 3000), and champion games run only when `KEVINZ_CHAMPION_WEIGHTS` is
set.

    POLYVISION_RUN_JAVA_TESTS=1 POLYVISION_BATCHED_TRACES=$B/full,$B/edge \
        .venv/bin/python -m pytest -q pol_env/Tribes/py/tests/test_batched_catalog.py

T0-vec and the P7 DEV-episodes check are not run: they need M2's slot machine and `SlotGame` scheduler, which
are not in this branch.

## Speed (diagnostic)

The benchmark is `tools/batched/bench_catalog.py --traces .../full --legacy`. It uses the 35,135 states of the
full traces, which have 31.6 engine moves per state on average. G slots are drawn at random per call, on one
core. Each value is "µs per learner row", meaning one slot's legal list.

| G | vec, run 1 | vec, run 2 | legacy (translate + mapping) | legacy (mapping only) |
|---|---|---|---|---|
| 1 | 75.0 | 62.7 | 392 / 325 | 274 / 103 |
| 64 | 4.8 | 3.8 | same | same |
| 1024 | 3.4 | 2.9 | same | same |

Taking translate + mapping as the legacy cost, the vec kernel is about 5x faster at G=1, about 80x at G=64 and
about 110-130x at G=1024. Against the mapping alone it is about 1.5-4x at G=1 and 30-90x at G≥64. Earlier runs
on a busier machine gave vec 110-140 µs at G=1, 6-10 µs at 64 and 4.5-15 µs at 1024. The G=1 sample of 64 ticks
happened to hold longer lists (58 legal rows against 26 at G≥64).

Legacy cost per row does not depend on G. It is about 325-390 µs for translate plus the mapping (translate
also builds the observation dict, so it is partly shared with the encoder) and about 100-275 µs for the mapping
alone, which is noisy.

## Changelog note (for the integrator to fold into CHANGELOG.md)

- Batched pipeline M5b: `batched/kernels/catalog.py` adds a vec kernel that computes the legal list (catalog
  ids, type index and engine row; the drylands fishing filter; the 512 cap) for many slots at once. It is
  bit-exact against legacy on every trace state and on more than 100k fuzzed decisions. The resource-gather
  filter, village / backtrack rules and more than 9 cities fall back to legacy. It is opt-in and default off.
  Nothing changes in the env, observation, action space or contract.
- New tools: `tools/batched/fuzz_catalog.py` and `tools/batched/bench_catalog.py`.

## Open items

- The resource-gather upgrade filter is not ported (ok=False whenever it is enabled and a gather row exists).
  The `edge` economy games have gather rows, but the filter is off under coach v1, so no trace exercises it.
- `bench_batched.py --mode component` (group B's file) is not extended; this milestone uses its own
  `bench_catalog.py` instead.
- At G=1 the vec kernel is bound by numpy call overhead (about 60 small array operations).
