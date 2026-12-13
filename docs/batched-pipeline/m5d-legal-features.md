# M5d: legal features (47 base + 4 attack-outcome columns) as array code

Status: implemented, opt-in (`--kernels legal_features=vec`; the default stays `all=legacy`). Every L2 / L2b gate
below passes with 0 mismatches and 0 fallbacks. T0-vec and the P7-style DEV episodes check are open (see "Open
items"). All speed numbers are a **diagnostic** (one shared 10-core Mac with several agents running).

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/tables.py` | precomputed `[121,121]` board tables in engine tile order: `CHEB` (Chebyshev), `MANH` / `MANH16` / `MANH_PAD` (Manhattan, plus a pad tile for masked minimums), `BOX1` / `BOX2` / `BOX12` (3x3 / 5x5 box-sum matrices), `TILE_X`, `TILE_Y`, `OBS_ORDER`; `window_counts(mask, box)` |
| `pol_env/Tribes/py/batched/kernels/legal_features.py` | `legal_base(ta, legal, out, sel=None, tables=None) -> ok`; `compute(...)` (the array code); `LegalFeatureTables` / `tables_for` (per catalog type tables); `LegalFeaturesVec` and `LegalFeaturesLegacy` (the section 3.3 `Kernel` contract); `legacy_features(encoder, turn, turns_ended)` (the per-slot reference); `register()` |
| `pol_env/Tribes/py/tests/test_batched_legal_features.py` | the gates (10 tests without the JVM, 2 more with `POLYVISION_RUN_JAVA_TESTS=1`) |
| `tools/batched/fuzz_legal_features.py` | `--mode live` (JVM, the gate run), `--mode traces`, `--mode synthetic`; `StubWrapper` (the wrapper's own feature code without a JVM) |
| `tools/batched/bench_legal_features.py` | µs per learner row, legacy vs vec |

No oracle file was edited, and neither were `kernels/__init__.py` nor `CHANGELOG.md`. Nothing on the default path
imports the new modules.

## Interface

`legal_base(ta, legal: LegalCSR, out f32[R', >=51], sel=None) -> ok bool[g]`. This is the plan's interface plus an
optional `sel`: CSR slot j is slot `sel[j]` of `ta` (default j), because a `LegalCSR` does not carry slot indices.
It writes `out[:, 0:51]` for the rows of the slots where it is ok, and never touches the pbx columns 51-160.

- `ta` needs `tiles int16[G,29,121]`, `scalars [G,3]`, `moves_off`, `moves int32[R,6]` and `previews int16[R,4]`
  (a `TickArrays`). The features do not read `turns_ended`, players or tech.
- `legal.raw_row` is the row's index among its slot's engine moves (what M5b's `legal_from_moves` and M2's
  legacy `CatalogKernel` give). `legal.type_idx` is not read: the type comes from the global id.
- Tables: `tables_for(catalog_spec, engine_names, rules_version)`, cached. The defaults are
  `CatalogSpec.from_env()`, the installed engine's names and `environment_contract.resolve_rules_version()`. Built
  once in about 0.1 s.

Kernel contract: `LegalFeaturesVec` reads `ctx.tick`, `ctx.legal` (the tick's CSR, rows per output row) and
`ctx.extras["legal_feature_tables"]`, or builds the tables from `ctx.extras["catalog_spec" | "encoder" |
"engine_names"]`. It writes `out.feats[rows of out.rows(sel), 0:51]`. `LegalFeaturesLegacy` runs translate plus
`WrapperEncoder.encode` per slot (`ctx.extras["encoder"]`, optional `turns_ended`) and matches rows to the CSR by
global id.

### Registration (hook for the integrator)

Importing `kernels/legal_features.py` registers `("legal_features", "vec")`. It registers its legacy kernel only
when none is registered: M2's `kernels/legacy.py` (which copies the slot env's own encoding) takes precedence if
it is imported first, and `register` overwrites in any case. `kernels/__init__.py` does not import this module, so
`KernelSet.from_flag("legal_features=vec")` works only after the import. The same lazy-import hook suggested in
m5c-base-obs.md covers this one: `VEC_MODULES["legal_features"] = ".legal_features"`.

## What the legacy chain reduces to

The oracle is `TribesGymWrapper._build_legal_action_features_padded` (or its bit-exact twin
`polybots_fast_encoder.legal_features`) on the dicts of `tools/arena_bot.translate`, followed by
`_append_attack_outcome_features`. On a polybots translation it reduces to the following.

- **Observation-independent columns** 0 and 12-35 (`_static_legal_action_feature_entry`) depend only on the row's
  catalog type (`TRAIN/WARRIOR`, `BUILD/FARM`, `LEVEL_UP/PARK`, ...). This holds because the repr parses that feed
  them never see an id or a coordinate: the trailing `: NAME` of a repr is always a unit, tech, resource or building
  name, never digits. A `[types, 47]` table is built by calling the wrapper's own method on a translate-shaped
  action of each type (`synth_action`).
- **Column 42** (star cost / 50) is the engine move's `max(0, price)` for SPAWN, RESEARCH_TECH, BUILD_ROAD,
  BURN_FOREST, RESOURCE_GATHERING and BUILD. It is 0 for the other families, DESTROY included.
- **MOVE columns 1-11.**
  - Fog is `explored != 1`. The 3x3 and 5x5 fog counts are `fog @ BOX1` and `fog @ BOX2`. A test checks these
    against `_window_counts_r1_r2` on random masks.
  - A mountain is an explored raw mountain (4) that is not a city or village tile.
  - The unit type is the source unit's obs key (unknown kinds are WARRIOR), or -1 when no unit is visible there.
    Type 10 (BATTLESHIP) never occurs, but the branch is kept.
  - Villages are explored city improvements that are not cities and whose tile is not attributed to a known city
    (board `cityID == -1`). The distance to the nearest one is the minimum of the Manhattan table over a padded
    list of village tiles.
  - City bounds are the Chebyshev-1 squares of the viewer's cities (translate gives every city bound 1).
  - The capital is the first viewer city in x-major order whose `capital_of` is its owner. When there is none it
    is (-1, -1): translate sets `capitalID = -1`, and `_get_capital_position` then reads an empty dict.
  - Column 8 (`is_immediate_backtrack`) is always 0, because `_unit_previous_tiles` is only written by the Java
    wrapper's `step`.
- **Economy columns 36-41.** The action's city is the city tile for SPAWN, the reward's city tile for LEVEL_UP, and
  the ruling city of the target for BUILD, RESOURCE_GATHERING, BURN_FOREST and DESTROY. It has a city record iff
  that tile is an explored city. The population is 0 for another tribe's city, and need = max(1, level) + 1. The
  population and production deltas per type come from the wrapper's own methods (`_expected_*_from_action`, with
  the rules version).
- **Coordinates 43-46** follow `_extract_action_coordinates` per family, divided by 10. Non-spatial families give 0.
- **Attack columns 47-50** are `arena_bot.attack_outcome` with `battle()` on its None path, because the env's Batch
  never requests the `defence` output (`spec.ENGINE_OUTPUTS`). A hidden number is the target's health on a kill,
  and the attacker's health on a killing retaliation.

Dtype path: integers first, then float64 for every division and clip (the same IEEE operations as the Python
floats of `_legal_action_feature_row`), then one cast to float32 per value. The static columns are cast from the
same float64 values, so `static32 = static.astype(float32)` is the same rounding.

### Where `ok` is False (the dispatcher's legacy kernel redoes the slot)

| case | seen in real games | why |
|---|---|---|
| the viewer owns more than 9 visible cities | never | translate hides cities and their actions (`_cap_owned_cities`) |
| an explored owned tile has a ruling-city index off the board | never | legacy raises (`known[ruler]`) |
| a BUILD / RESOURCE_GATHERING / BURN_FOREST / DESTROY row whose ruling city is off the board | never | legacy reads an off-board city; only planted in the synthetic fuzz |
| a row whose catalog type translate never produces, whose engine kind does not match its type, whose operands are missing, or whose move row is outside the slot's moves | never | not a translate row |
| the tick carries a `defence` output | never | `battle()` would leave its None path |

Measured fallback rate: **0** on every trace state and every live decision (gate: at most 0.1%).

## Gates

All comparisons are bitwise (the float32 bytes, so `-0.0` and `0.0` count as different).

| gate | data | result |
|---|---|---|
| L2 golden: kernel vs the env's recorded features (`o_feats[:, :51]`) at every learner observation point, on the env's own legal list | committed smoke (8 games, 625 points with a list, 15,220 rows) plus B's `full` (200 games) and `edge` (16 games; fault-injected points skipped by the test): 15,568 points, 361,458 rows in all | **0 mismatches, 0 fallbacks** |
| every trace state of both seats (every opponent) vs translate + the wrapper's own `_build_legal_action_features_padded` (JVM-free `StubWrapper`), on the M5b catalog list | smoke + full + edge: 37,612 states, 965,609 rows | **0 mismatches, 0 fallbacks** |
| synthetic: perturbed trace boards (cities, villages, owners, capitals, unknown unit kinds, health, off-board ruling) with made-up move lists (every engine kind and option, -1 operands, mind benders) and random attack previews (every flag combination) | 3,000 states (seed 33500) on full boards: 2,967 compared, 39,129 rows; every family (CONVERT 563, DESTROY 1,335, HEAL_OTHERS 3,703, BREAK_PEACE 2,246, BURN_FOREST 42, ATTACK 2,439 with 1,803 previews present, ...) | **0 mismatches**; legacy raised on 28 states and the kernel refused all 28; 2 more refusals where legacy did not raise (DESTROY on a tile whose ruling city is off the board) |
| **live fuzz (final code)**: the legacy `PolybotsCombatEnv`, random learner vs random / rush / champion, learner seats 1 and 2; every engine decision of both seats vs translate + the env encoder's `encode`; every env observation re-checked against `info["legal_action_features_padded"]`; the M5b list checked against the legacy list | see below | see below |
| L2b batch hygiene | each smoke state alone (G=1) vs inside a 1024-slot tick (selected alone and the whole tick), a random permutation, subsets in both orders, the empty selection; ragged: an empty list next to the longest, 512 rows, no enemy units (20 boards vs legacy), exactly 9 own cities (ok, equal to legacy) and 10 (not ok) | pass |
| finite / columns | every output finite; columns 51-160 untouched (NaN sentinel); column 8 always 0 | pass |
| tables | `window_counts` equals `_window_counts_r1_r2` on 200 random masks; the type table covers every family translate produces and marks CLEAR_FOREST, GROW_FOREST, INFILTRATE, CAPTURE/UNKNOWN, BREAK_PEACE/T0 unsupported | pass |
| dispatcher fallback | a 10-city slot among 150: 1 fallback counted, every row equals legacy; the vec kernel on a reversed subset writes only its rows | pass |
| legacy kernel (JVM) | `LegalFeaturesLegacy` (real `WrapperEncoder`) through the dispatcher equals the vec kernel on a smoke trace | pass |

Live fuzz gate runs (final kernel code; `--decision-points` counts distinct engine decisions of either seat; env
points are re-checks of the learner's decisions against the env's own returned features, not extra decisions):

| run | seeds | games (random / rush / champion) | distinct decisions (seat 1 / seat 2) | compared (non-empty) | env re-checks | legal rows compared | mismatches | fallbacks | M5b list != legacy | time |
|---|---|---|---|---|---|---|---|---|---|---|
| 60000 | 60000-61708 | 1,709 (570 / 570 / 569) | 250,101 (124,029 / 126,072) | 248,208 | 101,401 | 7,045,106 | 0 | 0 | 0 | 708 s |
| 64000 | 64000-65674 | 1,675 (559 / 558 / 558) | 250,183 (123,921 / 126,262) | 248,318 | 100,275 | 7,180,474 | 0 | 0 | 0 | 712 s |
| 70000 | 70000-73414 | 3,415 (1,139 / 1,138 / 1,138) | 500,064 (249,110 / 250,954) | 496,242 | 202,493 | 14,262,889 | 0 | 0 | 0 | 1,422 s |
| **total** | | **6,799** | **1,000,348** | **992,768** | **404,169** | **28,488,469** | **0** | **0 (rate 0.0)** | **0** | |

The 7,580 decisions not compared had an empty legal list (translate expressed no move). Attack rows with a
non-zero outcome: 342,859; the longest list had 192 rows. Families seen: every family translate produces except
BREAK_PEACE (no peace in these games); CONVERT (1) and HEAL_OTHERS (41) are rare, so the synthetic fuzz covers
them. Earlier runs on the first revision of the kernel (seeds 52000-52368 and 56000-56379, 110,167 decisions, 44,648
env re-checks) also had 0 mismatches. The 70000 run started before a harness-only fix (stop a game the env leaves
with nothing valid and not done; that crashed the first 60000 run): the kernel code was the same.

Rerun:

```
POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest -q \
    pol_env/Tribes/py/tests/test_batched_legal_features.py
# + the full / edge traces:          POLYVISION_BATCHED_TRACES=<B>/runs/positions/batched/full,<B>/.../edge
# + the live fuzz and legacy kernel:  POLYVISION_RUN_JAVA_TESTS=1 KEVINZ_CHAMPION_WEIGHTS=... (JDK 11 on PATH)
# the gate run (two processes):
PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... \
    .venv/bin/python tools/batched/fuzz_legal_features.py --mode live --decision-points 500000 --seed 60000
```

## Speed (diagnostic)

Command: `tools/batched/bench_legal_features.py --traces <B>/runs/positions/batched/full` with
`OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`, one process. Pool: 34,771 trace states with 25.9 legal rows on
average. A learner row is one slot's whole legal list. Best of 3 repeats, two runs (load average about 5 on 10
cores; the two runs agree within 2%).

| µs per learner row | G=1 | G=64 | G=1024 |
|---|---|---|---|
| legacy slow: `_build_legal_action_features_padded` (coach-v1 default; translate not included) | 186 | (per row) | (per row) |
| legacy fast: M5a `polybots_fast_encoder.legal_features` (`POLYVISION_FAST_ENCODER_EXTRA=1`) | 117-119 | | |
| `arena_bot.translate` alone, for scale | 131 | | |
| **vec `legal_base`** | 119-120 | 8.6-8.7 | 6.7 |

- In batches the kernel costs about 7-9 µs per learner row (0.26-0.34 µs per legal row). That is about 21-28x less
  than the legacy slow path the coach-v1 env runs by default, and 13-18x less than M5a's fast path.
- At G=1 it is overhead-bound (about 100 small numpy operations): as fast as M5a, 1.6x faster than the slow path.
- An earlier run at a load of 7 (with two live fuzzes running) measured 12.2 µs at G=1024 against 387 µs for the
  slow path, the same ratio.

## Changelog note (for the integrator to fold into CHANGELOG.md)

> Batched pipeline M5d: opt-in vec kernel for the 47 base + 4 attack-outcome legal-feature columns
> (`batched/kernels/legal_features.py`, board tables in `batched/kernels/tables.py`), enabled with
> `--kernels legal_features=vec`. It is bit-exact with translate + the wrapper's `_build_legal_action_features_padded`
> + `_append_attack_outcome_features` on every golden-trace state, synthetic states and 1,000,348 live decisions of both
> seats against random / rush / champion. A slot falls back to legacy when the viewer has more than 9 cities. No
> change to any observation, legal feature, interface string or contract version; nothing on the default path
> imports it. New tools: `tools/batched/fuzz_legal_features.py`, `tools/batched/bench_legal_features.py`.

## Open items

- (Later status: done in the wiring milestone, wiring.md; the slot machine now dispatches `legal_features=vec`
  and T0-vec / P7 pass with every component vec. The rest of this item describes the state at M5d.)
- **T0-vec and the P7-style DEV episodes check** are not run. M2's slot machine still runs the oracle's per-slot
  encoder and does not dispatch vec kernels (`ppo_batched.py` refuses any `--kernels` other than `all=legacy`).
  When the slot machine routes `legal_features` through `KernelSet`, rerun both with `legal_features=vec`.
- **End-to-end saving.** On its own this kernel removes about 0.12-0.19 ms per learner row (0.25-0.4 ms on a busier machine) of feature building.
  Translate (about 0.13-0.27 ms) still runs per slot until every consumer of its dicts is ported (pbx extras,
  reward).
- **Not covered by real games.** CONVERT, HEAL_OTHERS and BREAK_PEACE rows hardly ever occur in played games
  (1 CONVERT and 41 HEAL_OTHERS rows in the 1M live decisions). The synthetic fuzz covers them against the same legacy code.
