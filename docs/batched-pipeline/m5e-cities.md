# M5e: vec kernel for the polybots_extra `cities` group

Status: implemented and opt-in (`--kernels pbx.cities=vec`; the default stays `all=legacy`). No legacy file was
edited, and nothing the learner sees changes (no contract bump). Every speed number below is a **diagnostic**.

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/pbx/cities.py` | `compute_batch(tick, sel, names, move_rows=None, move_rows_off=None) -> CitiesBatch(planes f32[g,23,11,11], scalars f32[g,22], legal f32[R,16], legal_off, ok)`; `CitiesVec` (`Kernel("pbx.cities", "vec")`); `CitiesLegacy` (the oracle per slot: translate + `polybots_extra.cities.compute`) |
| `pol_env/Tribes/py/tests/test_batched_pbx_cities.py` | the gates below |
| `tools/batched/bench_pbx_cities.py` | microseconds per learner row, legacy vs vec |

`kernels/pbx/` has no `__init__.py` on purpose. It is an implicit namespace package, so the other M5e agents can add
`kernels/pbx/<group>.py` without all creating the same file. The integrator may add an `__init__.py` later.

## How it works

- Inputs: the mover's raw tiles (the 14 planes that cities.py reads), the viewer scalar and the engine move rows of
  a `TickArrays`-like tick. Engine names come from `ctx.extras["engine_names"]`, then the tick, then a `SlotGame`,
  then `polybots_env.engine_names(import_engine())`.
- Cities are handled sparsely, one entry per explored city. The board-wide parts are the city and unit masks and
  the three proximity planes. The proximity planes use a max-reduce over a precomputed float32 table of
  `1 - Chebyshev/10`. The map d -> float32(1 - d/10) is strictly decreasing on 0..10, so the result equals legacy's
  float32(1 - min d/10) exactly.
- Numbers: integer counts first, then the legacy float64 expressions (the same divisions and clips), cast to
  float32 where legacy casts. Every legacy sum is a sum of small integers, so summation order does not matter.
  Enemy cities keep `-min(1, parks/4)`, so a park-less enemy city has -0.0 in `city_parks`, as legacy does. The
  tests compare bytes, so this is checked.
- Legal columns are computed per **engine move row**. The kernel re-translates the four move fields that cities.py
  depends on (target tile, unit action and its source, MOVE, city action and its city), using the
  `arena_bot.translate_moves` rules for each kind (Move, Attack/Convert, Disband/HealOthers/Recover/Promote/Examine,
  Capture, Train, CityReward, road / burn forest / destroy / gather / build). Untranslated rows get zeros.
  `CitiesVec` gathers the rows by `LegalCSR.raw_row`. `own_city_can_train` and `own_city_reward_pending` come from
  the translated Train / CityReward rows of the whole move list, as legacy's `tr.legal` does, not only from the
  catalog's rows.
- Per-slot fallback (`ok=False`; the dispatcher reruns the slot with the legacy kernel):
  - the mover owns more than 9 explored cities. `arena_bot.translate` then hides the extra cities' actions
    (`_cap_owned_cities`), which changes the can-train and reward planes. This case is not ported.
  - a move tile or ruling index outside the board.

  A board other than 11x11 raises.

## Gates (last run)

All comparisons are bitwise (equal bytes, so `np.array_equal` and signed zeros).

| gate | count | result |
|---|---|---|
| committed golden traces (`tests/data/batched/smoke`, 8 games), every attach point, vs legacy re-run **and** vs the recorded trace values | 763 attach points, 17,716 legal rows | 0 mismatches, 0 fallbacks |
| fuzz, pytest (`POLYVISION_PBX_CITIES_FUZZ=100000`, champion weights set; seeds 31000+, every decision of both seats; random, attack-biased, economy-biased, rush, champion players) | 100,000 decisions, 473 games, 2.71M legal rows (champion 20,528, economy 27,066, random 25,083, rush 17,866, attack 9,457) | 0 mismatches, 0 fallbacks |
| fuzz, standalone (same generator; seeds 31000+ without champion, 35000+ with champion) | 110,000 + 30,000 decisions, 471 + 151 games, 3.90M legal rows | 0 mismatches, 0 fallbacks |
| perturbed states (real states with city fields, owners, capitals and units scrambled: lost / swapped capitals, negative progress, walls, parks, units on and around cities, unexplored patches) | 1,500 | 0 mismatches; `own_capital_lost` set in more than 20 of them |
| batch hygiene: one slot in G=1024 equals G=1 (12 slots), permutation, subset, repeated slots, ragged legal lists (0 rows, 1 row, every row reversed, mixed in one call), states without enemy cities, synthetic 9 own cities (vec) and 10 / 12 (fallback) | | all equal |
| dispatcher: `KernelSet.run("pbx.cities")` with a LegalCSR in shuffled catalog order, vec vs legacy into `KernelOut` | 764 slots (one synthetic 10-city slot) | obs and feats equal; fallback 1 (the synthetic slot only); nothing outside the group's obs slices and legal columns is written; kernel on a subset of the selection writes only those rows |
| finite outputs | all of the above | finite |

Fallback rate on traces plus fuzz: 0 of 240,763 slots (gate: at most 0.1%).

Coverage in the 110k fuzz, as decisions where the feature is non-zero:

| feature | decisions |
|---|---|
| enemy cities | 52k |
| walls (own / enemy) | 29k / 14k |
| parks | 10.8k |
| super units | 8.6k |
| connected | 3.3k |
| own city occupied | 1.4k |
| reward pending | 2.0k |
| enemy capital taken | 296 |
| `city_occupied` legal column | 131 legal rows |

No natural game reached `own_capital_lost` or more than 9 own cities. The perturbed states and the synthetic
states cover those two cases.

Run the gates with:

    POLYVISION_PBX_CITIES_FUZZ=100000 KEVINZ_CHAMPION_WEIGHTS=... \
        .venv/bin/python -m pytest -q -s pol_env/Tribes/py/tests/test_batched_pbx_cities.py

The default (4,000 fuzz decisions, no champion) runs in about 4 s.

## Speed (diagnostic)

`tools/batched/bench_pbx_cities.py --min-rows 4096 --repeats 5`, one process. The pool is 4,263 states (the
trace attach points plus fuzz decisions), with 25.4 legal actions per state. Each timing is the best of 5 runs.
The machine was heavily shared during the run (load average 16-25 on 10 cores), so the absolute numbers are
inflated and noisy:

| G | legacy `cities.compute` (translation given) | legacy kernel (translate + compute) | vec `compute_batch` | vec kernel (with obs / feats writes) |
|---|---|---|---|---|
| 1 | 136 us | 720 us | 417 us | 509 us |
| 64 | 90 us | 475 us | 19.5 us | 24.1 us |
| 1024 | 81 us | 713 us | 15.1 us | 17.0 us |

On a quieter machine (load average below 10):

- an earlier dense version gave legacy compute about 50 us per row and legacy kernel about 211 us;
- the final sparse version gave vec about 9.9 us per row at G=1024 (`compute_batch`, 1024 fuzz states).

The fair comparison is vec against the legacy group code alone (`cities.compute`), because in production
`translate` runs once per slot and is shared by every pbx group and the encoder. On that basis vec is about
4-7x faster at G >= 64 (a reviewer measured 82.5 vs 22.9 us at G=64 and 85.7 vs 17.2 us at G=1024 under load
average 25). The larger ratio against the standalone legacy kernel (which pays its own `translate` per slot) is
not a gain the trainer will see. At G=1, vec's fixed cost (about 80 numpy calls) makes it about 6x slower than
legacy `cities.compute` (553 vs 84 us), so small ragged ticks lose; a dispatcher may want a G threshold below
which it uses legacy.

At G=1024, the remaining cost is spread over:

| part | us per row |
|---|---|
| masks | 1.0 |
| per-city fields | 1.5 |
| move-row re-translation | 1.6 |
| planes | 0.6 |
| proximity | 2.2 |
| scalars | 0.5 |
| legal gather | 1.8 |

## Open items and notes for the integrator

- **Registration hook.** Importing `pol_env.Tribes.py.batched.kernels.pbx.cities` registers `("pbx.cities",
  "vec")`. It also registers `("pbx.cities", "legacy")`, unless a legacy kernel is already registered (M2's
  `kernels/legacy.py` should own it). `KernelSet` only sees the kernel after that import. Either
  `kernels/__init__.py` (or `legacy.py`) imports the `kernels.pbx.*` modules, or the batched trainer imports them
  before `KernelSet.from_flag`. `kernels/__init__.py` was not edited.
- `CitiesLegacy` builds each slot's turn from the tick (or from `ctx.games[slot].turn()` when games are present)
  and translates it. If M2's legacy pbx kernel computes all groups from one shared translation, it should replace
  this one.
- The plan's interface name `compute_batch(ctx, sel, bank)` is `compute_batch(tick, sel, names, move_rows,
  move_rows_off)` here. The group is stateless, so it needs no bank, and the kernel wrapper takes the `TickContext`.
- Not run: the T0-vec rerun and the P7-style DEV episodes check. Both need M2's slot machine and trainer, which this
  branch does not have.
- Changelog note (for the integrator to fold into `CHANGELOG.md`): "Batched pipeline M5e: opt-in vec kernel for
  the polybots_extra cities group (`--kernels pbx.cities=vec`), bitwise equal to legacy on traces, 240k fuzzed
  decisions and perturbed states; no environment, observation or contract change."


## Review fixes

- Tests no longer depend on file order: `TraceParity` and `Registration` call `C.register()` in `setUp`
  (test_batched_spec.py clears `K._REGISTRY`). Checked with the spec file run first.
- `engine_names_of`'s last-resort fallback now caches the installed engine's names once per process, so the
  `_Layout._by_id` cache no longer grows by one entry per call (new regression test).
- `CitiesLegacy` raises a clear `ValueError` when a LegalCSR row is not in translate's `arena_index`
  (precondition: the catalog is a subset of `tr.legal`), instead of a bare `KeyError`.
- The speedup headline now compares against `cities.compute` only (4-7x), and states the G=1 slowdown.

Still open (plan section 4 gates only partly met): L2 on the `full` traces and a 1M-decision fuzz (240k run;
task gate 100k met), L2b ragged extremes n=1 / n=512 per slot, T0-vec and the P7 DEV-episodes check. The
`compute_batch` signature differs from the frozen `(ctx, sel, bank) -> tuple`, as documented above.
