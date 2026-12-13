# M5e: `pbx.units` vec kernel

Status: implemented, opt-in, and parity-gated on the inputs listed below. `--kernels` still defaults to
`all=legacy`, and nothing in the default training or evaluation path imports this kernel. No oracle file was
edited, and no contract version changed. The milestone gates that need the M2 slot machine (T0-vec and the
P7-style DEV episodes check) are not run yet; see "Open items".

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/pbx/units.py` | `compute_batch(ctx, sel, bank=None) -> (planes f32[g,21,11,11], scalars f32[g,42], legal f32[R',20], ok bool[g])`, the `UnitsVecKernel` (`Kernel("pbx.units", "vec")`), and `register()`, which runs at import |
| `pol_env/Tribes/py/batched/kernels/pbx/__init__.py` | empty package marker (the other M5e groups add the same empty file) |
| `pol_env/Tribes/py/tests/test_batched_pbx_units.py` | the gate tests (needs engine_fast rules 124; no JVM) |
| `tools/batched/pbx_units_check.py` | oracle helpers, the fuzz driver, the trace check and the benchmark (`fuzz`, `traces`, `bench`) |

## What the kernel computes

The kernel computes exactly what `polybots_extra.units.compute(Ctx(turn, arena_bot.translate(turn), ...))`
computes, for many slots at once. It reads only `tick.tiles / scalars / moves_off / moves / previews` and the
engine's names (`ctx.extras["engine_names"]`, else the batch's engine). The group is stateless, so `bank` is ignored.

- **Placement.** Units is the first pbx group: obs `[7139, 7139+21*121)` (planes, flat `[c][x][y]`), obs
  `[22183, 22225)` (scalars) and legal columns `[51, 71)` (`pbx.units.src_hp_frac` .. `pbx.units.tgt_killable`).
  These are `OBS_PLANES`, `OBS_SCALARS` and `FEAT_COLS`, and a test checks them against `spec`.
- **Legal rows.** The group's legal features depend on the translation's legal list, which has one entry per
  expressible engine move row. Only unit-sourced entries get features or count in the aggregates: Move, Attack,
  Convert, Disband, HealOthers, Capture, Recover, Promote and ExamineRuins, each with a source tile. Hiding cities
  past 9 never removes these entries, because they carry no `city_id`. The kernel computes one row per engine
  move row:
  - With `ctx.legal`, a `LegalCSR` with one segment per selected slot, it returns those rows, looked up by
    `raw_row` (the engine move row).
  - Without it, it returns every move row of the selected slots in order, with segments from
    `move_offsets(tick, sel)`.
  - `UnitsVecKernel` cuts the tick's per-output-row CSR down to `sel`.
- **Exactness.**
  - Each elementwise expression is the legacy one on `[g,121]` arrays with the same dtypes, and each value is cast
    to float32 at the same point as in the legacy code.
  - Integer-valued float32 dot products (`health @ own`) are summed as integers.
  - The four float64 dot products (`hp_frac @ own/enemy`, `strength @ own/enemy`) go through BLAS ddot, whose
    summation order depends on the platform. We measured that Accelerate's result depends on whether the second
    operand is 16-byte aligned: `x @ mask_f64[i]` on a row view differs from the legacy `x @ bool_mask` in about 7% of
    random cases, and a stacked `matmul` differs as well. A slot's masked sum is computed vectorized only when every
    summation order gives the same value: at most 2 non-zero terms, or every term a multiple of 2^-40, so every
    partial sum is exact. Every other slot calls the same `x[i] @ bool_mask[i]` as the legacy code, with the bool
    cast in a fresh buffer exactly as in the legacy code, so it uses the same BLAS routine on whatever machine runs it.
    In the 120k fuzz, 76% of the masked sums took the vectorized path and 24% the BLAS call (`DOT_STATS`).
- **`ok=False`** (the dispatcher falls back to the legacy kernel) happens only in these cases:
  - The slot has own units, and the translation's total legal count is not determined by the rows the kernel
    recognizes. The legacy code reads that count only as `n_legal > 0` in `own_acted_fraction`. A row the kernel
    is sure is expressed (EndTurn, BreakPeace, a unit row, an expressible CityReward / Research / Train row while at
    most 9 own city tiles exist, a road) settles the count as positive. So does a slot whose every row has a kind
    `translate_moves` never expresses, but as zero.
  - A tile index lies outside the board.
  - The previews are not aligned with the moves.
  - The kill total would overflow the legacy int16 sum.

## Gates (all `np.array_equal`, byte-equal float32)

| gate | inputs | result |
|---|---|---|
| L2, golden traces | all 8 committed smoke traces (`pol_env/Tribes/py/tests/data/batched/smoke`), every attach point of both roles: 763 points, 17,716 legal rows | 0 mismatches against the recorded attach outputs and 0 against the legacy recompute; 0 fallbacks |
| L2, fuzz (run 1) | 120,000 fresh legacy decisions from seeds 31000+ (random, rush, a research/train-biased random player, the champion; both seats; every decision of both seats) plus 30,000 perturbed copies (see below): 150,000 slots, 4,884,466 legal rows | 0 mismatches, 0 fallbacks, all finite |
| L2, fuzz (run 2, after the last code change) | 120,000 decisions from seeds 32000+, same mix, plus 30,000 perturbed copies: 5,036,395 legal rows | 0 mismatches, 0 fallbacks, all finite |
| L2b, batch hygiene | 24 slots each embedded at a random position of G=1024 vs G=1; a full permutation; a subset; an empty selection; a slot with no move row, one row, more than 512 rows (duplicated rows), no enemy, and more than 9 own city tiles | bitwise equal; each ragged case also equals the legacy code when run alone |
| fallback rate | KernelSet.run on every trace attach point; the fuzz | 0 / 763 and 0 / 150,000 (gate: at most 0.1%) |
| dispatch | `KernelSet.from_flag("all=legacy,pbx.units=vec")` with a stand-in catalog (a random sorted subset of each translation's rows) and slots 2.. of a larger batch | obs slices and legal columns equal the legacy code; no other obs element or legal column is written; a slot the vec kernel refuses is redone by the legacy kernel (fallback count 1) |

Run 2 (seeds 32000+, after the last code change): 120,000 decisions plus 30,000 perturbed copies, 150,000 slots and
5,036,395 legal rows, with 0 mismatches, 0 fallbacks and all outputs finite. Masked sums: 451,919 vectorized and
148,081 through BLAS.

**Coverage of fuzz run 1** (legacy outputs on real decisions):

| condition | count |
|---|---|
| attack rows with a kill preview | 20,834 |
| Convert rows | 79 |
| states with a promote-ready unit | 701 |
| rows with damaged own neighbours | 215,225 |
| `src_only_actionable` rows | 179,521 |
| states with an own status effect | 2,294 |
| states with a non-zero `own_acted_fraction` | 90,876 |
| states with no visible enemy | 36,571 |
| most legal rows in one state | 605 |
| most cities in one state | 9 |

**Own boats with a passenger never occurred in real games.** That code path (passenger max HP, veteran inferred
from health) is covered only by the perturbed copies. Every 4th decision is also checked with random unit health,
veteran, kills, effects and passenger values (30% of unit tiles get a passenger) and a few explored flips. The
oracle reads the same perturbed arrays, so these copies are valid parity inputs.

Rerun the gates:

```
POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... \
  .venv/bin/python -m pytest -q pol_env/Tribes/py/tests/test_batched_pbx_units.py   # 3k-decision fuzz in the test
  .venv/bin/python tools/batched/pbx_units_check.py traces
  .venv/bin/python tools/batched/pbx_units_check.py fuzz --decisions 120000 --champion
```

## Speed (diagnostic)

Command: `tools/batched/pbx_units_check.py bench --champion --bench-states 3000`.
- Inputs: 2,733 mid-game states (turn 3 or later) from the fuzz games; G slots cycle through them. One slot is one
  learner row. Each number is the best of 3 runs, on one process.
- The Mac was heavily shared during these runs (load average 14-16 on 10 cores), so expect noise of 20-50%. The
  table shows two runs.

| G | legacy: translate + group (us/row) | legacy group alone, translation ready (us/row) | vec (us/row) | vec vs group alone |
|---|---|---|---|---|
| 1 | 423 / 511 | 168 / 190 | 482 / 675 | 0.3x (slower) |
| 64 | 512 / 448 | 207 / 202 | 39.8 / 44.6 | 4.5-5.2x |
| 1024 | 573 / 571 | 177 / 198 | 37.6 / 37.4 | 4.7-5.3x |

- **G=1:** vec is slower than the legacy group, because about 200 small numpy calls dominate. The batched
  pipeline should keep the legacy kernel for tiny batches, or accept the cost there.
- **G >= 64:** the time per row flattens at about 38 us. Under the line tracer at G=1024, no single statement
  exceeds about 5%.
- The legacy column "translate + group" includes `arena_bot.translate`. Other components need the translation too,
  so this kernel removes only the group's share of that cost. The translation itself goes away only once every
  consumer of `tr.legal` is ported.

## Registration hook (for the integrator)

Importing `pol_env.Tribes.py.batched.kernels.pbx.units` calls `kernels.register("pbx.units", "vec", UnitsVecKernel)`.
`kernels/__init__.py` was not edited, so nothing imports the module yet. Suggested hook: a
`load_builtin_kernels()` in `kernels/__init__.py`, or a lazy import in `KernelSet._kernel` when a key is missing,
that imports `kernels.pbx.<group>` for each `pbx.<group>` component. The test registers a test-only legacy
`pbx.units` kernel under `mock.patch.dict(kernels._REGISTRY)`; M2's `kernels/legacy.py` provides the real one.

## Changelog note (for the integrator to fold into CHANGELOG.md)

> Batched pipeline M5e (units): opt-in `pbx.units` vec kernel (`--kernels pbx.units=vec`), bit-exact with
> `polybots_extra.units` on the golden traces and on a fuzz of 120k decisions. Default unchanged (`all=legacy`),
> no observation, action or contract change.

## Open items

- **T0-vec and the DEV episodes check:** need the M2/M3 slot machine and trainer path, which are not in this branch.
- **Real-game passengers:** no fuzz game produced an own boat with a passenger. The path is covered by perturbation
  only. A scripted naval player (port, embark) would cover it with real states.
- **The plan's 1M-decision L2 fuzz:** run at 2 x 120k here, which meets this task's stated gate of >= 100k. The
  driver scales linearly, at about 175 s per 120k decisions on one process.
- **Privileged view:** the privileged critic's pbx block is zero (plan section 0), so the kernel does not support
  the `with_moves=False` translation.
