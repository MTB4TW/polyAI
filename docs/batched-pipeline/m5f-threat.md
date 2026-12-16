# M5f: `pbx.threat` vec kernel (bitboard flood fill) and vectorized `unit_safety.exposed_units`

Status: implemented, opt-in and default-off (`--kernels pbx.threat=vec`; the default stays `all=legacy`). Nothing
in the training or evaluation path imports these modules yet: the batched env (M2 slot machine) wires the kernel in
by importing `pol_env.Tribes.py.batched.kernels.pbx.threat`, and the reward path would call
`kernels/unit_safety.exposed_units_batch` once the close-time reward terms move to the batched path (M3/M6). No
oracle file was edited, no contract version changed. The speed numbers below are **diagnostic**.

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/bitboard.py` | 128-bit bitboards as numpy `uint64[..., 2]` lanes, bit `y*11+x` (engine tile order): `from_bool` / `to_bool`, lane shifts, `dil` (Chebyshev-1, column-masked: there is no room for the legacy guard column, 11 x 12 = 132 bits), `dil_n`, `popcount`, `single`, `counts`, `chebyshev_field` |
| `pol_env/Tribes/py/batched/kernels/pbx/threat.py` | `reach(ta, sel, units="enemy"\|"own") -> (stands uint64[g,U,2], covers uint64[g,U,2], tiles int64[g,U])`; `compute_batch(ta, sel, rows, rows_pos) -> (planes f32[g,9,11,11], scalars f32[g,12], legal f32[R',16], ok bool[g])`; `ThreatVecKernel` (`Kernel("pbx.threat", "vec")`), registered on import |
| `pol_env/Tribes/py/batched/kernels/unit_safety.py` | `exposed_units_batch(ta, sel) -> dict of [g,U] arrays` (x, y, kind, hp, max_hp, damage, lethal, exempt, moved, valid, ok), `to_dicts(ex, i)` (the legacy list of dicts), `attack_damage` on arrays |
| `tools/batched/pbx_threat_check.py` | harness: `reach`/`golden`/`fuzz`/`hygiene`/`synthetic`/`blas`/`bench` (reuses `tools/batched/pbx_m5e.py`'s fuzz driver, hygiene and Tally) |
| `pol_env/Tribes/py/tests/test_batched_pbx_threat.py` | the gates (12 tests, about 10 s; no JVM) |

## The flood fill

`_reach` runs the legacy `Board.reach` for every (slot, unit) pair at once on `uint64[g, U, 2]` boards. Per unit it
selects the water or land masks (passable, stop, road) by the unit's tile, its budget `2 * movement` (2, 4 or 6
half steps), and runs at most 6 half steps for all units together, masking units whose budget is spent; the
legacy `if h == budget: c2 |= c1` and the road continuation are applied as masks. Stand = reached minus the other
units of the side; cover = stand (dash) or the source, dilated `range` times, for threat units only. Units are in
ascending tile order (the legacy bit order), padded with empty boards. The test compares every unit's stand and
cover with the legacy Python-int bitboards (converted to tiles) for both sides.

## Exactness (plan M5 porting rule; the gate is np.array_equal, and here also bitwise)

- Per-tile rows. The legacy code forms each of its 21 per-tile rows as a float32 matrix product of bitboard rows
  with weights, then `np.minimum(.., caps).round(6)`. Every row is either dyadic (counts / 4, Chebyshev distances),
  or has at most two non-zero terms on one tile (attack layers are disjoint; city and terrain bonus are disjoint,
  the wall adds one term), so the BLAS result does not depend on the summation order or on fused multiply-adds.
  The kernel writes the same float32 values from integer counts and applies the same minimum and round.
- Legal features. The legacy `_LEGAL_MAP @ [rows at src; rows at dst; near]` (sgemm) is exact for every feature
  except 13 and 14, `(distance to a capital from dst - from src) / 3`: there the two products `+-float32(1/3) * d`
  are inexact, and Accelerate sums them either with a fused multiply-add chain (the source term rounded first:
  a residue of about 3e-8 when the two distances are equal) or as two rounded products (exactly 0). Which one
  depends on the legal list length N, the column j and the operand's memory layout (the legacy operand is not
  C-contiguous because it comes from `flat[:, ps]` gathers). Measured on this Mac (Apple M5, numpy 2.2.6 +
  Accelerate): N = 1 and N = 4 never, N = 5 only the last column, 8 <= N < 16 not for j < 8, otherwise always.
  After `.round(6)` the residue becomes `+0.0` or `-0.0`, so the **sign of zero** of those two features depends
  on (N, j). The kernel does not hard-code this: `_residue_pattern(N)` runs the legacy expression itself (same
  gathers, same concatenate, same matmul) once per new N on a probe and reads the pattern off the result, and it
  raises if the BLAS result is neither 0 nor the fused residue. `_third_feature` then forms the value as the
  chosen summation would. The `blas` gate checks the model against the real legacy product for every N in 1..300
  plus 511-513 and 700, every column and every distance pair (d, s) in 0..10: 11.5M feature values, 0 differences
  after clip and round (signed zeros included). On another BLAS the probe adapts; a BLAS whose results fit
  neither model makes the kernel raise rather than silently differ.
- To know N and j for a requested row, `_classify` reproduces which engine rows `arena_bot.translate_moves`
  expresses (kind, option sets, source / target present, `ruling_city` at the target, the mind-bender CONVERT
  split), in engine row order. With more than 9 own city tiles (a superset test: city improvements owned by the
  viewer) the translation hides some city actions, so those slots are `ok=False` and go to the legacy kernel.
- Masked features are `value * mask` as in the legacy code, so the negative value of a feature that does not apply
  to the action gives `-0.0` exactly as in the legacy code. When a slot's legal list has no unit action, the legacy
  code returns zeros without computing anything; so does the kernel (`any_unit`).
- The divide-by-zero / overflow / invalid-value RuntimeWarnings at `threat.py:558` and `:598` come from Accelerate's
  sgemm raising spurious floating-point flags; the legacy results are finite (no NaN or inf ever reached an
  output in any gate). The kernel makes no BLAS call on data (only the probe, under `warnings.catch_warnings`), so
  it raises no warning (`test_finite_without_warnings` runs it with warnings as errors), and every output is finite.
- Scalars are Python float expressions in the legacy code: computed in float64 here and cast once to float32.
- `exposed_units`: integer arithmetic only. `attack_damage` is the legacy formula in int64 (floor divisions of
  non-negative numbers, guarded exactly where the legacy code returns 0); the greedy loop picks the first maximum
  of the remaining attackers in their original order (what `np.argmax` over the shrinking pool picks). The max
  health is the rule (`stats[2] // 10`, +5 for a veteran): the batched engine never requests the `max_health` or
  `defence` outputs (plan section 3.2); a tick carrying them makes `ok` False.

`ok=False` (legacy fallback) only for: more than 9 own cities, an engine tile index >= 121, a requested row the
translation does not express (the legacy kernel then fails as well), a requested row index outside the slot.

## Gates and results

Every comparison runs the kernel through `KernelSet.run` into a `KernelOut` (NaN-filled buffers) and compares the
group's obs plane slice, obs scalar slice and legal columns with the legacy `compute` (np.array_equal plus a
bitwise comparison, which also catches `-0.0` vs `+0.0`), and with the recorded arrays for golden traces.

| gate | data | result |
|---|---|---|
| reach masks, golden | 8 committed smoke traces, 763 attach points, both sides | 4,781 units: 0 mismatches (stand, cover, tiles, empty padding) |
| L2 golden traces | all 763 attach points (both roles), 17,716 legal rows; vs recorded arrays and vs live legacy | 0 mismatches, 0 bitwise-only, 0 fallbacks |
| exposed_units, golden | the same 763 states | 2,611 own units (969 lethal and not exempt): 0 mismatches |
| L2 fuzz run 1 | 120,000 decisions, seeds 70000-70711 (712 games, turn <= 30), 2,806,126 legal rows | 0 mismatches, 0 bitwise-only, 0 non-finite, 0 fallbacks; reach of every 1st tick: 744,974 units, 0 mismatches |
| L2 fuzz run 2 | 120,000 decisions, seeds 80000-80556 (557 games, turn <= 60), 3,980,583 rows | the same: 0 / 0 / 0 / 0; reach: 842,920 units, 0 mismatches |
| L2 fuzz run 3 | 1,000,032 decisions, seeds 90000-94788 (4,789 games, turn <= 45), 28,434,333 legal rows | 0 / 0 / 0 / 0; reach of every 5th tick: 1,355,671 units, 0 mismatches |
| L2 fuzz run 4 (final code, incl. exposed_units) | 200,016 decisions, seeds 100000-101006 (1,007 games, turn <= 45), 5,469,170 rows | 0 / 0 / 0 / 0; every 2nd tick: reach 667,017 units and exposed_units 522,802 units (35,477 lethal and not exempt), 0 mismatches |
| L2b hygiene | 300 fuzz states (153 with no enemy in view, up to 74 rows): G=1 vs legacy, 1 slot embedded in G=1024, permutation, subset, 0 / 1 / 512 rows, ten own cities (falls back), no capital x3 | 0 mismatches in 2,307 arrays |
| synthetic boards | 1,800 perturbed fuzz states: peace, truce (relation 3: attacks blocked), up to 30 random units of 22 kinds (incl. naval, converters, unknown kind 300) with random health / veteran / moved / attacked, random roads / walls / ports / terrain, random techs | 0 mismatches in 23,400 arrays; reach 13,943 units and exposed_units 7,938 units (1,440 lethal) equal |
| BLAS residue model | N = 1..300, 511-513, 700; every column; every (d, s) | 11,467,412 values, 0 differences |
| fallback rate | all of the above | 0 (gate: <= 0.1%) |
| only its slices | KernelSet.run on a subset of a tick | every other obs element and legal column untouched |
| legacy fallback path | golden traces with every second slot refused | outputs equal, fallbacks counted |

Fuzz details: live engine games in one `EngineBatch` (G=48, lockstep), one decision per playing slot per tick,
both seats (about 50/50); seat policies random (attack-biased), rush and champion (`KEVINZ_CHAMPION_WEIGHTS`, never
copied), the 8 pairings about equally often; tribes random from 2-17 (the champion plays Bardur). Branch coverage
(run 2, kernel `COVER` counters): 193,879 enemy and 649,041 own units, 5,807 slots at peace (zone of control off),
2,364 slots where no fight can start (own "now" map empty), 24,597 slots with a city wall, 56,640 with an enemy
capital in view, 2.3M MOVE / 66k ATTACK / 105k other unit rows, 2.5M rows where features 13/14 hit the signed-zero
case, 418 distinct legal list lengths.

The trainer-level gates of plan M5 (T0-vec and the P7-style DEV episodes check) need the batched env with the
kernel wired in, and are not run here.

How to rerun:

```
export POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
.venv/bin/python -m pytest pol_env/Tribes/py/tests/test_batched_pbx_threat.py        # ~10 s
.venv/bin/python tools/batched/pbx_threat_check.py golden
.venv/bin/python tools/batched/pbx_threat_check.py fuzz --decisions 120000 --seed0 70000 --json out.json
.venv/bin/python tools/batched/pbx_threat_check.py hygiene --samples 300 --seed0 71000
.venv/bin/python tools/batched/pbx_threat_check.py synthetic --samples 300 --seed0 72000
.venv/bin/python tools/batched/pbx_threat_check.py blas --max-n 300
.venv/bin/python tools/batched/pbx_threat_check.py bench [--source golden]
```

The unit test fuzzes 1536 decisions (`POLYVISION_PBX_FUZZ_DECISIONS` sets more) and checks the BLAS model up to
N = 64 (`POLYVISION_THREAT_BLAS_N`).

## Speed (diagnostic)

Microseconds per learner row (one slot's share of a call), best of 5, one process on the shared 10-core Mac.
"legacy" is `threat.compute` alone on an already translated turn (the env pays `translate` once for all groups) /
`unit_safety.exposed_units(turn)`; it is per slot and does not depend on G. "vec G" is one kernel call over G
slots (for the threat kernel: through `ThreatVecKernel`, writing the obs slices and legal columns), divided by G.

Load average about 5-6 (other agents running); legacy numbers were 20-35% lower on a quieter machine earlier, vec
numbers likewise, so read the ratios.

States from the live fuzz (seeds 73000+, mean 17 legal rows per slot):

| | legacy | vec G=1 | vec G=64 | vec G=1024 | speedup at 1024 |
|---|---|---|---|---|---|
| `pbx.threat` (planes + scalars + legal) | 180.6 | 1198 | 83.1 | 50.9 | 3.5x |
| `exposed_units` | 87.1 | 288 | 29.0 | 22.1 | 3.9x |

States from the golden smoke traces (mean 22 rows per slot):

| | legacy | vec G=1 | vec G=64 | vec G=1024 | speedup at 1024 |
|---|---|---|---|---|---|
| `pbx.threat` | 192.3 | 1635 | 74.1 | 47.4 | 4.1x |
| `exposed_units` | 98.3 | 563 | 27.5 | 20.1 | 4.9x |

At G=1024 the threat kernel spends about a fifth each in the enemy flood fill + counts, the own units, the per-tile
rows (box counts, distance fields, round) and the legal gathers.

- At G=1 the vec code is 5-10x slower than legacy (a fixed cost of several hundred numpy calls per call); the
  scheduler should call it on whole ticks.
- `exposed_units_batch` recomputes the enemy reach; a caller that also runs the threat kernel on the same tick could
  share it (not done).

## Registration

`kernels/pbx/threat.py` calls `kernels.register("pbx.threat", "vec", ThreatVecKernel)` on import, and registers the
M5e per-slot legacy stand-in (`m5e_common.LegacyGroupKernel("threat")`) only when no legacy kernel for the name is
registered (M2's `kernels/legacy.py` registers one). `kernels/__init__.py` needs no hook: the batched env imports
the module before `KernelSet.from_flag`. Kernel inputs: `ctx.tick` (tiles, scalars, players, tech, moves_off,
moves), `ctx.legal` (rows per output row; `raw_row` = engine move row), `ctx.extras["engine_names"]` (optional).
Memory and `turns_ended` are not read (the group is stateless).

## Changelog note (for the integrator)

> Batched pipeline M5f: opt-in vec kernel `pbx.threat` (`pol_env/Tribes/py/batched/kernels/pbx/threat.py`, bitboard
> flood fill on uint64[..., 2] lanes in `kernels/bitboard.py`) and a vectorized `unit_safety.exposed_units`
> (`kernels/unit_safety.py`), bit-exact (signed zeros included) against `polybots_extra/threat.py` and
> `tools/unit_safety.py` on the golden traces and over 1M fuzzed decisions. No change to any default path,
> observation, action interface, reward or contract version.

## Incomplete / open

- T0-vec and the P7 DEV episodes gate need the kernel wired into M2's batched env. (Later status: done in the
  wiring milestone, wiring.md.)
- `exposed_units_batch` is not yet called by any reward path (the close-time `unit_exposed` / `exposed_loss` terms
  still call `tools/unit_safety.exposed_units` per slot).
- Slots with more than 9 own city tiles fall back to legacy (rare: fuzz games reach at most 7).
- The BLAS residue model is calibrated at run time per legal list length; it was verified on Apple Accelerate only.
- `tools/batched/bench_batched.py --mode component` is not wired; `pbx_threat_check.py bench` measures the same
  quantity.
