# M5e: vec kernels for pbx terrain, territory and opponent

Status: implemented, opt-in and default-off (`--kernels pbx.terrain=vec,pbx.territory=vec,pbx.opponent=vec`;
the default stays `all=legacy`). Nothing in the training or evaluation path imports these modules yet. The
batched scheduler (M2) wires the kernels in. The speed numbers below are **diagnostic**.

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/pbx/__init__.py` | package docstring only; it imports no group module |
| `pol_env/Tribes/py/batched/kernels/pbx/m5e_common.py` | `PbxInputs` (the selected slots' planes, players, tech, turns_ended, memory, decoded legal rows), output slices and writing, a per-slot legacy kernel, `register_group` |
| `pol_env/Tribes/py/batched/kernels/pbx/{terrain,territory,opponent}.py` | `compute_batch(inp) -> (planes f32[g,C,11,11], scalars f32[g,S], legal f32[R',F], ok bool[g])`, registered as `pbx.<group>` / `vec` on import |
| `tools/batched/pbx_m5e.py` | parity harness (golden, fuzz, hygiene), benchmark, and the unittest mixin |
| `pol_env/Tribes/py/tests/test_batched_pbx_{terrain,territory,opponent}.py` | the gates, one file per group |

## Kernel inputs (beyond the frozen contract)

The contract (`kernels/__init__.py`) leaves per-slot side inputs to `ctx.extras`. These kernels read:

- `ctx.tick`: `TickArrays` (tiles, scalars, players, tech, moves_off, moves).
- `ctx.legal`: the tick's `LegalCSR`, with rows per output row. `raw_row` is the slot's engine move row. Every row
  must be one that `arena_bot.translate` expresses, which the catalog guarantees. A row whose engine kind the
  decoder does not know makes its slot `ok=False`. Features are per row, so the CSR may hold any subset of rows,
  in any order, with repeats.
- `ctx.extras["pbx_memory"][slot]`: the memory dict of the seat to move. It is the same dict object the legacy env
  passes as `polybots_extra.Ctx.memory`. It can be None (no memory). If the key is missing, no slot has memory.
- `ctx.extras["turns_ended"][slot]`: the mover's `turns_ended`. If it is missing, the kernels fall back to
  `ctx.state.turns_ended[slot, viewer]`, then to `ctx.games[slot].turns_ended`.
- `ctx.extras["engine_names"]` (optional): defaults to the installed engine's names.

## The stateful parts

The task was to leave temple age, territory deltas and opponent sticky state "ok=False/legacy" for M5g. They stay
**legacy code, run per slot inside the vec kernel**, with `ok=True`:

- terrain calls `polybots_extra.terrain._temple_levels` itself, on the slot's own memory dict. Slots with a temple
  level also compute the level sums with the legacy float32 expression, because `level / 5` is not dyadic.
- territory runs the legacy `memory["territory"]` bookkeeping step for step (`_memory_vals`).
- opponent updates `ours` / `road_other` in place and does the contact / tribe / evidence steps in the legacy
  order. `close_bits`, `math.log1p` and `math.tanh` are the legacy functions, memoised.

Why not `ok=False`: the learner always has memory. Every slot would fall back, which breaks the 0.1% ceiling, and
`ok=False` on a memory condition could not be decided before the memory is touched. Results are exact: the memory
digest of each group equals the legacy digest after every call (see the gates). M5g replaces these three per-slot
blocks with a `MemoryBank`. Each block is a separate function or loop, so it can be replaced on its own.

Memory safety: `ok` is decided from the inputs only (board size, legal rows, a reused opponent dict with another
board size) **before** any memory is touched. A slot whose `ok` is False is therefore updated once, by the legacy
rerun. `test_legacy_fallback_path` checks this by refusing every second slot.

## Exactness rules followed

- Masks and counts are integers. Sums of 0/1 or dyadic values (supply / market levels, n/4, n/8) are exact in any
  order.
- Scalars that the legacy code builds from Python floats are computed in float64 and cast once to float32.
  Scalars that the legacy code builds in float32 (terrain's fractions and level sums, under NEP 50 with numpy
  2.2.6) are computed in float32.
- Where the legacy code multiplies by `sign` only inside a branch, the vec code writes the branch result only
  where the branch runs. This applies to the supply, market and producer planes, the temple plane and the
  proximity plane. As a result, `-0.0` vs `+0.0` matches bitwise: 0 bitwise-only differences in every run.
- `round()` on the territory centroid uses `np.rint` (half-to-even, like Python's `round` on floats). The nearest
  enemy territory distance comes from a chebyshev distance transform (repeated 3x3 dilation), which yields the
  same integers as the legacy `[121,121]` matrix minimum.

## Registration

Each module calls `kernels.register("pbx.<group>", "vec", ...)` when imported. It also registers a per-slot
legacy kernel (`LegacyGroupKernel`: turn from the tick, `translate`, the group's `compute`), but only when no
legacy kernel for that name is registered yet. The dispatcher needs a legacy kernel for its fallback, and M2's
`kernels/legacy.py` does not exist yet. If M2 registers its own, import it before these modules, or remove the
conditional registration. `kernels/__init__.py` needs no hook. The batched env only has to import
`pol_env.Tribes.py.batched.kernels.pbx.{terrain,territory,opponent}` before calling `KernelSet.from_flag`.

## Gates and results

Every comparison runs the kernel through `KernelSet.run` into a `KernelOut`. It reads back the group's obs plane
slice, obs scalar slice and legal columns, and compares them with `np.array_equal` plus a bitwise check against
the legacy `compute` (and against the recorded arrays for golden traces). It also compares the group's memory
digest with the legacy one after every call.

| gate | data | result |
|---|---|---|
| golden traces | all 8 committed smoke traces, all 763 attach points (both roles), replayed in lockstep ticks across traces; vs the recorded arrays and digests and vs live legacy | 0 mismatches, 0 bitwise-only, 0 digest mismatches, 0 fallbacks, per group (4578 arrays and 1526 digests each) |
| live fuzz, run 1 | 2 x 60,000 decisions per group (seeds 31000-31362, 41000-41363; 727 games) | 0 mismatches, 0 bitwise-only, 0 non-finite, 0 digest mismatches, 0 fallbacks (198,000 arrays per group per run) |
| live fuzz, run 2 (final code) | 2 x 500,016 decisions per group (seeds 50000-52811, 60000-62820; 5,633 games, 23.8M legal rows) | the same: 0 / 0 / 0 / 0 / 0 (1,650,096 arrays per group per run; 1,100,064 kernel slot-calls, fallback 0) |
| batch hygiene, fuzz states | 600 states (273 with no enemy in view, up to 130 legal rows, up to 7 own cities) | 0 mismatches in 4407 arrays per group |
| batch hygiene, golden states | 763 states (130 with no enemy, up to 143 rows) | 0 mismatches in 5547 arrays per group |
| legacy fallback path | smoke traces with every second slot refused | outputs and digests equal; fallbacks counted |

The fuzz runs live engine games in one `EngineBatch` (G=48, lockstep), with one decision per playing slot per tick
and both seats. Seat policies are random (attack-biased), rush and champion (`KEVINZ_CHAMPION_WEIGHTS`, never
copied). There are 8 pairings of these, about equally often, and seat decisions split 49% / 51%. Tribes are
random from 2-17 (the champion plays Bardur), so the four special tribes' trees are exercised. A game stops at
turn 30 or 500 decisions. Every 10th tick also compares the memoryless case (memory=None). All data seeds are
>= 30000.

Hygiene covers:
- embedding: one selected slot of a G=1024 tick equals G=1;
- a random permutation and a subset of one tick;
- 0, 1 and 512 legal rows (the slot's rows repeated) in one tick;
- two synthetic extremes written into real states and translated again: ten owned cities, each ruling its own
  tile (the "9 cities" extreme; 20-turn games reach at most 7), and no capital at three levels (the territory
  reference falls back to own territory, own units, then the board centre; no fuzz game reaches these, because
  every game keeps its capital).

Branch coverage of run 2, from the kernels' `COVER` counters (per process, about 550k slot-calls):
- terrain: supply branch about 24k slots, producer branch about 23k, temple level about 7-8k, market build rows
  456-621, supply-building build rows about 40k, producer build rows about 300k;
- territory: tile effects about 46k, ruin hints about 21k, enemy land whose city is unseen about 160k, mountain
  vision rows about 490k, the capital reference only (the fallbacks are covered by the synthetic hygiene states);
- opponent: special enemy tribes about 90k, road evidence about 27k, peace about 10k, research hits about 150k.

The trainer-level gates of plan M5 (T0-vec and the P7-style DEV episodes check) need the batched env (M2) and are
not run here.

How to rerun:

```
export POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
.venv/bin/python -m pytest pol_env/Tribes/py/tests/test_batched_pbx_{terrain,territory,opponent}.py   # ~30 s
.venv/bin/python tools/batched/pbx_m5e.py golden
.venv/bin/python tools/batched/pbx_m5e.py fuzz --decisions 500000 --seed0 50000 --json out.json      # ~16 min
.venv/bin/python tools/batched/pbx_m5e.py hygiene --samples 600 [--source golden]
.venv/bin/python tools/batched/pbx_m5e.py bench [--source golden]
```

The unit tests fuzz 1536 decisions per group (`POLYVISION_PBX_FUZZ_DECISIONS` sets more) and set the fallback
ceiling at 0.1%.

## Speed (diagnostic)

The table gives microseconds per learner row (one slot's share of a kernel call, including writing its obs slices
and legal columns), best of 5. The machine is the shared 10-core Mac, one process, with a load average of about
14 from other agents. Two runs on fuzz states agreed within 3%.

- "legacy" is the group's `compute` alone, on an already translated turn. The legacy env pays `translate` once per
  decision for all groups, so it is left out. It is per slot and does not depend on G.
- "vec G" is one kernel call over G slots, divided by G.

States from the live fuzz (mean 17 legal rows per slot):

| group | legacy | vec G=1 | vec G=64 | vec G=1024 | speedup at 1024 |
|---|---|---|---|---|---|
| terrain | 48.6 | 210.4 | 20.8 | 17.7 | 2.7x |
| territory | 59.8 | 256.5 | 17.8 | 13.7 | 4.4x |
| opponent | 24.0 | 162.6 | 8.5 | 5.9 | 4.1x |
| sum | 132.4 | 629.5 | 47.1 | 37.3 | 3.6x |

States from the golden smoke traces (mean 23 rows per slot):

| group | legacy | vec G=1 | vec G=64 | vec G=1024 |
|---|---|---|---|---|
| terrain | 43.1 | 179.3 | 17.8 | 16.4 |
| territory | 53.4 | 236.8 | 15.8 | 13.0 |
| opponent | 23.5 | 147.5 | 7.7 | 5.3 |

- At G=1 the vec kernels are 4-7x slower than legacy, because a fixed cost of a few hundred numpy calls is paid per
  call. The scheduler should call them on whole ticks, not on single slots.
- Under heavy load (load average above 20) every number was 3-8x higher, for legacy and vec alike.
- The remaining per-slot Python is the stateful bookkeeping: about 1-4 µs per slot per group.

## Changelog note (for the integrator)

> Batched pipeline M5e: opt-in vec kernels `pbx.terrain`, `pbx.territory`, `pbx.opponent`
> (`pol_env/Tribes/py/batched/kernels/pbx/`), bit-exact against `polybots_extra` on the golden traces and 1M fuzzed
> decisions. The stateful parts run the legacy bookkeeping per slot until M5g. There is no change to any default
> path, observation, action interface or contract version.

## Incomplete / open

- The stateful parts are still per-slot legacy code inside the vec kernel. Moving them to a `MemoryBank` is M5g.
- T0-vec and the P7 DEV episodes gate need M2's batched env.
- No `full` or `edge` trace sets were on disk. Only the committed smoke set was replayed, and the golden test also
  takes `POLYVISION_BATCHED_TRACES=dir1,dir2`.
- `tools/batched/bench_batched.py --mode component` is not wired. `pbx_m5e.py bench` measures the same quantity
  for these three groups.
- The legacy kernel registered here is a stand-in until M2's `kernels/legacy.py`; see "Registration".
- `kernels/pbx/__init__.py` is new. Other M5e agents may create the same file, so keep whichever docstring; the
  file imports nothing.
