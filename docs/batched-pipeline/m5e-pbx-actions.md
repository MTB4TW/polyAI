# M5e: pbx `actions` group, vec kernel

Status: the kernel is implemented and opt-in (`--kernels pbx.actions=vec`; the default stays `all=legacy`). It is
bitwise equal to the legacy group on every gate below. Nothing in the default path imports it. Speed numbers are
diagnostic.

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/pbx/actions.py` | `compute_batch(ctx, sel, bank)` / `compute_arrays(...)` -> `PbxActions` (planes f32[g,7,11,11], scalars f32[g,26], legal f32[R,27] in `tr.legal` order, ok bool[g], `legal_off`, `legal_row` = engine move row, `legal_type`); `VecKernel` and `LegacyKernel` (the `Kernel` contract, section 3.3); `register()` |
| `pol_env/Tribes/py/batched/kernels/pbx/__init__.py` | empty package file (other M5e groups add theirs beside it) |
| `pol_env/Tribes/py/tests/test_batched_pbx_actions.py` | the gates (unittest; pytest runs it) |
| `tools/batched/fuzz_pbx_actions.py` | the real-game and synthetic fuzz (CLI for the 100k run) |
| `tools/batched/bench_pbx_actions.py` | µs per learner row, legacy vs vec |

## How it works

The kernel reads only `TickArrays.tiles / scalars / moves_off / moves`. It does not need `arena_bot.translate`:

- It classifies every engine move row into our legal type with the same if/elif chain as
  `arena_bot.translate_moves`, written as one `np.select`. The legal set and its order (ascending engine row) are
  therefore exactly `tr.legal` / `tr.arena_index`.
- It builds the board masks per slot in engine tile order and writes the outputs in [x][y] order through
  `spec.TRANSPOSE`.
- It keeps the legacy dtype path:
  - integers first;
  - float64 where legacy divides Python numbers or float64 arrays;
  - float32 where legacy computes in float32 (star cost, stars after, tiles revealed), with the same weak-scalar
    constants;
  - the cast to float32 at the same point as legacy.
- `n_legal_log` comes from a table computed with `math.log1p`, as legacy does.
- The Chebyshev distance to the nearest set member is an exact integer transform. It is evaluated only at the
  distinct (slot, tile) pairs that the MOVE rows need.

The legal rows of `compute_batch` follow translate order. `PbxActions.gather(offsets, raw_row)` remaps them to a
LegalCSR, which is what `VecKernel` does when `ctx.legal` is set. The per-row features depend only on the row and
the slot, so any row order works. The scalars and planes always use the full translated set: the 512 cap and the
catalog filters do not apply here, which matches legacy.

**`ok` / fallback.** `ok` is False in three cases:

- the mover owns more than `MAX_OWNED_CITIES` (9) visible cities. `arena_bot._cap_owned_cities` then hides cities
  and drops their actions, and the kernel does not model this;
- a translated row has a tile index past the board (the engine never produces one);
- a LegalCSR row is not one of the slot's translated rows.

Those slots go to the legacy kernel. On real games the fallback rate is 0.

**`actions.py:331` (the divide-by-zero warning).** The warning comes from the float32 mat-vec
`near2[d_k] @ u` / `near1[d_k] @ u`. It is the BLAS's floating-point flags (Accelerate), not a real division:

- the operands are 0/1 floats and each sum covers at most 25 tiles, so the result is an exact small integer in
  any order;
- no NaN or inf can reach the outputs. The only divisions are by `max(stars, 1)`, `need >= 2` and constant scales;
- the gates assert finite outputs, and legacy is finite on every state too.

The kernel computes the same product (float32 against the 0/1 neighbourhood matrix) under
`np.errstate(all="ignore")`.

**Signed zeros.** I checked every output for bits `0x80000000`. Legacy produces no -0.0 in this group: 0 such
values over the 35,135 states of the `full` traces. The bitwise gates would catch any difference.

## Gates (last run)

Every comparison checks equal bytes plus shape and dtype (stricter than `np.array_equal`: it also catches signed
zeros), for:

- planes;
- scalars;
- legal rows;
- the engine row of each legal row.

| gate | result |
|---|---|
| committed golden traces (`smoke`, 8 games): every state, both seats (the mover), against legacy translate + `actions.compute` | 1,322 states, 30,167 legal rows, 0 mismatches, 0 fallbacks |
| the same, every attach point against the values the trace recorded (learner and snapshot roles) | 763 attach points, 0 mismatches |
| uncommitted `full` + `edge` traces (`POLYVISION_BATCHED_PBX_TRACE_SETS`, from the batched-B worktree) | 38,002 states, 985,408 legal rows, 19,873 attach points, 0 mismatches, 0 fallbacks |
| fuzz, real games: `fuzz_pbx_actions.py --decisions 100000 --G 32 --workers 2 --synthetic 2` (map seeds 31000-31250, 251 games; random / attack-biased / rush / champion / scripted mind-bender, a policy per seat, both seats) | 100,000 decisions, 5,292,169 legal rows, 0 mismatches, 0 non-finite, 0 fallbacks (rate 0.0) |
| fuzz, synthetic (mutated copies of the same states; legacy is the oracle) | 6,250 states, 502,809 rows, 0 mismatches, 927 fallbacks (the over-9-cities mutation, by design), 0 legacy errors |
| earlier fuzz runs (before the speed changes; 100k long games and 50k short games with `--synthetic 8`, seeds 32000-32237) | 150,016 real and 15,629 synthetic decisions, 0 mismatches |
| batch hygiene: one slot in G=1024 equals G=1 (29 slots); permutation of 1024; subsets of 1, 2, 63, 64, 513; a slot selected twice | equal |
| ragged extremes against legacy and against G=1: no legal action, only END_TURN, >= 512 legal rows, no visible enemy, exactly 9 owned cities; over 9 owned cities -> ok=False | equal / fallback |
| dispatcher: `KernelSet.from_flag("pbx.actions=vec").run` with a shuffled LegalCSR, against `pbx.actions=legacy` | `out.obs` and `out.feats` byte-equal; fallbacks = the over-9-city slots; only the group's obs slices and legal columns are written |

Legal types covered in the real 100k fuzz (rows): MOVE 3.4M, BUILD_ROAD 400k, BUILD 385k, RESEARCH 253k, SPAWN
228k, DISBAND 144k, DESTROY 119k, END_TURN 96k, RESOURCE_GATHERING 95k, BURN_FOREST 64k, ATTACK 51k, RECOVER
29k, BREAK_PEACE 14k, EXAMINE 5.8k, CAPTURE 5.1k, LEVEL_UP 3.5k, MAKE_VETERAN 1.3k, HEAL_OTHERS 910, CONVERT 870.
The largest legal list had 919 rows, and 230 states had at least 512.

Run the tests (about 10 s; JDK not needed; champion games need `KEVINZ_CHAMPION_WEIGHTS`):

    .venv/bin/python -m pytest -q pol_env/Tribes/py/tests/test_batched_pbx_actions.py
    POLYVISION_PBX_ACTIONS_FUZZ=100000 ...           # the in-test fuzz size (default 1500)
    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/fuzz_pbx_actions.py \
        --decisions 100000 --G 32 --workers 2 --synthetic 2

Not run: T0-vec (T0 rerun with the kernel on) and the P7 DEV-episodes check. Both need the M2 slot machine to call
kernels, and it is not in this branch.

## Speed (diagnostic)

`tools/batched/bench_pbx_actions.py` on the `full` traces (35,135 states, 31.6 engine rows per state on
average), Apple-silicon Mac. The Mac was heavily loaded during the run (load average 19-26 on 10 cores, from about
8 agents), so absolute numbers are inflated. Legacy and vec ran in the same process back to back. Three runs:

| µs per learner row | run 1 | run 2 | run 3 |
|---|---|---|---|
| legacy `actions.compute` (translation given) | 166 | 159 | 142 |
| legacy `translate` (vec does not need it, but the encoder and other groups still do) | 393 | 709 | 627 |
| vec, G=1 | 570 | 513 | 501 |
| vec, G=64 | 29.0 | 28.6 | 25.8 |
| vec, G=1024 | 18.2 | 18.3 | 16.1 |

On `smoke`: legacy 133, vec G=1 870, G=64 27, G=1024 17.

So the vec kernel is about 5x faster than the legacy group at G=64 and about 8-9x faster at G=1024. At G=1 it is
3-4x slower than legacy, because of a fixed cost per call (about 0.5 ms of numpy calls). Below a few slots per call,
use the legacy kernel. At G=1024, about half of the remaining time is the MOVE context (the nearest-set distances
and tiles revealed), and about a fifth is the row classification.

## Integration notes (for the integrator)

- Registration: importing `pol_env.Tribes.py.batched.kernels.pbx.actions` registers `("pbx.actions", "vec")`, plus
  a per-slot `("pbx.actions", "legacy")` when nothing registered one yet. `kernels/__init__.py` was not edited.
  For `KernelSet.from_flag("pbx.actions=vec")` to work without the import, `kernels/__init__.py` (or M2's
  `kernels/legacy.py`) needs a lazy autoload. Suggested: in `KernelSet._kernel`, on a missing key, import
  `pol_env.Tribes.py.batched.kernels.pbx.<group>` for `pbx.<group>` names and retry. When M2 registers its own
  legacy `pbx.actions` kernel, it should be imported first so it wins, or this module's legacy kernel can be
  dropped.
- Names: the kernel reads the engine names from `ctx.extras["engine_names"]`, else `ctx.tick.names`, else
  `polybots_env.engine_names(import_engine())`.
- The group is stateless and does not read memory. The kernel writes the role-0 obs slices; the privileged obs
  keeps the pbx block zero, so the kernel is not called for it.

## Changelog note (to fold into CHANGELOG.md)

Batched pipeline M5e (pbx `actions` group): opt-in `vec` kernel `pbx.actions` (`kernels/pbx/actions.py`), bitwise
equal to `polybots_extra/actions.py` on the golden traces and on 100k fuzzed decisions, with per-slot legacy
fallback for movers with more than 9 visible cities. New fuzz and benchmark tools: `tools/batched/fuzz_pbx_actions.py`
and `bench_pbx_actions.py`. No change to the environment, observation or checkpoints, and no contract bump. The
default stays `all=legacy`.
