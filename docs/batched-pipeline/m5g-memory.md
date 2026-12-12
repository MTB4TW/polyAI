# M5g: memory banks and the stateful pbx parts

Status: implemented, opt-in and default-off. Enable it with `--kernels pbx.memory=vec,pbx.territory=vec,pbx.opponent=vec,pbx.terrain=vec`
plus a `MemoryBank` in `ctx.extras["pbx_bank"]`. The default stays `all=legacy`. Nothing in the training or
evaluation path imports these modules yet. The speed numbers below are **diagnostic**.

## Files

| file | what |
|---|---|
| `pol_env/Tribes/py/batched/kernels/pbx/memory_bank.py` | **new**: `MemoryBank(G, roles=2)` (SoA arrays `[role, slot, ...]`), `observe(ctx, sel, role)`, export / import to the legacy dict format, `digest` |
| `pol_env/Tribes/py/batched/kernels/pbx/memory.py` | **new**: `pbx.memory` vec kernel (reads the bank after its observation) |
| `pol_env/Tribes/py/batched/kernels/pbx/{terrain,territory,opponent}.py` | the per-slot dict bookkeeping F6 left in place is now replaced by bank reads (temple first-seen turn, territory end-of-turn counts, opponent sticky state) |
| `pol_env/Tribes/py/batched/kernels/pbx/m5e_common.py` | bank plumbing: `roles_of`, `inputs_without_rows`, bank mode vs dict-compatible mode, a bank-aware legacy kernel |
| `tools/batched/pbx_memory.py` | parity harness (golden, fuzz, synthetic, hygiene, fallback) and benchmark |
| `pol_env/Tribes/py/tests/test_batched_pbx_memory.py` | the gates |

## The bank

The bank holds, per (role, slot), everything a seat's legacy memory dict holds (design_parity section 5 row 6).
Grids are flat `[x][y]` (x * 11 + y, the legacy arrays' C order), so `np.nonzero` order matches the legacy code.

- **memory group**:
  - `turn`, `decisions` and `ver`;
  - `seen_turn`, `own_death_turn` and `enemy_death_turn` (int64 `[121]`), `seen_attack` (f32) and `former_city`;
  - ghosts as int16 `[16, 4]` plus an int8 count (E4: `MAX_GHOSTS = 16`; importing more raises, and no overflow
    path exists);
  - the seven `since` grids, own damage (f32) and its memory-layout bit;
  - the eleven counters;
  - the previous view (`_Snap`: 12 grids, `n_own`, `n_enemy`, `peace`);
  - the `(turn, ver)`-keyed `static` cache (12 f32 planes plus 25 f32 scalars).
- **territory**: `te`, `cur` (3), `ref` (3), `max_enemy`, plus which keys exist.
- **terrain**: the game turn each temple was first seen (int64 `[121]`, engine tile keys like the legacy dict;
  `NEVER` means absent) and `last_turn`.
- **opponent**: `contact`, `contact_turn`, `tribe`, `evidence` (uint64), `ours` and `road_other` (bool `[121]`).

`observe(ctx, sel, role)` is one observation point. It runs the four groups' state updates as array code over the
slots (`memory._update` with `_within_turn` / `_turn_boundary`, then the `static` refresh; the territory, temple and
opponent bookkeeping). It covers the slots with role >= 0 and accepted inputs. The rules are the plan's port rules:
integer masks and counts first, float64 where the legacy code uses Python floats, float32 at the same points.

- **Data-dependent branches.** Rare cases run per slot, but only on the slots where they occur: unobserved own
  moves at a turn boundary (the "excess" fix with its stable argsort) and ghost creation (the sorted candidate
  list). Ghost filtering, the ghost plane and everything else is vectorised over (slot, ghost index).
- **Once per tick.** Each (group, role, slot) is observed at most once per tick object. Like the legacy
  `turn_obj` identity guard, which keeps the last turn object per seat dict, the bank keeps per (group, role,
  slot) the sequence number of the tick object that last observed it. Ticks of other slots or of the other role
  in between (e.g. the opponent seat's tick on role 1) do not reset it; tick A, B, A on the same (role, slot)
  observes three times, as the legacy dict does. The bank holds a reference to each tick object it numbered (so
  its `id` cannot be reused) and drops ticks no (group, role, slot) still refers to. The other groups' updates are
  idempotent, so the guard is exact for them too.
  - The scheduler calls `observe` at each observation point: every `_observe`, including auto-EndTurn states, and
    every `PolicySeat.move`, never the forced cap EndTurn.
  - Or it lets the kernels do it. Each vec kernel observes its own group (a no-op if already done) and then only
    reads.
- **Roles.** `ctx.extras["pbx_role"]` (preferred) or `ctx.role` is an int array over **all G slots** of the tick,
  indexed by slot: 0 is the learner, 1 the opponent, -1 no memory (all-zero outputs, as the legacy `memory=None`
  path). It is indexed by slot, not by position in `sel`, because one TickContext serves several selections (the
  fallback re-runs a subset of `sel`). Bank mode raises if neither is given or the shape is not `(G,)`; there is
  no silent default to role 0. Note for the integrator: the frozen `TickContext` docstring ("the role of each
  selected slot") is ambiguous; in bank mode it must be the per-slot array described here.
- **New games.** `bank.reset(slots, roles=None)` gives a fresh, empty memory. The legacy "turns went backwards"
  resets (memory, territory, terrain) are reproduced too.

Exactness details:
- **Damage sum.** The own-damage sum is a float32 sum whose order follows the legacy array's memory layout:
  Fortran after a turn boundary (`np.where` on `[x][y]` views of the engine tiles), C after a within-turn move of a
  damaged unit (`ndarray.copy`). The bank keeps that bit. Slots with three or more damaged units run the legacy
  expression on arrays of the same layouts. With at most two non-zero terms, any order gives the same float32.
- **The `static` cache.** It is kept, not recomputed. The legacy code reuses it while `(turn, ver)` is unchanged,
  even when the view changed (new tiles explored), and its outputs read the stale arrays.

## Kernel modes

- **Bank mode.** `ctx.extras["pbx_bank"]` holds a MemoryBank indexed by slot. This is the production path.
- **Dict-compatible mode.** `ctx.extras["pbx_memory"]` holds the legacy dicts, as before; F6's tests use it.
  - The kernel imports the group's state into a temporary one-row-per-slot bank, runs the same code and exports
    the state back into the same dict objects (in place).
  - The memory group's guard is a `turn_obj` token: the tick object and the slot.
  - This path is slower than F6's per-slot bookkeeping (opponent about 16 µs per row vs 5 in bank mode at G=1024).
    It exists only for compatibility.
- **Legacy fallback.** A slot a vec kernel refuses is refused before the bank is touched. The legacy kernel then
  exports the group's state, runs the oracle's `compute`, imports the result and marks the slot observed.
  - If the slot was already observed this tick, the memory group's exported `turn_obj` is set to the turn the
    oracle sees, so its guard skips a second update.
  - Mixed configurations (some groups legacy, some vec, one bank) work the same way.

Registration: `memory.py` calls `m5e_common.register_group("memory", compute_batch)` when imported. For the four
stateful groups it always registers the legacy kernel as a `BankAwareLegacyKernel`, which wraps whatever legacy
kernel was registered before (M2's `PbxGroupKernel` if `kernels/legacy.py` was imported first). With
`ctx.extras["pbx_bank"]` it runs the bank-aware `LegacyGroupKernel`; otherwise the wrapped kernel (or
`LegacyGroupKernel` if none), so the non-bank behaviour is what it was for either import order. M2's
`register_all` keeps an existing registration, so the order no longer matters. As a backstop, a vec kernel in bank
mode raises if the registered legacy kernel is not bank-aware (`require_bank_aware_legacy`), instead of letting a
fallback leave the bank stale. `kernels/__init__.py` needs no hook. The batched env imports
`pol_env.Tribes.py.batched.kernels.pbx.{memory,terrain,territory,opponent}` and puts the bank and roles into the
`TickContext`. For M5h, the opponent seat's bank is role 1.

## Gates and results

Every comparison runs the four vec kernels through `KernelSet.run` into a `KernelOut`. It compares each group's obs
plane slice, obs scalar slice and legal columns with the legacy group's `compute` on the slot's own legacy dict
(np.array_equal plus a bitwise check). After every observation point it also compares the digest:
`MemoryBank.digest(role, slot)`, the bank exported to the legacy dict format and hashed with
`tools/batched/traces.digest`, against the legacy dict's digest, for the whole seat memory and for each of the four
groups.

| gate | data | result |
|---|---|---|
| golden traces, bank mode | all 8 committed smoke traces, all 763 attach points (both roles), lockstep ticks; explicit `observe` on even ticks, the kernels' own observation on odd ticks; vs the recorded arrays and digests (whole memory and 4 groups) and vs live legacy | 0 mismatches, 0 bitwise-only, 0 digest mismatches (1,526 per group plus 1,526 whole-memory), 0 fallbacks |
| golden, kernels observe alone | the same, no explicit `observe` | the same |
| golden, dict-compatible mode | `pbx_m5e.golden` with all four groups (`test_dict_mode_golden_with_memory`) | 0 / 0 / 0 for all four groups |
| interleaved ticks | tick A slot 0, tick B slot 1 (or slot 0 role 1), tick A slot 0; and A, B, A on one slot (`test_guard_per_slot_interleaved_ticks`) | decisions and memory digest equal legacy |
| fallback registration | M2's legacy kernels registered first, then the pbx modules (`test_bank_aware_legacy_regardless_of_import_order`) | bank-aware wrapper; a non-bank-aware legacy kernel raises in bank mode |
| live fuzz, bank mode | 2 x 250,032 decisions (seeds 70000-71291, 80000-81285; 2,578 games, turn limits 30 / 60 / 100; G=48 lockstep; both seats with memory, seat decisions 49% / 51%; the 8 random / rush / champion pairings about equally; explicit `observe` on even ticks; every 10th tick also without memory) | 0 mismatches, 0 bitwise-only, 0 non-finite, 0 digest mismatches (500,064 whole-memory plus 500,064 per group), 0 fallbacks (550,080 kernel slot-calls per group); 1,650,240 arrays per group |
| synthetic memory states | 2,289 states (3 per golden attach point): perturbed previous views (moves, losses, enemy arrivals / departures next to the clouds, damage, retaliation, peace, captures), 0-16 ghosts, damage with up to 8 units in C or F layout, death / seen turns, former cities, temples (30%), ten owned cities (258 states), dicts reused for a new game (memory / territory / terrain); both modes (within 1,168, boundary 989, reused 132) | 0 mismatches, 0 digest mismatches in 6,867 arrays per group |
| batch hygiene | 763 golden states (130 with no enemy in view, up to 143 rows, 22 with ghosts): embedding (one slot of a G=1024 tick and bank, the other slots with other memories and roles), a permutation, a subset, and 0 / 1 / 512 legal rows | 0 mismatches in 5,457 arrays per group, 0 digest mismatches (1,819) |
| legacy fallback path | each group's vec kernel refuses every second slot (356 per group): bank-aware legacy export / compute / import | outputs and digests equal for all groups |
| mixed | `pbx.memory` and `pbx.opponent` legacy, the others vec, on one bank | equal |
| export / import round trip | every state of a short fuzz | digest identical |

Branch coverage of the synthetic run, from `memory_bank.COVER`:
- within-turn updates: 1,168 rows, of which 741 with kills, 234 that broke peace, 440 with a unit drop, 240 that
  moved damage;
- turn boundaries: 989 rows, of which 660 with the excess fix, 19 with unseen kills, 708 with damage, 100 with
  retaliation, 137 with lost cities, 165 with villages taken;
- ghosts: 1,043 created, 1,415 consumed, 7,879 expired, 5 trims at the cap;
- territory and temples: 159 territory clears, 1,171 territory reference shifts, 665 slots with temples, 350 game
  turns that went back;
- damage sums with three or more units on the legacy-layout path: 574.

Branch coverage of the fuzz (both runs, organic play):
- 404,240 within-turn and 90,669 boundary updates, 5,155 fresh states;
- kills: 20,173 within-turn, 1,343 by retaliation; 768 broken peace;
- 3,782 unit drops, 9,118 moved damages;
- ghosts: 4,621 created, 3,530 consumed, 800 expired;
- 562 cities lost, 1,215 villages taken by the enemy, 10,299 captures;
- 21,374 slots with temples, 5,107 first contacts;
- 368 damage sums on the legacy-layout path.

Organic play never trimmed ghosts at the cap and reached the excess fix once. Unseen kills, territory clears and game
turns that went back never occur in it. The synthetic states cover all of these.

The unit tests run the golden gates, a 1,920-decision fuzz (`POLYVISION_PBX_FUZZ_DECISIONS` sets more), 270
synthetic states and hygiene on 90 fuzz states. They assert the branch counters above are non-zero and the fallback
rate is at most 0.1%. The trainer-level gates of plan M5 (T0-vec and the P7 DEV episodes check) need the batched env
to own the bank. They are not run here.

How to rerun:

```
export POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
.venv/bin/python -m pytest pol_env/Tribes/py/tests/test_batched_pbx_memory.py            # ~30 s
.venv/bin/python tools/batched/pbx_memory.py golden
.venv/bin/python tools/batched/pbx_memory.py fuzz --decisions 250000 --seed0 70000 --max-turn 30 60 100
.venv/bin/python tools/batched/pbx_memory.py synthetic --source golden --seed0 75000
.venv/bin/python tools/batched/pbx_memory.py hygiene --source golden
.venv/bin/python tools/batched/pbx_memory.py fallback
.venv/bin/python tools/batched/pbx_memory.py bench --source golden
```

## Speed (diagnostic)

The table gives microseconds per learner row, best of 5, on the 763 golden states (mean 23-25 legal rows per slot).
The machine is the shared 10-core Mac, one process, with two fuzz processes and other agents running.

- **legacy**: the group's `compute` on a translated turn with the slot's dict. It runs per slot and does not depend
  on G.
- **vec**: one kernel call over G slots (its own observation included), divided by G.
- **read**: the same call on slots already observed this tick.
- **observe**: all four groups' updates in one call.

| group | legacy | vec G=1 | vec G=64 | vec G=1024 | read G=1024 | speedup at 1024 |
|---|---|---|---|---|---|---|
| memory | 102.0 | 431.8 | 24.8 | 15.5 | 6.9 | 6.6x |
| territory | 86.0 | 402.3 | 24.1 | 17.9 | 17.7 | 4.8x |
| opponent | 38.3 | 290.3 | 9.5 | 5.2 | 4.6 | 7.4x |
| terrain | 60.4 | 333.3 | 25.1 | 21.7 | 20.6 | 2.8x |
| sum | 286.7 | 1457.7 | 83.5 | 60.3 | | 4.8x |
| observe (all four) | | 478.7 | 22.0 | 12.1 | | |

- At G=1 the vec path is 4-8x slower than legacy, because it pays a fixed cost of a few hundred numpy calls. Call
  it on whole ticks.
- The memory update is about 9 µs per row of the 15.5 at G=1024. Per-slot Python remains only for the excess fix
  and ghost creation, on the slots where they occur.

## Changelog note (for the integrator)

> Batched pipeline M5g: opt-in `MemoryBank` (`pol_env/Tribes/py/batched/kernels/pbx/memory_bank.py`) and vec kernel
> `pbx.memory`. The stateful parts of `pbx.terrain` / `pbx.territory` / `pbx.opponent` now read the bank instead of
> running the legacy bookkeeping per slot. All of it is bit-exact against `polybots_extra`, outputs and memory
> digest after every observation point, on the golden traces, a 500k-decision fuzz and synthetic states. There is
> no change to any default path, observation, action interface or contract version. The bank's once-per-tick guard
> is per (group, role, slot) like the legacy `turn_obj`; the stateful groups' legacy kernel is bank-aware whatever
> the import order; bank mode requires explicit per-slot roles.

## Incomplete / open

- (Later status: done in the wiring milestone, wiring.md: each shard's ObservePipeline owns one bank, and T0-vec /
  P7 pass with it. The next two sentences describe the state at M5g.)
- The slot machine (M2) does not own a bank yet. Wiring the bank into `SlotEnv` / the batched scheduler and its
  observation points, and running T0-vec and the P7 DEV episodes check with it, belongs to the integration step.
  See the integration note above for the legacy-fallback registration.
- No `full` or `edge` trace sets were on disk. Only the committed smoke set was replayed; the golden test also takes
  `POLYVISION_BATCHED_TRACES=dir1,dir2`.
- The fuzz harness has no env-level decision cap or deferred captures. The turn-boundary "excess" fix and unseen
  kills are covered by the synthetic states (660 and 19 rows), not by organic play.
- `tools/batched/bench_batched.py --mode component` is not wired. `pbx_memory.py bench` measures the same quantity.
- The dict-compatible mode is slower than F6's per-slot bookkeeping. It is meant for tests and for the transition
  only. It writes a `(tick, slot)` token into the dict's `turn_obj`; if legacy code later computes the same
  decision on that dict with the real turn object, the legacy guard does not recognise the token and counts the
  decision a second time. Do not mix the two on one dict within a decision.
- In organic play (fuzz) the turn-boundary excess fix fires rarely, and unseen kills, ghost trimming at the cap,
  territory clears and temple destroy / back do not occur at all. Their parity rests on the synthetic states,
  which are hand-built previous views. The T0-vec and P7 trainer-level gates wait on the slot machine owning a
  bank.
