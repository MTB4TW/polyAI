# M5c: base observation and privileged observation kernels

Status: both `vec` kernels are implemented. They are opt-in (`--kernels base_obs=vec,privileged=vec`; the default
stays `all=legacy`). Every L2 / L2b parity gate below is green. T0-vec and the P7-style DEV episodes check are
still open, because they need M2's slot machine (see "Open items"). Every speed number in this file is a
diagnostic measurement.

## What was built

| file | content |
|---|---|
| `pol_env/Tribes/py/batched/kernels/base_obs.py` | `base_obs(ta, sel, out, turns, rows=None, cfg=None) -> ok`; `compute(...)` (the array code); `BaseObsVec` (Kernel `base_obs`/`vec`); `BaseObsLegacy` (per-slot translate + wrapper encoder); `legacy_vector`, `slot_turn`, `check_names`, `BaseObsConfig` |
| `pol_env/Tribes/py/batched/kernels/privileged.py` | `privileged(ta, other, sel, out, turns, rows=None, cfg=None) -> ok`; `merge_tiles` / `merged_planes` (merge_views as a masked select); `PrivilegedVec` (Kernel `privileged`/`vec`); `PrivilegedLegacy`; `legacy_privileged_vector` |
| `pol_env/Tribes/py/tests/test_batched_base_obs.py`, `test_batched_privileged.py` | the gates below |
| `pol_env/Tribes/py/tests/batched_obs_oracle.py` | test helpers: a JVM-free oracle that runs the wrapper's own `_dict_to_array` on a `TribesGymWrapper.__new__` instance carrying the coach-v1 settings; golden-trace loading; random state perturbation |
| `tools/batched/fuzz_base_obs.py` | live fuzz against the legacy env (the real wrapper, the JVM) |
| `tools/batched/bench_m5c.py` | microseconds per learner row, legacy vs vec |

No oracle file was edited, and neither were `kernels/__init__.py` nor `CHANGELOG.md`. Nothing on the default path
imports the new modules.

### Interface

**Deviation from the plan's frozen interface (section 3, row M5c).** The plan lists `base_obs(ta, sel, out) -> ok`
and `privileged(ta, other, sel, out) -> ok`. The free functions here take a required extra `turns` argument (and
optional `rows`, `cfg`, `tiles`): `base_obs(ta, sel, out, turns, rows=None, cfg=None, tiles=None)` and
`privileged(ta, other, sel, out, turns, rows=None, cfg=None)`. The observation reads the viewer's `turns_ended`
(the turn scalars and the turn-limit fraction), which is not in a `TickArrays`, so a three-argument function
cannot compute it. The section 3.3 Kernel classes (`BaseObsVec`, `PrivilegedVec`, called as `(ctx, sel, out)`)
do follow the contract: they read `turns` from `ctx.extras["turns"]` or `ctx.state.turns_ended`. Callers should
go through `KernelSet`; the integrator may want to amend the plan's table to the signatures above.

- `base_obs` writes only the base columns of `out[rows]`: planes `[0, 7139)` and scalars `[22022, 22183)`. The
  polybots_extra columns belong to the pbx kernels. `privileged` writes the whole row, with the pbx columns zero,
  because the legacy env never attaches extras to the merged view.
- `ta` is anything with `tiles int16[G,29,121]` (engine order), `scalars [G,3]`, `players [G,4,4]` and
  `tech [G,51]`, i.e. a `TickArrays`. `other` needs `tiles` and `scalars` (an `OtherArrays`).
- `turns` is the viewer's `turns_ended`, which is the observation tick. Through the kernel contract it comes from
  `ctx.extras["turns"]` (int[G], indexed by slot) when given, else from
  `ctx.state.turns_ended[slot, ta.scalars[slot, 0]]` (the mover's seat). For the privileged obs the mover is the
  learner.
- `BaseObsConfig(max_turns, legacy_scales)` holds the two wrapper settings the observation reads. `from_env()`
  reproduces `TribesGymWrapper.__init__` in combat (`POLYVISION_MAX_TURNS`, default 20). `from_wrapper(w)` reads
  them from a wrapper. The kernels use `ctx.extras["base_obs_config"]` when it is set, otherwise `from_env()`. The
  fuzz tool refuses to run when the default differs from the live wrapper.
- Engine names: the kernel hard-codes the tile-plane, player-field and scalar-field order and checks it once per
  kernel object, against `engine_names(ef)` of an `EngineBatch` tick or against `ctx.extras["names"]`. The tests
  check it against every trace.

### Registration (the hook the integrator needs)

Each module registers its kernels at import time (`kernels.register("base_obs", "vec", BaseObsVec)` and the same
for `privileged`). It also registers its legacy kernel, but only when none is registered yet; because `register`
overwrites, M2's `kernels/legacy.py` can replace it at any time. `kernels/__init__.py` does not import these
modules, so `KernelSet.from_flag("base_obs=vec")` works only after
`import pol_env.Tribes.py.batched.kernels.base_obs` (and `.privileged`). Suggested hook, for whoever owns
`kernels/__init__.py`: import the `vec` modules lazily in `KernelSet._kernel` when a `(name, "vec")` key is
missing, e.g. a `VEC_MODULES = {"base_obs": ".base_obs", "privileged": ".privileged", ...}` table. The legacy kernels
here need `ctx.extras["encoder"]` (a `WrapperEncoder`) and `ctx.extras["names"]`, or an `EngineBatch` tick.

### What the legacy chain reduces to (coach-v1)

The oracle is `translate(turn, turns_ended)` followed by `TribesGymWrapper._dict_to_array` (combat, controlled tribe
0, fog memory off, unit status on, the 2.15 diplomacy blocks on). The module docstring lists the reductions, and
the tests check each one:
- fog is exactly `explored != 1`;
- `maxHP` comes from `UNIT_STATS` (the engine's `max_health` output is never requested);
- the city slots are the ascending cell order;
- `hidden` is always False;
- only (tribe 1, peace) can be set among the relation flags;
- the mean upgrade progress over n < 8 cities is a left-to-right sum, and rows with 8 or 9 cities call `np.mean`
  itself. I checked this numpy behaviour on numpy 2.2.6 with 20k random lists per n.

Fallback (`ok=False`; the dispatcher reruns the slot with the legacy kernel):
- more than 9 own cities, where translate's `_cap_owned_cities` hides some;
- a ruling-city index off the board, where legacy raises `IndexError`;
- a viewer seat that has no player row (legacy does not raise here; it handles the missing row itself, and the
  dispatcher's legacy rerun reproduces it; covered by `test_viewer_without_player_row_falls_back`).

None of these occurred in the fuzz.

## Gates and results

All comparisons are `np.array_equal` plus equal bytes, so `-0.0` and `0.0` count as different.

| gate | data | points | result |
|---|---|---|---|
| L2 golden, base | every learner observation point of the 8 committed smoke traces (`o_obs`, base columns) | 628 | 0 mismatches, 0 fallbacks |
| L2 golden, privileged | every fresh privileged observation of the 8 traces (`o_priv`, full row) | 625 | 0 mismatches, 0 fallbacks |
| oracle on every trace state, both seats | 1322 states (seats 1 and 2), JVM-free `_dict_to_array`; privileged: `merge_views` + translate + array | 1322 + 1322 | 0 mismatches |
| `merge_tiles` vs `merge_views` | the 29 merged planes of every trace state | 1322 | equal |
| random perturbed states, base | ids inside and outside every table, unknown unit kinds (up to 300), homes off the board, cities by the ruling rule; seeds 30101-30103 | 3000 + 1500 + 600 | 4034 compared, 0 mismatches; 814 > 9-city states fall back, each confirmed by translate's `owned_city_over_cap` note; 252 off-board ruling states fall back, and legacy raises on each |
| random perturbed view pairs, privileged | both views perturbed independently; seeds 30201-30202 | 2000 + 800 | 2769 compared, 0 mismatches; 31 confirmed > 9-city fallbacks |
| extremes | full fog, zero enemies, exactly 9 cities, 10 cities (fallback), units of kinds 0-63, turns 0 / 20 / 31 | 5 x 3 | equal |
| L2b hygiene | one slot inside G=1024 equals G=1 (40 random slots each), the full G=1024 batch, a permutation written through permuted rows, a subset of 77 / 51, g=0 | | equal |
| columns, finiteness | `base_obs` leaves every non-base column untouched (NaN sentinel); `privileged` writes every column; all outputs finite | | ok |
| dispatcher fallback | `KernelSet` with an 11-city slot among ordinary slots: 1 fallback counted, every row equals legacy | | ok |
| fallback rate | golden traces through `KernelSet` | 628 | 0.0 |
| viewer without a player row | 3 of 12 trace states with the viewer's seat blanked in `players`: `ok=False` for exactly those (base and privileged), the others exact; through `KernelSet` 3 fallbacks, every row equals legacy | 12 | ok |
| **live fuzz (final code)** | `tools/batched/fuzz_base_obs.py`, legacy `PolybotsCombatEnv` with the real wrapper, random learner, random / rush / champion opponents in rotation, learner seats 1 and 2, seeds 40000+ and 44000+ | see below | see below |

Live fuzz. Each run compares two kinds of point. A decision point is every engine decision of either seat (a tap
on `EngineGame.play`): the mover's own view against translate + `WrapperEncoder.array`, and the merged view
against the privileged chain. An env point is every observation the env returned to the learner: its own obs
vector (base columns) and `info["privileged_obs"]`. **Env points are not extra decisions**: the learner's state at
an env point is also tapped as a decision point when it plays, so an env point re-checks that same decision
against the env's real vectors. The gate counts distinct decisions only (`decision_points`); env re-checks are
reported apart.

Gate runs (final kernel code; `--decision-points 52000`, which stops on distinct decisions):

| run | seeds | games (random / rush / champion) | distinct decisions (seat 1 / seat 2) | env re-checks | mismatches, base / privileged | fallbacks | time |
|---|---|---|---|---|---|---|---|
| C | 46000-46351 | 352 (118 / 117 / 117) | 52,034 (25,886 / 26,148) | 21,201 | 0 / 0 | 0 | 180 s |
| D | 50000-50351 | 352 (118 / 117 / 117) | 52,088 (25,553 / 26,535) | 21,010 | 0 / 0 | 0 | 180 s |
| **total** | | **704** | **104,122** | **42,211** | **0 / 0** | **0 (rate 0.0)** | |

Every distinct decision and every env re-check was compared with both kernels (146,333 points, 292,666
comparisons). The two runs ran in parallel on 2 processes.

Earlier runs, kept for the record: runs A and B on the same final kernel code (seeds 40000-40262 and 44000-44264,
528 games) had 78,670 distinct decisions plus 31,583 env re-checks, 0 mismatches. (An earlier version of this
file reported their sum, 110,253, as "decisions"; that double-counted the learner's decisions.) A fuzz on the
first version of the kernel (seeds 31000+ and 35000+) had 85,439 decisions plus 34,831 env re-checks, 0
mismatches.

The largest boards seen in runs C and D had 26 visible units and 9 city tiles owned by the viewer.

An earlier fuzz on the first version of the kernel (seeds 31000+ and 35000+) compared 120,270 points (85,439
decision points and 34,831 env points, 578 games), also with 0 mismatches and 0 fallbacks.

Rerun:

```
POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \
    pol_env/Tribes/py/tests/test_batched_base_obs.py pol_env/Tribes/py/tests/test_batched_privileged.py
# + the live fuzz inside the tests (3000 points each; JDK 11 on PATH, champion weights optional):
POLYVISION_RUN_JAVA_TESTS=1 KEVINZ_CHAMPION_WEIGHTS=... (same command)
# the gate run:
PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=... \
    .venv/bin/python tools/batched/fuzz_base_obs.py --decision-points 52000 --seed 46000   # and --seed 50000
```

## Speed (diagnostic)

Command: `tools/batched/bench_m5c.py`. One process, one thread, on the Apple-silicon Mac. Rows are the 1322
golden-trace states, sampled with replacement. Each number is the best of 3 repeats. The machine was shared with
other agents (load average 16-25 on 10 cores), so absolute numbers vary by about 30% between runs, and the
lowest-load run is not the fastest in every cell.

Three runs on the final code. The first number in each cell is from the run with the lowest load average; the
brackets give the range over the three runs (so for vec `base_obs` at G=1024 the lowest-load run happened to be
the slowest, 32.0, and the fastest was 22.8). A reviewer's rerun at load ~12 (`--legacy-rows 200 --rows 2048
--repeats 2`) measured 664 µs legacy, 16.9 µs vec `base_obs` and 24.9 µs vec `privileged` per row at G=1024.

| µs per row | G=1 | G=64 | G=1024 |
|---|---|---|---|
| legacy base: translate + `_dict_to_array` (coach-v1 default) | 686 [686-1260] | (per row) | (per row) |
| legacy base: translate + M5a fast `obs_vector` | 348 [348-579] | | |
| translate alone | 174 [174-260] | | |
| legacy privileged: merge_views + translate + `_dict_to_array` | 741 [741-1117] | | |
| **vec `base_obs`** | 349 [349-896] | 20.2 [20.2-54.2] | 32.0 [22.8-32.0] |
| **vec `privileged`** | 392 [392-596] | 57.5 [57.5-97.7] | 69.1 [55.7-102.5] |

The legacy cost is per row whatever G is. An earlier run at a load of 16 measured vec `base_obs` at 17.1 µs and
`privileged` at 43.1 µs at G=1024.

- In batches, `base_obs` costs about 17-54 µs per row, against about 0.7-1.3 ms for the legacy slow path that the
  coach-v1 env runs by default (translate + `_dict_to_array`). That is roughly 15-40x less, and 6-30x less than M5a's
  fast encoder, which still needs translate. Translate alone costs about 170-260 µs per row.
- `privileged` costs about 43-103 µs per row in batches, against about 0.7-1.1 ms legacy. About 7 ms of each
  1024-row call is spent writing the zero pbx block (60 MB per call). A caller that keeps the pbx columns of a
  zeroed buffer could skip that write, but this is not implemented: the kernel always writes the full row.
- These are per-component ratios (the kernel against translate + `_dict_to_array`). They will not show up end to
  end yet: translate's obs dict is still needed by other consumers on the slot path (the pbx extras, the legal
  features, the reward) until those are ported, so translate keeps running per slot and the end-to-end saving
  from this milestone alone is roughly the `_dict_to_array` share (about 0.35-0.7 ms of the 0.7-1.3 ms per row).
- At G=1 both kernels are dominated by per-call numpy overhead (about 150 small array operations): about 0.35-0.9
  ms, roughly half the legacy slow path and no faster than M5a. The kernels are meant for batched ticks.

## Changelog note (for the integrator to fold into CHANGELOG.md)

> Batched pipeline M5c: opt-in vec kernels for the base observation (`kernels/base_obs.py`) and the privileged
> critic observation (`kernels/privileged.py`), enabled with `--kernels base_obs=vec,privileged=vec`. They are
> bit-exact with translate + `_dict_to_array` and with merge_views + translate + array: golden traces, random
> states, and 104k distinct live-fuzzed engine decisions of both seats (plus 42k env re-checks) against random / rush / champion. The slot falls back to
> legacy when there are more than 9 own cities. No change to any observation, interface string or contract version;
> nothing on the default path imports them.

## Open items

- **T0-vec** (T0 rerun with these kernels enabled) and the **P7-style DEV episodes check** need M2's slot machine
  and `SlotGame`, which are not on this branch. When M2 lands, rerun both with `base_obs=vec,privileged=vec`.
- **L2 on `full` traces**: only the 8 smoke traces are committed, and `runs/positions/batched/full` was not recorded
  in this worktree. The live fuzz covers that ground: it plays far more decisions, of both seats, against the real
  wrapper. The plan's L2 asks for at least 1M fuzzed decisions; this milestone's task asked for at least 100k, and
  the final gate runs compared 104,122 distinct decisions (runs C and D), which meets the task's gate but not the
  plan's 1M. The fuzz runs at about 290 distinct decisions/s per process at the current load, so 1M takes about
  30 minutes on 2 processes (`--decision-points 500000` each).
- **Snapshot opponent role (role 1)**: the fuzz's decision points include every opponent-seat view, encoded with
  the learner's wrapper settings. Snapshot opponents (a league `PolicySeat` on `opponent_encoder`) use the same
  settings but were not fuzzed as such.
- The registration hook in `kernels/__init__.py` (above) is left to its owner.
