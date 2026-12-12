# M5a: fast encoder on the coach-v1 interface

Status: the encoder part is implemented and opt-in (`POLYVISION_FAST_ENCODER_EXTRA=1`, default off). With the
setting unset, a coach-v1 wrapper takes the slow path as before. One default-path change is described under the
layout table below. Two items of the plan's M5a row are still open (see "Open items"), so the milestone is not
fully complete.

## What changed

`pol_env/Tribes/py/polybots_fast_encoder.py` no longer refuses a wrapper with `POLYBOTS_EXTRA` or `EXTRA_ACTIONS`
when the setting is on. The extra polybots inputs are still computed by `polybots_extra.attach`, which this
milestone does not touch. The encoder only places them, exactly as the slow wrapper does:

| piece | slow path | fast path |
|---|---|---|
| extra planes, obs `[7139, 22022)` | `_dict_to_array` -> `_polybots_extra_block(obs, "planes")` | `_pbx_block`, same float32 cast |
| extra scalars, obs `[22183, 22423)` | `_polybots_extra_block(obs, "scalars")` | `_pbx_block` |
| legal columns 51-160 (110 pbx) | `_append_polybots_extra_features` | `_append_pbx_legal` (one fancy-index copy) |
| legal columns 47-50 (attack outcome) | `_append_attack_outcome_features` | the wrapper's own method (unchanged) |
| extra action families: mapping, static rows, coordinates | wrapper | the wrapper's canonicalizer / `_static_legal_action_feature_entry` / `_extract_action_coordinates` (unchanged generic code) |
| obs dict without an extra block (privileged merged view) | zeros | zeros |
| extra block of the wrong size | raises `ObservationContractError` | returns None: the slow path runs and raises the same error |

The layout key now passes `bool(w.POLYBOTS_EXTRA)` to `observation_layout`, as `_dict_to_array` does. Before, it
came from the environment variable. This changes one default path even with the new setting unset: a wrapper
without the extra inputs, in a process where `POLYVISION_POLYBOTS_EXTRA=1` is set, used to get a layout with the
extra block, fail the length check and take the slow path. It now stays on the fast path with the layout that
`_dict_to_array` itself uses, so the arrays are the same. `tools/tests/test_fast_encoder.py`
(`test_layout_follows_the_wrapper_not_the_environment`) checks that the layout equals the wrapper's for both
wrapper kinds under every value of the variable. No end-to-end JVM test covers this mixed case.

## Parity

The test is `tools/tests/test_fast_encoder_coach.py`. It needs JDK 11 on PATH and
`POLYVISION_RUN_JAVA_TESTS=1`; champion games also need `KEVINZ_CHAMPION_WEIGHTS`. Every comparison is
`np.array_equal` plus equal bytes. The `STATS` counters must show zero fallbacks (stricter than the plan's `tools/check_fast_paths.py` gate, which
the tests do not use). The slow-path encoder and the slow-path env get their own empty static-row memo caches
(`SHARED_MEMO_ATTRS`), so a feature row memoized by one path is never served to the other.

The last run used `POLYVISION_FAST_ENCODER_COACH_GAMES=30` (champion games included) and finished with all 11 tests
OK in 158 s:

| test | what is compared | fast encodes | fast `array()` | fallbacks |
|---|---|---|---|---|
| random vs random, both seats (seeds 30800+) | `Encoded` (obs, ids, valid, feats, id_to_raw, queued); `array()` of own view and merged view | 5269 | 10670 | 0 |
| random vs rush, both seats (30820+) | same | 3957 | 8044 | 0 |
| champion vs random / rush vs champion (30840+) | same | 4930 | 9944 | 0 |
| env lockstep, random + rush opponents (30900+, 30920+) | every obs, reward, terminated, truncated, info array (privileged obs included) of two `PolybotsCombatEnv`s, one per setting | 4278 | 4231 | 0 |
| env lockstep, champion opponent (30940+) | same | 1070 | 1070 | 0 |
| env lockstep, allfeat 1M league snapshot (30960+; the snapshot's own encode is included) | same | 1485 | 508 | 0 |
| every extra action family (mind-bender player vs rush, 30700+; plain seeds 30803-30805, 30828) | same as the scripted games | 4544 | 9142 | 0 |
| extra block is placed | non-zero pbx planes, scalars and legal columns | 146 | | 0 |
| malformed extra block | slow and fast raise the same error; a missing block gives zeros on both paths | | | |
| off by default | no fast part runs while the setting is unset | | | |

Learner seats alternate with the seed (`learner_seat = 1 + seed % 2`). Every seed is >= 30000.

### Extra action families

The plain random, rush and champion games never make HEAL_OTHERS or CONVERT legal: they need mind benders, which
need Philosophy. The test therefore adds a scripted mind-bender player (Xin-xi; it researches Climbing, Meditation
and Philosophy, trains mind benders, and takes heal / convert / promote / destroy whenever they are legal) against
rush, plus a few plain seeds that reach the rarer families. It requires every family to get slots whose
feature rows are compared. Slots compared in the last run:

| BUILD_ROAD | DISBAND | BURN_FOREST | DESTROY | MAKE_VETERAN | HEAL_OTHERS | CONVERT |
|---|---|---|---|---|---|---|
| 2558 | 103 | 16 | 14 | 31 | 117 | 129 |

BURN_FOREST, DESTROY and MAKE_VETERAN are still thin (tens of rows each). These families go through the
wrapper's generic static-row and coordinate code on both paths.

## Open items

- `batched/kernels/fast_encode.py` (the `Kernel("encode", "vec")` wrapper of plan section 4, M5a) is not written:
  it depends on M0b's kernel interface, which is not in this worktree.
- The fallback gate is the tests' zero-fallback assertion on `STATS`, not `tools/check_fast_paths.py`. Wiring the
  coach interface into that tool is still to do.

## Speed (diagnostic)

Script: `bench_m5a.py`, kept in the session scratchpad and not committed. It runs one coach-v1 env in-process
on one core, with a random learner, the coach env vars, privileged obs on and the opponent injected. Each run is
2000 learner steps from seed 31000, and each configuration ran twice. The table shows the mean of the two runs.
The Mac was shared with other agents, so expect about 10% noise.

| opponent | env ms / learner step, off | on | change | encode() ms/step off -> on | privileged array() ms/step off -> on |
|---|---|---|---|---|---|
| rush | 1.97 | 1.53 | -0.44 (-22%) | 0.50 -> 0.24 | 0.24 -> 0.09 |
| champion_polybots | 3.71 | 3.46 | -0.25 (-7%) | 0.46 -> 0.23 | 0.24 -> 0.09 |
| league snapshot (allfeat 1M; its encode included) | 7.14 | 6.14 | -1.00 (-14%) | 1.83 -> 0.91 | 0.25 -> 0.10 |
| coach mix (50% champion, 17.5% rush, 32.5% snapshot) | 4.52 | 3.99 | -0.53 (-12%) | | |

- `encode()` runs about 2x faster and the privileged `array()` about 2.6x faster.
- `polybots_extra.attach`, about 0.55-0.6 ms per learner step and about 2 ms per step with a snapshot opponent
  (which needs both seats' extras), is unchanged. It is now the largest encode-side cost. It is M5e-g's target.
- The absolute numbers are lower than env.md section 8 because a random learner plays short games with few units.
