### Batched vec kernels at any board size (opt-in `POLYVISION_BATCHED_ANY_SIZE_VEC=1`)

What: the batched observation kernels (`pol_env/Tribes/py/batched/kernels/`: catalog, base_obs, legal_features,
privileged, pbx.{units,cities,territory,terrain,threat,memory,opponent,actions}) assumed an 11x11 board through
module constants. They now derive the side from the tile count and use per-side cached tables:
`tables.for_side`, `base_obs.layout`, `spec.Spec(side)` block slices (new `side_of`, `Spec.blocks/pbx_obs/...`),
`bitboard.Boards(side)` (ceil(n²/64) uint64 lanes; `boards(11)` returns the unchanged two-lane module),
`memory_bank.geom(side)` / `MemoryBank(side=)`, and per-side neighbour/distance tables in units, cities,
territory, opponent, actions and threat. The module-level 11x11 constants are kept and used at 11, so the 11x11 path
runs the same code on the same arrays.

Why: under `POLYVISION_ANY_SIZE=1` every non-11 shard (8, 12..30) fell back to the legacy per-slot path
(REPORT §A5 item 4, Part 2 §2.10/2.11), which is about 2x slower per step.

Flags: `POLYVISION_BATCHED_ANY_SIZE_VEC=1` makes non-11 wrappers eligible for the vec kernels in `wiring.py`
(default off: non-11 shards stay on the legacy path exactly as before; bad values raise). Nothing in the
compiled engine needed changing (engine_fast already serves any size).

Contract: none. The vec kernels give bit-identical observations, rewards and infos to the legacy path at every
size tested, so checkpoints see the same inputs whether or not the flag is on.

Tests: `pol_env/Tribes/py/tests/test_batched_any_size_vec.py`:
- `DigestTest`: sha256 of every kernel's output on the 8 stacked smoke golden traces (1322 states) equals the digest
  computed on the base commit 6272e6de (11x11 bit identity).
- `SizeTablesTest`, `BitboardTest` (`Boards` vs brute force at 8/14/16/30, `Boards(11)` vs the two-lane functions),
  `OptInTest` (default off, eligibility per side, MemoryBank side mismatch raises).
- `LockstepParityTest` (JVM, `POLYVISION_RUN_JAVA_TESTS=1`): vec and legacy envs in lockstep at 11, 14 and 16,
  every slot on vec, observations/rewards/infos bitwise equal.
- `tools/tests/test_any_size.py::test_spec_factory_and_kernel_side` updated (196 tiles now accepted; non-square
  raises).
Tools: `tools/batched/any_size_vec_parity.py` (lockstep parity + `--bench`), `tools/batched/veckernel_digest.py`.

Diagnostic checks (dev seeds, rush opponent, econ11 interface, CPU): long lockstep parity, 8 slots x 400 steps,
seed 5011: 11x11 56 episodes, 14x14 47 episodes, 16x16 40 episodes, no mismatch. Speed (diagnostic, 32 slots x 40 steps,
2 rounds, seed 5001, median env steps/s legacy -> vec): 11x11 130.5 -> 239.2 (1.83x); 14x14 84.0 -> 154.5 (1.84x), all 32 slots on vec, 0 fallbacks.

Not generalised (not pipeline components, still 11-only): `unit_safety`, `kernels/legacy.py` `ObsSliceKernel`.
Limits: the catalog pair tables are built with a Python loop, O(NT²) per pair family (0.16 s at 11, 0.46 s at 16,
once per shard); actions stores row distances as int8 (fine up to side 100); bitboards need side < 64.
