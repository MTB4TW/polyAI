## Tribe-awareness port: origin/main to the econ line (exp/kevin-econ-12tribes @ 5e9f8189)

**Summary.** Port the PR #53 change set (cherry-pick `-m1 3f26f6ff`): 7 files conflict, all small. Do not merge origin/main wholesale: 14 files conflict, 63 hunks. Expect real work in three places main never covered: the vec kernels, the slot-machine oracle pins and `ppo_update.py`. The design also stops at 1v1 and 11x11.

### Git facts (VERIFIED)
- `git merge-base HEAD origin/main` = `d9cd829f` (PR #57, Dec 4). origin/main has 65 commits past it; the econ line has 198.
- The tribe work is **not in HEAD**. Checked with `merge-base --is-ancestor` for 16edaffc, 6659fdcd, 083712b5, f38495c6, 6688fde7 and 3f26f6ff.
- Tribe and climate commits on origin/main:
  - `16edaffc` v1: one-hots (written as CHANGELOG 112).
  - `6659fdcd` v2: contact rule, met bit, score, guess head (113).
  - `083712b5` v3: climate seen.
  - `f38495c6`: review fixes.
  - `6688fde7`: merge with main.
  - `3f26f6ff`: PR #53 merged Dec 15. CHANGELOG renumbered to **123**: `git show origin/main:CHANGELOG.md` line 24, "Merge with main" section lines 160-174.
  - Later tribe commits are unrelated to the model: `217e15fd` (pair_polybots_evals refuses mixed tribes), `496b8465` (dashboard).
  - No other climate or terrain-evidence commit exists.
- The PR #53 diff is `git diff 3f26f6ff^1 3f26f6ff`: 24 files, +1383/-65. That includes `tribe_guess.py` (new, 92 lines), `tools/tests/test_combat_tribe_inputs.py` (new, 567 lines), `PythonEnv.java` (+6) and `polybots_fast_encoder.py` (+3).

### Exact features (VERIFIED, origin/main `pol_env/Tribes/py/environment_contract.py`)
- Env var `POLYVISION_TRIBE_INPUTS`, combat only. `resolve_tribe_inputs` (:320) raises an error outside combat.
- Version suffix `TRIBE_INPUTS_VERSION_SUFFIX = "+tribe_inputs_v3"` (:283). v1/v2 are refused.
- `GAME_TRIBE_IDS = range(2,18)` (:287), 16 tribes including Aquarion, Elyrion, Polaris and Cymanti.
- `TRIBES_ENGINE_TO_GAME_TRIBE` (:292); `CLIMATE_FIELD="climateSeen"` (:305).
- Block of 50 scalars (`TRIBE_INPUTS_SCALAR_DIM`, :310), offsets at :313:
  - own tribe one-hot: 0..15, always shown;
  - opponent one-hot: 16..31, zero until first contact;
  - `opponent_met`: 32;
  - opponent score / 1000: 33, zero until contact;
  - `climate_seen_*`: 34..49, a 0/1 flag per tribe for "explored a tile of that climate" (flags, not shares; CHANGELOG 123 says the probe reached 84% vs 29%).
- Layout: `tribe_scalar_start/end` is appended last. In the merged layout it sits after `polybots_extra_scalar` (`observation_layout(..., tribe_inputs=)`, :827-829, :924).
- `TRIBE_GUESS_ARCH_SUFFIX="+tribe_guess"` (:317).
- Encoder:
  - `register_env._tribe_input_scalars` (origin/main :6767) and `_climate_seen_scalars` (:6792).
  - On Tribes, contact = the opponent id is in `tribesMet` (via `setTribesMetDetail`, :533).
  - On polybots, contact = the opponent's row is in the view's player table.
  - `revealOpponentTribe` shows the tribe to the privileged critic from turn 1.
- `tools/arena_bot.translate(..., game_tribes=)` (origin/main :528-542) writes `gameTribe`, `met` and `climateSeen` only when the flag is on.
- The tribes come from `EngineGame.tribe_pair(seat)`, origin/main `polybots_env.py:299`. It is 1v1 only: "the first other tribe".

### Guess head and aux loss (VERIFIED)
- `spatial_agent.py` (origin/main :110, :163-178, :238-245): `tribe_guess_head = Linear(S+64+50 → 64) → ReLU → Linear(64 → 16)`.
  - Input: spatial embedding, scalar features and the **raw last 50 scalars** (it assumes the tribe block is the last part of the observation).
  - Detached softmax → `tribe_guess_input` (`Linear(16,64)`, no bias), added to the output of the scalar branch's first layer.
  - The head output layer and `tribe_guess_input` are zero-initialised, so a warm start plays exactly like its source.
- `agent_factory.split_network_arch` (:24): `+tribe_guess` only on the composed nets.
- `tribe_guess.py:26-72`, `TribeGuessAux`:
  - Label = the argmax of the opponent one-hot in **b_priv_obs** (privileged).
  - Loss = cross-entropy, **balanced**: the mean of the pre-contact and post-contact group means (:57-60).
  - Turn is read from the economy scalar offset 2 (:23).
  - Logs `tribe_guess/{cross_entropy, acc_precontact, acc_postcontact, steps_*, acc_precontact_turn_NN}`.
- `ppo.py`:
  - flag `opponent_tribe_aux_coef` (:108), which needs tribe inputs plus `--privileged-critic`;
  - `_configure_privileged_obs_and_tribe_guess` (:1805);
  - loss is `loss += coef*ce`, built at :2632.
- Smoke result (CHANGELOG 123, diagnostic only): pre-contact accuracy 52.9% (chance 25%), post-contact 85%.

### How init_from zero-weights new inputs (VERIFIED)
- `"tribe_scalar"` is added to `_LAYOUT_BLOCKS` (origin/main `init_from.py:66-68`).
- `observation_index_map` (:99) maps each source block to its target offset.
- `_remap_input_layer` (:240) zeroes the target and copies only the mapped columns, so new columns get 0 weight. This covers `scalar_backbone.0.weight`, MLP first layers, stem channels and normaliser mean/var (new entries keep fresh statistics).
- `_reward_version` (:198) strips `+tribe_inputs_v3`, so `reset=auto` keeps the critic.
- The `+tribe_guess` head may be added but never dropped (:323-329).
- Privileged critic: `scalar_backbone.0.weight` is grown with zero columns plus normaliser statistics (origin/main `privileged_critic.py` ~:122-138).
- `use_checkpoint_interface(growable=(...TRIBE_INPUTS_ENV_VAR))` (ppo.py :596).

### Wholesale merge feasibility (VERIFIED)
`git merge-tree --write-tree HEAD origin/main` gives **14 conflicting files**:

| File | Hunks | Conflict lines | Note |
|---|---|---|---|
| CHANGELOG.md | 1 | 1,911 | numbering collision: main 121-124 vs econ's own 121-181 |
| tools/unit_safety.py | 2 | 823 | add/add |
| cluster/combat_coach_v1.env | — | 144 | add/add |
| tools/human_replay.py | 10 | — | add/add |
| polybots_env.py | 16 | — | |
| register_env.py | 7 | — | |
| ppo.py | 4 | 333 | |
| evaluate_polybots.py | 9 | — | |
| arena_bot.py | 8 | — | |
| combat_shaping.py | 1 | 213 | |
| environment_contract.py | 2 | — | |
| init_from.py | 1 | — | |
| test_arena_bot.py | 1 | — | |
| test_polybots_env.py | 1 | — | |

It is not worth it: most of these conflicts are parallel copies of the same features (unit safety, coach, monuments), not the tribe work.

**Cherry-pick of PR #53 only** (`git cherry-pick -m1 --no-commit 3f26f6ff` in the temp clone `/private/tmp/claude-501/s/663901826866/scratchpad/mergetest`, at 5e9f8189): **7 files conflict, 13 hunks**, almost all import lists or adjacent edits:
- CHANGELOG (1), docs/polybots-engine.md (1);
- polybots_env.py (2): imports, and the turn-memo key (econ also adds `diplomacy_tech`);
- init_from.py (2): imports, and the `_reward_version` strip (add DIPLOMACY_TECH next to TRIBE_INPUTS);
- arena_bot.py (2): the `translate` signature needs both `diplomacy_tech` and `game_tribes`, plus imports;
- evaluate_polybots.py (1): config dict;
- ppo.py (4): imports, growables, and **the update body**. Econ moved it into `ppo_update.run_ppo_update`, so main's inline aux loss cannot land there.

The other 17 files apply cleanly, including environment_contract, register_env, spatial_agent, agent_factory, privileged_critic, combat_selfplay and tribe_guess.py.

### Work the patch does NOT cover on the econ line (VERIFIED gaps)
1. **Vec kernels.**
   - econ11 trained with `POLYVISION_BATCHED_KERNELS=all=vec` (its sidecar `training_run_config.env`).
   - `batched/spec.py:26` hard-codes `OBS_DIM = 22423` and `:29` `BOARD = 11`. `wiring.wrapper_eligible` (`wiring.py:220-229`) needs the observation shape to equal `spec.OBS_DIM`, so a 22,473-dim tribe run would fall back to legacy kernels (slow).
   - Main's fast encoder also sends tribe wrappers to the slow path (origin/main `polybots_fast_encoder.py:68-69`).
   - Needed: a small vec kernel for the 50 scalars, plus spec and privileged-kernel support for `revealOpponentTribe`. The inputs already exist: engine_fast `PLAYER_FIELDS = [seat, tribe, relation, score]`, and `TILE_PLANES` has `explored` and `climate`. `pbx/territory.py:81-87` already derives own/enemy climate from these.
2. **Slot-machine oracle pins.**
   - The patch edits `PolybotsCombatEnv._play_opponent` and `_observe` (origin/main `polybots_env.py:1653`, :1664, :1700).
   - Both are pinned in `ORACLE_SOURCE_SHA256` / `ORACLE_METHODS` (`batched/slot_machine.py:60-69`), so `test_batched_slot_machine` will fail.
   - `SlotEnv._observe_gen` and the opponent path (`slot_machine.py:406-412`) have to be re-derived, and the L1 traces re-recorded.
   - `snapshot_pool.py:252-259` calls `ab.translate(turn, turns_ended)` without `game_tribes`. Tribe-input snapshots (the league's own future members) need it, and old snapshots need `without_tribe_inputs` (origin/main `combat_selfplay.py:411`).
3. **Aux loss in `ppo_update.py`.** `_run_ppo_update_body` (:420) already has an anchor/teacher/human-BC aux pattern (:494-732), but tribe hooks have to be added to `UpdateState` / `UpdateBatch`. `ppo_ragged.py` (init_from :880, privileged critic init :851) also needs `opponent_tribe_aux_coef` and the arch-suffix handling.
4. **Anchor.**
   - econ11 itself trained with an `anchor_kl_v1` teacher (sidecar `training_teacher`).
   - `anchor_kl.check_interface` (`anchor_kl.py:57-69`) compares `phase1_environment_version`, so anchoring a tribe-input run to a checkpoint without them is refused. CHANGELOG 123 "Review fixes" confirms there is no adapter.
   - Needed: strip the tribe block before the teacher's forward pass, and relax the check.
5. **Privileged critic with actor_pbx.** econ11's critic is `privileged_critic_v2+actor_pbx_v1`. Main's scalar-grow code was written before 173 (actor_pbx). It still needs checking against `privileged_critic.py:32-77` (`merge_actor_pbx` ranges).

### INFERRED design limits for "any tribe, any size, any number of opponents"
- **Seats.** The block has a single opponent one-hot and met bit (`others[0]`; `tribe_pair` "1v1"). `_start_game` hard-codes 2 seats (`polybots_env.py:1706-1711`: `3 - learner_seat`), although engine_fast `Batch.reset` takes 2-4 seats (VERIFIED from its docstring). A 3-4 seat design needs, for example, a 16-wide multi-hot of met opponent tribes plus a per-seat score and met slots. That means a new suffix (`+tribe_inputs_v4`), and the label in `TribeGuessAux` becomes multi-label.
- **Map size.** `spatial_agent.BOARD_WIDTH/HEIGHT = 11` (`spatial_agent.py:18-19`), `spec.BOARD = 11`, and the observation is size-dependent (VERIFIED: 22,423 at 11x11, 41,351 at 15x15). The tribe block itself does not depend on size. Main's own note calls a larger board "a new network". `EngineBatch` is one size per batch (VERIFIED docstring).
- **Special tribes.** `arena_bot.TRIBE_TO_OURS` (`arena_bot.py:184`) has no entries for ids 3, 5, 16 and 17, so they fall back to `OUR_BARDUR`. Their only identity signal is `gameTribe`, through the one-hot. That is a further reason to port it.
- **Champion opponent.** It forces a Bardur opponent (`polybots_env.py:1708-1709`).

### Port plan, file by file
1. Branch from the econ line and run `cherry-pick -m1 3f26f6ff`. Resolve the 13 hunks as listed above (union imports; `_reward_version` strips both suffixes; `translate(..., diplomacy_tech=None, game_tribes=None)`). Renumber the CHANGELOG entry to 182 or later.
2. In `ppo.py`, keep econ's `run_ppo_update`. Move the tribe aux into `ppo_update.py` and wire it through `ppo_ragged.py`.
3. Add a tribe block to `batched/spec.py` and the vec kernels (base or pbx, plus privileged reveal). Re-pin `slot_machine` and pass `game_tribes` through `snapshot_pool` and `wiring`.
4. Add the anchor adapter.
5. Check the privileged critic grow with actor_pbx.
6. Tests: `test_combat_tribe_inputs.py` (comes with the patch), slot-machine pins, kernel parity, and identical logits for econ11 warm-started with the inputs plus the head.
7. Separately: the v4 multi-seat block and the size-agnostic network.

Merge-conflict risk on the cherry-pick itself is low. Most of the effort is items 3-5, and none of it has a counterpart on main.
