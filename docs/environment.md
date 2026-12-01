# Environment

The registered Gymnasium environment is `Tribes-v0`, implemented by `TribesGymWrapper` in `pol_env/Tribes/py/register_env.py`.

## Gymnasium API

```python
import os
import gymnasium as gym
import pol_env.Tribes.py.register_env  # registers Tribes-v0

os.environ["POLYVISION_LEVEL_POOL_GLOB"] = "levels/phase1_pool_bardur_real/train/*.csv"
os.environ["POLYVISION_SOLO_NO_OPPONENT_MODE"] = "1"

env = gym.make("Tribes-v0")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(0)
env.close()
```

The example's action `0` is the stable global `END_TURN` ID. In general, select only IDs represented by `info["legal_global_ids_padded"]` where `info["legal_action_valid_mask"]` is true; see [Actions](actions.md).

## Phase 1 episode

- The policy controls tribe ID 0, Bardur.
- Reset executes `v2_guaranteed_two_unit` through the start of Turn 2: two animal harvests, Workshop, two original-warrior moves, a required second-warrior spawn, and the Turn 0/Turn 1 transitions. Only the Turn-1 scripted move masks the own-capital destination; policy-controlled movement is unaffected.

> **Historical distinction:** `v1_mixed_capital_regression`, used by Seed-1, produced 3,038/5,517 two-unit and 2,479/5,517 one-unit handoffs because Turn-1 could return to capital and spawn was optional. It is preserved as historical evidence. The corrected v2 audit passed 5,517/5,517 maps; required phases and final state now fail closed.
- Policy control covers the remaining economy-first horizon through Bardur Turn 10.
- Java terminal state is ignored for this curriculum. `terminated` is always false; `truncated` becomes true after completing Bardur Turn 10, when the wrapper's counter advances to 11.
- Combat `ATTACK` actions are excluded. Capture, movement, research, resource gathering, building, training/spawning, level-up, forest actions, examine, and end-turn actions can be exposed subject to legality and Phase 1 filters.

`POLYVISION_SOLO_NO_OPPONENT_MODE=1` asks the Java bridge to omit opponent play. The current genuine corpus has a single in-bounds Bardur starter and is normally used with this setting. Without it, the wrapper can fast-forward non-Bardur turns when the loaded game has other active tribes.

## Game rules

`POLYVISION_RULES` selects the rule set the Java engine plays: `tribes_2020` (default) is the original Tribes rule set
(Polytopia as of 2020); `polytopia_2_15` applies the rule changes listed in [Rules parity](rules-parity.md). A
non-default rule set and its revision are appended to `phase1_environment_version` (for example
`v5_human_information_parity+rules_polytopia_2_15_r2`), so checkpoints cannot cross rule sets or revisions.
Under `polytopia_2_15` the observation grows to 6,695 dimensions (Diplomacy channels and scalars) and the
action catalog gains the Cloak, the Diplomacy tech and, in combat mode, the Diplomacy actions; see
[Rules parity](rules-parity.md#diplomacy-2122-under-polytopia_2_15).

## Combat fog memory

`POLYVISION_FOG_MEMORY=1` (combat only, off by default) adds what the controlled tribe remembers and infers about
enemy units it cannot see (`core/game/FogMemory.java`): 4 spatial channels (expected remembered units per tile,
the same weighted by attack, where hidden units were last seen, expected never-seen units per tile) and 3 scalars.
The environment version gains `+fog_memory_v1`. See CHANGELOG 076 for exactly what is and is not inferred.

## Combat tribe inputs

`POLYVISION_TRIBE_INPUTS=1` (combat only, off by default; CHANGELOG 113) appends 50 scalars at the very end of the
observation:

| Values | Meaning |
|---|---|
| 16 | one-hot of the tribe the policy plays (always shown) |
| 16 | one-hot of the opponent's tribe: **zero until first contact** |
| 1 | `opponent_met`: 1 once we have met the opponent |
| 1 | `opponent_score`: its score / 1000 (as our own score in the combat scalars), zero until first contact |
| 16 | `climate_seen_*`: for each tribe, 1 once we have explored a tile of its climate (its land) |

- **Climate.** polybots-engine gives every tile a climate: the tribe whose land it is (each player's climate is its
  tribe). It is visible on every explored tile, as in the real game, so the opponent's land can show before contact:
  the main cue for guessing its tribe early. It is encoded as 16 flags rather than 16 spatial one-hot planes: the
  guess needs which tribes' land we have seen, not where (the opponent's position already shows through its
  territory and units), and planes would add 1,936 mostly-zero inputs and widen the ResNet's first layer. Flags, not
  shares of the board: a few foreign tiles out of 121 are worth ~0.02, which the guess head learned from far too
  slowly (an offline probe at the trainer's learning rate: 29% with shares, 84% with flags, after 4,000 steps). The arena's
  turn message carries the same `climate` tile plane, so the arena bot fills it too. The Tribes engine has no
  climate: zeros there.

- **First contact** follows the real game. polybots-engine (`src/viewer.rs`) shows an opponent's tribe and score only
  for `known_players`: a player becomes known on the first sight of one of its units or of its territory on an
  explored tile (on our own turn), or by a diplomatic message or embassy. The arena's view is the same (its player
  table lists only the players we have met; its messages name the opponent bot, not its tribe). The Tribes engine
  applies the same rule under the 2.15 rules (`Tribe.tribesMet`, exported by `PythonEnv.setTribesMetDetail`).
- **Tribe ids.** Each one-hot has 16 entries, the real game's tribe ids 2 to 17 in order (`GAME_TRIBE_IDS` in
  `environment_contract.py`): Ai-Mo, Aquarion, Bardur, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji,
  Quetzali, Vengir, Xin-xi, Yadakk, Zebasi, Polaris, Cymanti. On the Tribes engine they come from each tribe's `type`
  (`TRIBES_ENGINE_TO_GAME_TRIBE`); on polybots-engine and in the arena from the game's tribe ids. Unknown: zeros.
- **Privileged critic.** Its full-information view shows the opponent's tribe from turn 1 (and, on the Tribes engine,
  its score; on polybots-engine the merged view has no score before contact). It is a training-time input only.
- **Contract.** The environment version gains `+tribe_inputs_v3` (v1 and v2, smoke-test-only layouts without the
  contact rule or the climate, are refused). Size: 6,695 → 6,745 under the 2.15 rules (7,300 → 7,350 with unit
  status).
- **Checkpoints without the inputs.** `--init-from` gives the new inputs zero weight (policy, value and privileged
  critic), so the warm-started model chooses exactly as its source, and `--init-from-reset auto` keeps the critic.
  On polybots-engine a warm start may add the inputs to the init checkpoint's interface (never remove them). League
  snapshots without them still play: the adapter drops the 50 values before their network sees the observation.
  The evaluators and the arena bot take the setting from the checkpoint.

### Opponent-tribe guess (opt-in)

`ppo.py --opponent-tribe-aux-coef C` (C > 0; needs the tribe inputs and `--privileged-critic`) gives the network a
16-way head that guesses the opponent's tribe from the policy's own features and, directly, the 50 tribe inputs
(`spatial_agent.py`), so before contact
the policy can act on a best guess from what it may see: the climate of the land it has explored, the terrain, the
units it has seen. The head is trained with weight C on the cross-entropy
to the true tribe, taken from the privileged observation (`py_rl/cleanrl/cleanrl/tribe_guess.py`); the policy never
sees that label. Its softmax, detached, is added to the scalar branch's first layer.

- `network_arch` gains `+tribe_guess` (e.g. `spatial_resnet_composed+tribe_guess`), so every loader rebuilds the head
  and older code refuses the checkpoint. The head and its input weights start at zero, so a warm start (from a
  checkpoint without the head) plays exactly like its source. `--init-from` never drops the head.
- Logged per update: `tribe_guess/cross_entropy`, `tribe_guess/acc_precontact`, `tribe_guess/acc_postcontact`,
  `tribe_guess/steps_*` and `tribe_guess/acc_precontact_turn_NN` (by turn), from the update's first epoch.
- Cloud runs: `TRIBE_GUESS=C` in `cluster/cloud/train.sh`.

## Map selection and seeds

Set `POLYVISION_LEVEL_POOL_GLOB` relative to `pol_env/Tribes/` or as an absolute glob. The default training pool is:

```text
levels/phase1_pool_bardur_real/train/*.csv
```

This is the only pool allowed for gradients. Explicit overrides select `validation`, `test`, or `human_benchmark` for their documented evaluation roles. An explicit glob that matches no maps raises an error rather than silently falling back to training, preventing an evaluation typo from producing training-pool results.

`POLYVISION_LEVEL_SELECTION_MODE` accepts `round_robin` (default) or `seeded_random`. `POLYVISION_BASE_SEED` defaults to 42 for the internal episode-seed stream. Passing a seed to `reset()` reinitializes both the episode and map-selection streams.

All maps in one environment must be square and the same size. The first loaded map fixes observation and action-catalog dimensions; a later mismatch raises `MapGeometryError`.

## Information payloads

The default `POLYVISION_INFO_MODE=fast` includes the tensors and metadata required by PPO. `train` is also accepted. `debug` adds larger diagnostic payloads such as the dense action mask, map path/ID, pool index, seed, selection mode, and detailed reward/action telemetry. Use debug mode for audits, not routine throughput runs.

Important always-available fields include legal slot IDs and mask, legal feature tensors, legal count, map geometry, observation dimension, action-space size, catalog fingerprints, interface versions, and episode-end economy metrics.

The official [human benchmark](human-benchmark.md) consumes this same fast-mode policy interface. Its readable map is reconstructed from the flattened observation and its menu is exactly `legal_global_ids_padded[legal_action_valid_mask]`. It does not consume debug info, raw Java observation state, or a renderer.

## Validation guarantees

The wrapper checks map geometry and observation shape, one-to-one action canonicalization, legal-ID uniqueness, legal-slot capacity, chosen-ID legality, and selected raw-action correspondence. The PPO trainer additionally runs a strict state-sampling validator by default and aborts if illegal-sample or fallback rates exceed configured thresholds.

## Lifecycle

Each environment owns a Py4J gateway and JVM. Call `env.close()` in `finally` blocks. PPO uses `AsyncVectorEnv` with the `spawn` context and staggers JVM startup; reduce `--num-envs` if process or memory pressure is high. A crashed Python worker can leave Java processes briefly alive; see [Troubleshooting](troubleshooting.md).
