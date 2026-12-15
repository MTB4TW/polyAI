# CHANGELOG entries for branch `lever/rewards-shaping` (158, 159)

To be merged into CHANGELOG.md by whoever merges the lever branches (kept out of CHANGELOG.md to avoid conflicts).

## [Phase2-Winter_Reward_Terms_Batched-158] - (2026-12-14)

- **Kevin's winter reward terms (winter CHANGELOG 124, commit 90bbe128 on `exp/kevin-winter-overnight`) ported to
  this branch, so every reward weight of `cluster/winter/long_b.sh` works on the batched ragged path, bitwise equal
  to the legacy env.** Opt-in: every new weight defaults to 0 and a term with weight 0 is never computed. Reward
  only: no observation, action, network or sidecar change, so no contract version changes.
  - `pol_env/Tribes/py/winter_rewards.py` (verbatim from 90bbe128): `MONUMENT` + `MONUMENT_CITY_LEVEL` x level of the
    ruling city per monument built (learner's own view before / after the action; never on END_TURN or CAPTURE;
    each kind once per game), `EXPLORER_WASTE` (+ parameter `EXPLORER_WASTE_THRESHOLD`, default 0.85),
    `UNIT_DIVERSITY` (first unit of each non Warrior / Rider / explorer type per game), `UNIT_TYPES` (potential per
    distinct unit type owned), `GIANT_USE` / `GIANT_KILL` (per enemy HP removed / unit killed by a learner giant's
    attack), `STAR_SPEND` (per star of the chosen action's price, never END_TURN), `FRONTLINE_ROAD`.
  - `register_env.py` (as 90bbe128): `COMBAT_REWARD_DEFAULTS` entries, `explorer_waste_threshold` in
    `COMBAT_REWARD_PARAMETERS` (never scaled by `POLYVISION_COMBAT_REWARD_SHAPING_SCALE`), non-negative checks, the
    `unit_types` phi term, `COMBAT_EVENT_TERMS + winter_rewards.EVENT_TERMS`, the call at the end of
    `_combat_event_rewards`, and the per-game `_winter_paid` set (Tribes wrapper reset, `RewardHost`,
    `CombatReward.reset`).
  - `polybots_env.PolybotsCombatEnv.step` stores the learner's own view after the action
    (`reward.host._combat_learner_post_view`, None when the learner is not to move) before `reward.step`, as winter
    did. The slot machine re-expresses the same line in `SlotEnv.step_gen`, and `ORACLE_SOURCE_SHA256["step"]` is
    updated to the new source (b9b57b27... -> 78d4087b...). With the terms off the line only sets an attribute
    nobody reads, so outputs are unchanged (the L1 replays and L3 configs still pass against the recorded traces).
  - `batched/kernels/reward_split.py`: the new components are classified (close-time: `phi_unit_types`,
    `monument`, `giant_use`; act-time: `explorer_waste`, `unit_diversity`, `star_spend`, `frontline_road`), and
    `copy_reward` leaves the post-action view out of its deepcopy like the decision view.
    `tests/test_reward_term_classes.py` expects `phi_unit_types`.
  - `tools/batched/vecenv_parity.py` config `winter_long_b`: monuments on, random opponent, 20 turns, the coach-v1
    weights + every long_b weight + `TERMINAL_POTENTIAL=0`.
- Not ported: the polybots training metrics (winter 125, `POLYVISION_POLYBOTS_METRICS`).
- Tests: `pol_env/Tribes/py/tests/test_winter_rewards.py` (from 90bbe128; fake states and the polybots env on the
  fake engine).
- Validation (diagnostic sizes, data seeds 30400+, interface of winter_B_250k, random opponent): L3
  `vecenv_parity` config `winter_long_b` (long_b weights on, TERMINAL_POTENTIAL 0), legacy AsyncVectorEnv vs the
  slot machine, obs / reward / whole info dict bitwise: all=vec with 2 shards, 4 envs x 1500 steps (6000 decisions,
  72 games): 0 mismatches; legacy kernels, 1 shard, 4 x 1000 (48 games): 0 mismatches. Terms that fired (games with
  a nonzero end component, vec run): monument 14 (14 monument BUILDs chosen), unit_diversity 14, frontline_road 33,
  star_spend 72, phi_unit_types 72, level_up 56, star_hoard 13, unit_exposed 49, exposed_loss 11. giant_use /
  giant_kill / explorer_waste never fired under random play (structurally the same code on both paths, but not
  exercised live). Off: `random_monuments`, all=vec, 2 shards, 4 x 600: 0 mismatches and no winter component.

## [Batched-Ragged_Shaping_Scale_Schedule-159] - (2026-12-14)

- **`ppo_batched.py --shaping-scale-schedule "F0:S0,F1:S1,..."` (ragged scheduler only; opt-in, off by default =
  bitwise unchanged).** Piecewise-linear in the fraction of `--total-timesteps`
  (`py_rl/cleanrl/cleanrl/shaping_schedule.py`; before the first point S0, after the last point the last S; e.g.
  `0:1.0,0.6:1.0,1.0:0.0`). `ppo_ragged` evaluates it at the global step of every rollout boundary (before the
  collect; every slot is then at a learner decision with no open row, so each slot's next reward uses it) and sends
  it to every slot of every shard when it changes: new shard command `("shaping_scale", s)` in both shard loops
  (plain and `--ragged-pipeline`), `ShardedRaggedScheduler.set_shaping_scale` / `RaggedScheduler.set_shaping_scale`
  -> `scheduler.set_slots_shaping_scale` -> `PolybotsCombatEnv.set_shaping_scale` -> `CombatReward.shaping_scale`.
  Logged as `charts/shaping_scale` (the scale the rollout used) and a `[SHAPING] it= step= scale= slots=` line on
  each change.
- Semantics match the static `POLYVISION_COMBAT_REWARD_SHAPING_SCALE`: everything except
  `register_env.COMBAT_OUTCOME_TERMS` is scaled, i.e. reward = win/loss/timeout + early_win + turn_penalty event +
  s x (potential shaping incl. its terminal payout + every other event). Mathematically equal to scaling the
  weights (all terms are linear in their weight) but applied to the step's shaping sum, so a scale change mid-game
  pays no spurious potential jump. It multiplies any static scale (printed at start). Scale 1.0 takes the old
  expression bit for bit. Logged components and `combat_*_reward` info fields stay unscaled (as winter 129).
  Differs from winter's `--shaping-anneal-steps` (129), which also scaled early_win.
- Sidecar / checkpoint: `training_shaping_scale_schedule` = {version `piecewise_linear_fraction_v1`, schedule,
  points, total_timesteps, scaled}. Resume bundle: `shaping_scale_schedule` is a batched objective option
  (`resume.BATCHED_OBJECTIVE_ARGS`, default None: a change across a resume is reported, not refused); `--resume`
  derives the scale from the restored global step (and the resumed run's `--total-timesteps`). Informational for
  checkpoints: nothing a checkpoint sees or does changes, no contract bump.
- `POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL=0` is an ordinary weight read by `_load_combat_reward_weights` (0..1)
  in every slot's `CombatReward` (same loader on both paths); tested (`test_terminal_potential_zero_is_honoured`)
  and used by the `winter_long_b` parity config.
- Smoke (diagnostic): B_250k init, coach env + monuments + long_b weights, ALL_ON, --shards 2, 64 slots, 512 rows,
  --async-update on MPS, adv filter 0.75/0.01, --learner-uploads, schedule `0:1.0,0.34:1.0,1.0:0.0` over 1536 steps:
  scales 1 / 0.954861 / 0.402462 at steps 0 / 568 / 1128 (sent to 64 slots each), `charts/shaping_scale` logged,
  sidecar key written; `--resume` with --total-timesteps 2560 restarted at step 1701 with scale 0.508404 (= the
  schedule at 1701/2560), then 0.178149.
- Tests: `tools/tests/test_shaping_schedule.py` (schedule, reward scaling with outcome terms kept, scale 1 bitwise,
  set_shaping_scale validation, terminal potential 0, the shard helper, flag recorded only when given and refused
  without ragged, resume record).
