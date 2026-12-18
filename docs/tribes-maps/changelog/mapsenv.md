### Episode caps scale with board area, seat count and game length (`POLYVISION_SCALE_EPISODE_CAPS=1`, `+episode_caps_v1`)

The two episode caps were fixed at 1000 learner decisions (`POLYVISION_POLYBOTS_MAX_DECISIONS`) and 3000 engine
actions (`POLYVISION_POLYBOTS_ACTION_LIMIT`) at every board size and seat count. REPORT §3.8 calls this the biggest
blocker for 20x20+ training: at 30x30 the per-turn cap is already 1488, more than the whole 1000-decision episode
budget, and the action limit counts every seat's moves, so a 4-seat game uses it up about twice as fast as a 1v1.

With the flag, the configured values become the 11x11 / 2-seat / horizon reference, and each game gets:
- learner decision cap = round(MAX_DECISIONS · a · t);
- engine action limit = round(ACTION_LIMIT · a · s(n) · t);
- where a = max(1, W·H/121), s(n) = max(1, n/2) for the game's seat count n, and t = max(1, game turns / horizon)
  (`POLYVISION_GAME_TURNS`, below).

The learner cap does not scale with seats, because one learner's own turns do not get longer with more opponents. No
cap goes below its configured value, so size 8 keeps the defaults. Examples:

| board, seats | learner decisions | engine actions |
|---|---|---|
| 20x20, 2 seats | 3306 | 9917 |
| 20x20, 4 seats | 3306 | 19835 |
| 30x30, 2 seats | 7438 | 22314 |

Code:
- `pol_env/Tribes/py/map_scaling.py` (new): `apply_to_config` and `game_action_limit`.
- `PolybotsConfig` gains `cap_base` (the configured caps, kept so `any_size.config_for_size` can re-apply them at
  another size; `()` when off).
- The env and the slot machine pass `_game_action_limit(tribes)` to `game.reset` in place of `cfg.action_limit`.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1` (polybots combat), otherwise `ValueError`. Contract: the environment
version gains `+episode_caps_v1`, because the change alters where games are truncated. `checkpoint_interface` sets
the flag back from that suffix. Off: the config, the caps and the `game.reset` arguments are unchanged.
Tests: `tools/tests/test_map_scaling.py` (`FormulaTest.test_caps`, `ConfigTest`, `RealMapScalingTest`).

### Shaping scaled by map size (`POLYVISION_AREA_SHAPING=1` or an exponent α in (0, 2])

The potential terms count things over the whole board: cities, score, kills, units, unit value, giants, territory
tiles, roads, riders, per-unit capital proximity and zone-of-control tiles. Their typical size grows roughly with the
board area. On a 20x20 board a 0.05-per-tile territory lead can be worth several times as much as on 11x11, while the
win stays at +30, so on big boards the shaping drowns out the outcome.

With the flag, each weight in `environment_contract.MAP_SCALED_SHAPING_TERMS` becomes w_k · (121 / (W·H))^α (α = 1
for "1"). This is a per-area normalisation of the count-based potential terms. The scaled shaping is still
potential-based, so it pays its terminal potential as before.

Not scaled:
- the outcome terms (win, loss, timeout, early_win, terminal_potential, turn_penalty);
- every per-step event, because it rewards one action, whose size does not grow with the board;
- `unit_types`, which is bounded by the number of unit kinds;
- the parameters.

At 11x11 the factor is exactly 1.0. `map_scaling.area_scaled_weights` returns the same dict when the flag is off, and
a copy otherwise. It is applied once per env at its board size, in `PolybotsCombatEnv.__init__`, and so in every slot
of a sized shard. It runs before the existing static `POLYVISION_COMBAT_REWARD_SHAPING_SCALE` and the dynamic
`--shaping-scale-schedule`, which multiply on top.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: none. It is a training reward only, so what a checkpoint
sees and does is unchanged. Tests: `FormulaTest.test_area_shaping`, `RealMapScalingTest.test_16_reports_scaled_settings`
(16x16: city weight × 121/256, win unchanged) and `test_same_game_at_11` (identical rewards at 11x11).

### 9-city cap removed outside the full game (`POLYVISION_UNCAPPED_CITIES=1`, `+uncapped_cities_v1`)

Without `POLYVISION_FULL_GAME`, translate's `_cap_owned_cities` hid our cities beyond `MAX_OWNED_CITIES` (9) and
**dropped their actions**, so on big boards the bot could not train units in, level up or build around its 10th
city onward. The full game already keeps those actions (CHANGELOG 185).

With the flag:
- `tools/arena_bot.translate` keeps the hidden cities' actions outside the full game too (new parameter
  `uncapped_cities`, default from the flag).
- Translate records our true city count as `tribes["0"]["ownCitiesTotal"]`, and only then, so the dict without the
  flag stays exactly as before (golden traces).
- `AnySizeEncoder` uses that count in the any-size `cities_per_area` scalar, which therefore no longer saturates at
  9 cities.
- The 9 city slots and the 9 territory / home-city planes are unchanged: cities 10+ stay out of the slots, as under
  the full game.

What is not done: the full game's two overflow planes (territory and home units of the hidden cities) are not added
outside it. That would be a new observation block (layout, network stem, privileged critic, batched fallbacks) for
a case the full game already covers. Use `POLYVISION_FULL_GAME=1` for it. The batched kernels already fall back to
the legacy path for rows with more than 9 own cities (`base_obs.py:268`, `legal_features.py:356`), so those rows go
through translate and get the flag.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. It also works with `POLYVISION_FULL_GAME=1`, where the actions are kept
already and only the count is new. Contract: the environment version gains `+uncapped_cities_v1`, because the change
alters the legal set and a scalar. `checkpoint_interface` sets the flag back. Tests:
`UncappedCitiesTranslateTest` (20x20 hand-built turn with 12 cities: flag off gives the same dict and the same 9
SPAWNs as before, flag on gives 12 SPAWNs, the count, and otherwise the same dict; the scalar counts 12).

### Game length decoupled from the 20-turn horizon (`POLYVISION_GAME_TURNS=N | side | "11:20,16:30"`, `+game_turns_v1`)

`POLYVISION_MAX_TURNS` (default 20) sets three things together:
- the game length;
- the observation's turn scalars (`turn / N`, turns remaining) and the reward's `early_win` and
  `capital_proximity_late`;
- the version string (`combat_v5_scaled_scalars_horizon_N`).

So a longer game meant a different observation, and an incompatible checkpoint, at every size.
`POLYVISION_GAME_TURNS` now sets only the game length, in learner turns. The horizon keeps everything else, so the
observation function and the version base are those of the horizon:
- `N`: a fixed length;
- `side`: max(horizon, round(horizon · side / 11)), linear in the side, since distances grow with the side. With a
  horizon of 20 that gives 11 → 20, 14 → 25, 16 → 29, 20 → 36, 30 → 55;
- a per-size table, where sizes not listed play the horizon.

The maximum is 200 (engine_fast's round cap). Past the horizon, the clipped economy turn scalars stay at their end
values, the legacy turn scalar goes past 1, and the any-size unclipped scalars (`turn/30`, `log1p(turn)/log 61`)
keep counting. `early_win` is 0 past the horizon.

Code:
- `PolybotsConfig.game_turns` and the `turn_limit` property.
- The three truncation checks (env `_turn_limit_reached`, env and slot-machine opponent loops) read `turn_limit`.
- `tools/batched/eval_slots.py` already had the same split (`--max-turns` over the checkpoint's horizon) for evaluation.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: the environment version gains `+game_turns_v1`, because the
checkpoint sees turns past its horizon. The value itself is not in the version (one run can use several sizes), so
evaluating such a checkpoint needs the flag set by hand. Tests: `FormulaTest.test_game_turns`,
`ConfigTest.test_game_turns_and_caps`, `RealMapScalingTest.test_16_reports_scaled_settings` (16x16 → 29 turns, horizon
20).

### Relative per-action features (`POLYVISION_RELATIVE_FEATURES=1`, `+relative_features_v1`)

The REPORT §A3 item "relative features (e.g. distance to capital)". Each legal row gains 7 columns, after the
wrapper's features and before the three any-size integer columns:
- `has_tile`, `has_capital`, `has_enemy_city`;
- the Chebyshev distance of the row's source tile and of its target tile to our capital;
- the same two distances to the nearest seen enemy city.

Each distance is divided by side − 1, so it lies in [0, 1] at every board size. Polytopia moves in 8 directions, so
Chebyshev is the move distance. Rows without such a tile, or with an unknown reference, get 0, and the flags tell
those cases apart.

The tiles come from the catalog decode of the row's global id (`map_scaling.action_tiles`), not from the integer
columns, because the wrapper writes tile 0 for the extra families' coordinates. The references come from the
translated, fog-limited observation (our capital; enemy cities on explored tiles), so nothing hidden is used.

Code:
- `map_scaling.relative_features`, called in `AnySizeEncoder.finish`.
- The metadata's `legal_action_feature_dim` grows by 7, and `legal_action_feature_version` gains
  `+relative_features_v1`.
- `ppo_ragged.build_args` adds the 7 to `--legal-action-feature-dim` (a 3-line hunk next to the integer columns'
  line).
- `init_from` now grows `spatial_resnet_any`'s action-feature encoder (width = legal width − 3) by its prefix, with
  the new columns at zero, so econ11 or any any-size checkpoint warm-starts with unchanged logits.

Flags: opt-in, needs `POLYVISION_ANY_SIZE=1`. Contract: the environment version and the legal feature version both
gain `+relative_features_v1`, because the change alters what the checkpoint sees. `checkpoint_interface` sets the
flag back. Tests:
- `RelativeFeatureTest`: hand-built 14x14 position with exact distances, padding, and no references.
- `RaggedArgsTest`: width +7.
- `RealMapScalingTest.test_same_game_at_11`: the other columns are identical, the new ones lie in [0, 1], the
  capital flag is always set.
- `test_econ11_warm_start_unchanged_with_relative_features`: econ11's logits are reproduced to 1e-5 on 11x11
  positions with the relative columns present.

### All map-scaled settings off: bit-identical; on at 11x11 / 2 seats: the same game

`tools/tests/test_map_scaling.py::RealMapScalingTest::test_same_game_at_11` plays the same seeded 11x11 game twice:
- once with every new flag off;
- once with all five on (caps, area shaping, uncapped cities, `GAME_TURNS=side`, relative features).

The two runs give identical observations, legal ids, masks, wrapper features, integer columns and rewards at every
step. Only the appended relative columns differ, and the versions, which differ by exactly the four suffixes.
`ConfigTest.test_all_off_is_unchanged` checks that the config (caps, `game_turns`, `cap_base`, turn limit, action limit
for 4 seats) is unchanged with the flags off. With the flags off no new code runs past a flag check. The existing suites
(`test_any_size`, `test_arena_bot`, `test_full_game`, `test_n_players` and the golden traces) pass unchanged.
