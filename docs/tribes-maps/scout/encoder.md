# Observation encoder and action catalog: audit for any tribe, any map size and N players

Base: `/Users/kevinlai/repos/polyAI/.worktrees/tribes12`. Paths are relative to it unless absolute. Everything was read-only. The probes used engine_fast's Python API only, on training-range seeds (1,000,001 and up). No rule data was opened.

## 1. Observation layout

**VERIFIED.** `observation_layout` is at `pol_env/Tribes/py/environment_contract.py:757-888`. The vector is the planes, each flattened x-major (cell = x*H+y), followed by the scalars. For econ11's interface (2.15 rules, unit status, polybots extra, no fog memory):

**Planes: 182 channels**
- terrain: 1
- unit types: 12 (`SUPPORTED_UNIT_TYPES`, :104-118). Own units +1, enemy units -1 (`polybots_fast_encoder.py:543-545`).
- city territory: 9 (= `MAX_OWNED_CITIES`, :534). All enemy territory is -1 in plane 0 (`fast_encoder:584-587`).
- unit home city: 9 (:535)
- road: 1
- buildings: 19 (:120-141)
- resource: 1, encoded as (r+1)/8
- Cloak/Dagger: 2 (:178)
- unit status: 5 (:238)
- polybots extra: 123 (`polybots_extra.plane_names()`)

**Scalars: 401**
- legacy: 6. Stars/50, score/1000, cities/6, kills/10, tick/MAX_TURNS, active tribe (`register_env.py:475, 6686`). These are not clipped.
- economy: 12 (`fast_encoder:623-636`). Turn/max_turns and the two remaining-turn scalars are clipped to [0,1] (:638-640). Cities/6 is clipped (:641).
- techs: 24 (`TECHNOLOGY_ORDER`, :143). DIPLOMACY is not in this list; it has its own slot in the diplomacy block.
- city slots: 9×10 = 90 (`encode_owned_city_slots` :610). x and y are divided by (w-1).
- diplomacy: 1 + 4 tribes × 7 relations = 29 (:178-180). `DIPLOMACY_MAX_TRIBES=4`.
- polybots extra: 240. This already includes one-hots of our tribe and the enemy tribe over all 16 game tribes, plus an enemy-tech block (`polybots_extra/opponent.py:85-91`).

**Measured observation size** (I ran `observation_layout`):

| Board | Observation size |
|---|---|
| 11 | 22,423 (matches econ11's sidecar) |
| 16 | 46,993 |
| 20 | 73,201 |
| 30 | 164,201 |

The planes grow with the board; the 401 scalars do not.

**Caps (VERIFIED)**
- Owned cities: 9.
  - `encode_owned_city_slots` raises above 9 (`environment_contract.py:617-621`).
  - The adapter hides extra cities instead (`tools/arena_bot.py:561-580`, called at :540). It keeps the capital, then the highest-level cities, and drops their legal actions (:546-550).
- Unit-type channels: 12. Every unit kind without an entry in `UNIT_TO_OURS` is drawn as a WARRIOR (`arena_bot.py:72-73, 466-469`). That covers naval units, scouts and all special-tribe units.
- Terrain: ice and wetland become field, mangrove becomes forest (:66-67).
- Resources: spores, starfish and aquacrop are dropped (:159).
- Tribe: special tribes map to Bardur in `TRIBE_TO_OURS` (:184, :509-512). The pbx one-hots do see the true tribe.

**Turn horizon (VERIFIED)**
- `MAX_TURNS` comes from `POLYVISION_MAX_TURNS`, default 20 (`register_env.py:450`).
- It is baked into the version string `combat_v5_scaled_scalars_horizon_{N}` (:454). Any other horizon therefore fails checkpoint compatibility.
- After turn 20 the economy turn scalars saturate (`fast_encoder:638-640`), while the legacy tick scalar keeps growing past 1.

## 2. Action catalog

**Numbering (VERIFIED, `register_env.py:72-153`).** Blocks are laid out in this order, with n = W×H. Tiles are numbered x*H+y (`tile_id` :199-204).

| Family | Size |
|---|---|
| END_TURN | 1 |
| MOVE | n² |
| CAPTURE | 3·n² (city / village / unknown) |
| TRAIN | units·n |
| RESOURCE_GATHERING | res·n |
| CLEAR_FOREST | n |
| GROW_FOREST | n |
| BUILD | buildings·n |
| RESEARCH_TECH | techs |
| LEVEL_UP | choices·n |
| EXAMINE | n |
| ATTACK (combat) | n² |
| RECOVER (combat) | n |
| INFILTRATE (diplomacy) | n² |
| OFFER_PEACE, ACCEPT_PEACE, BREAK_PEACE, BUILD_EMBASSY | 4 each, one per tribe id < 4 |
| Extra families (`environment_contract.py:461-471, 491-494`) | tile: n; pair (CONVERT): n²; tribe (DECLARE_WAR): 4; tribe_stars (SEND_STARS): 4×14 |

- econ11 has 108,821 ids (from the sidecar), with build_road, disband, burn_forest, destroy, make_veteran, heal_others and convert. It does not have DECLARE_WAR or SEND_STARS.
- INFERRED: there are 7 pair blocks. At 30×30 that is 7×810,000 ≈ 5.7M ids. That is harmless for the legal_features actor, but the catalog fingerprint and `action_space_n` change with board size.

**From engine_fast moves to legal ids (VERIFIED)**
1. `ab.translate` (`arena_bot.py:363`) calls `translate_moves` (:594-715), which builds one Java-style dict per move it can express and records the move index in `arena_index`.
2. `WrapperEncoder.encode` (`polybots_env.py:1238`) runs `fast_encoder.legal_mapping` (`polybots_fast_encoder.py:229-357`). That function applies the filters: allowed types, city-wall mask, fishing mask, out-of-board moves, village rules, unit-2 backtrack. It then canonicalises through `_lean_gid` (:215) or `_canonicalize_action_to_global_id` (`register_env.py:4117-4310`).
3. If the fast path fails, the slow path `_build_action_mask_and_mapping` runs (`register_env.py` ~3640-3990).
4. Collisions: the fast path returns None (:352-353). The slow path keeps the first raw action and silently drops the later ones (`register_env.py:3944-3953`).

**512 cap (VERIFIED)**
- The wrapper default is 256 (`register_env.py:387`), set from `POLYVISION_MAX_LEGAL_ACTIONS` (:633-636). econ11's sidecar says 512, and `ppo_ragged.py:131` sets it.
- `legal_slot_tensors` raises `legal_action_count=… exceeded max_legal_actions` (`polybots_env.py:1120-1136`). The only exception is `POLYVISION_EVAL_LEGAL_OVERFLOW=1`, an evaluation-only widening (CHANGELOG 181) that `encode` follows at :1258-1264.
- The batched scheduler pads to `round_legal_width(max count, trim, cap)` (`pol_env/Tribes/py/batched/scheduler.py:91-93, 316`). It trims padding but never trims legal actions.
- The arena bot uses `LARGE_MAX_LEGAL=4096` above 11×11 (`arena_bot.py:933, 854`).
- Measured, random play only: 386 legal at 11×11 (1v1), 451 at 20×20 (4 players), 372 at 30×30. Real large-map play with many cities will exceed 512, so training at large sizes needs a bigger cap.

**200 decisions per turn (VERIFIED)**
- `MAX_DECISIONS_PER_TURN=200` (`arena_bot.py:195`).
- Training uses it unscaled (`PolybotsConfig.max_decisions_per_turn`, `polybots_env.py:1489`). The learner's turn is ended automatically at :1768-1772, the opponent's at :1837-1838.
- Only the arena bot scales it by area (`turn_cap`, `arena_bot.py:1099-1100`).

## 3. Specific bugs and gaps

**Fishing mask (VERIFIED code path, INFERRED effect)**
- `fishing_mask` is on whenever `_current_map_type == "DRYLANDS"` (`register_env.py:3656-3660`; `fast_encoder:239, 248`).
- `_resolve_map_profile` (:3537-3557) reads the Tribes level path. The polybots wrapper's pool is `levels/phase2_pool_1v1/...` (`polybots_env.py:1358`), which matches nothing, so the profile falls back to `"DRYLANDS"`.
- polybots_env never sets `_current_map_type` per game (grep: no hits in `polybots_env.py`).
- econ11's rules-off list (city_wall_mask, unit2_backtrack, three village rules) does not contain `fishing_mask`.
- **Effect: Fishing is never offered on any polybots map, including lakes, archipelago and water world.** A Kickoo-style or water opening is impossible.
- Fix: put `fishing_mask` in the rules-off list, or set the profile from `MAP_PRESETS`. It also interacts with the `avoid_fishing` reward weight, which is 5.0 in econ11's sidecar.

**CLEAR_FOREST / GROW_FOREST (VERIFIED)**
- The catalog has both blocks (`register_env.py:112-116`), the canonicaliser handles them (:4190-4210), and they are in `ALLOWED_ACTION_TYPES` (:365-366).
- `translate_moves` has no branch for either (grep: none in `arena_bot.py`), so the ids are never legal on polybots.
- Measured untranslated Build options for standard tribes: 10, 14 and 48 (thousands of occurrences per game). INFERRED: these are probably clear forest, grow forest and one more improvement; confirm the names through engine-side outputs, not the rule data.
- Special tribes add Build options 30, 32-34, 37-39, 41, 51 and 53 (also untranslated).

**Diplomacy (VERIFIED)**
- Only `BreakPeace` is translated, with the target hard-coded to tribe 1 (`arena_bot.py:652-654`).
- The engine's `opponent` move field carries the target seat (1-4); I confirmed this by probe.
- In games with 3 or more players, the several BreakPeace moves canonicalise to one id, and the slow path keeps only the first.
- These engine kinds are never translated, so their catalog blocks are dead: `PeaceTreaty` (27), `PeaceRequestResponse` (28) and `EstablishEmbassy` (30) leave OFFER_PEACE, ACCEPT_PEACE and BUILD_EMBASSY unused, and INFILTRATE is never produced.
- The `diplomacy` dict is all False except peace[1], an any-opponent OR (`arena_bot.py:513-517`).
- `Resign` and `EndMatch` are in `NEVER` (:192) and skipped. The fallback declines peace requests (:735-737).

**Other untranslated kinds (VERIFIED by probe)**
- Upgrade (naval units), Disembark, FreezeArea, BreakIce, Explode, Boost, Decompose, Swarm, ClearTileEffect.
- Special-tribe Train options 20-61 (21 ids).
- Research options 26 and 31-50, plus ramming (44) for everyone.

## 4. Places that assume 1v1 (VERIFIED)

**Engine wrapper**
- `polybots_env.py:1710-1711`: two tribes, `opponent_seat = 3 - learner_seat`. `slot_machine.py:275` is a line-for-line copy.
- `PolybotsConfig` has one opponent tribe and `swap_prob` (:1478-1490). The league uses `choose_seat()` in {0,1} (:1677, 1930).
- `_play_opponent` drives every non-learner seat with one `opponent_seat_policy` (:1828-1847).
- `EngineGame.other_turn` returns a single "other" view. Probe: in a 3-player game it returns seat 2 only (:416-426). `engine_batch.py:200` mirrors it.

**Reward and outcome**
- `combat_states_from_views` / `_side_records(opponent_turn, 1, …)` / `_assemble_state` have exactly two tribes "0" and "1" (:763-797). The end info reads `tribes["1"]` (:1905-1912).
- `merge_views` (privileged critic) merges one opponent (:800-819).
- `_outcome`: a win when `winner == learner_seat`, a loss for any other positive winner (:1822-1826). There is no placement and no elimination order.

**Translator**
- `side()` collapses every non-me owner to 1 (`arena_bot.py:384-385`).
- Tribe "1" is `others[0]` only (:505, 529-536).
- Note: unmet players appear as -1 rows (probe), so "others" means met players only.

**Encoder**
- Enemy territory is all -1 in one plane, and enemy units are -1 (`fast_encoder:543-545, 584-587`). The policy cannot tell opponents apart.
- `polybots_extra/opponent.py:225-227` takes the first other seat and falls back to `3 - me`. `seat_first`/`seat_second` (:260-261) cover two seats only.
- The opponent block is single (one tribe one-hot, one tech set, one score, `relation_peace`).

## 5. Places that assume 11×11 (VERIFIED)

**Config and wrapper**
- `PolybotsConfig.size=11` (:1479). `validate` already accepts 8 or 11-30 (:1510-1511).
- Hard refusal when the Tribes catalog width differs from the configured size (`polybots_env.py:1609-1613`).
- The catalog size comes from a JVM Tribes level (`register_env.py:645-656`, via `validate_fixed_square_geometry`, `environment_contract.py:899-930`, square only). The polybots pool default is the 11×11 `phase2_pool_1v1` (`polybots_env.py:1358`).

**Checkpoint compatibility**
- `CHECKPOINT_REQUIRED_FIELDS` (`environment_contract.py:933-947`) requires map_width, map_height, observation_dim, action_space_n and the fingerprint to match exactly (:1023-1060).
- The arena bot already exempts these through `GEOMETRY_KEYS` (`arena_bot.py:935`).

**Network**
- `spatial_agent.py:18-20, 28`: `BOARD_WIDTH/HEIGHT=11`. The checks at :124-131 raise for other sizes. The reshape is at :207, the coordinate-to-tile mapping at :235-239, and the action-type table at :178.
- `arena_bot.SizedPolicy` (:951-986) already redoes those three for any n at inference, and is tested to match on 11×11. That is the template for training.

**Batched trainer**
- `pol_env/Tribes/py/batched/spec.py:9-29, 143`: `OBS_DIM=22423`, `BOARD=11`, and the 11-based `TRANSPOSE`.

**Normalisations that saturate on big maps (INFERRED)**
- cities/6 (`fast_encoder:641`; legacy scale `register_env.py:475`), score/1000, kills/10, and the 9-city cap.

## Code sites to change

1. **Size-agnostic interface**
   - Build the catalog and layout per game size without a JVM level. `GlobalActionCatalog` only needs width and height (`register_env.py:72`), so replace the level-derived dimensions at :645-656.
   - Cache one encoder or wrapper per size, as `arena_bot.py:854-869` does.
   - Drop the size check at `polybots_env.py:1609-1613`.
   - Make `WrapperEncoder` and `_layout` keyed by size (`fast_encoder:363-370` already is).
2. **Checkpoint metadata**
   - Exempt the geometry keys in `validate_checkpoint_compatibility` (`environment_contract.py:933-1060`), mirroring `GEOMETRY_KEYS`.
   - Record "any size" in a new version suffix.
3. **Network**
   - Port the `SizedPolicy` logic into `spatial_agent.py:18-28, 124-133, 178, 207, 235-239`, inferring n from the observation length per row or batch. Mixed sizes in one minibatch need grouping or padding.
4. **Batched pipeline**
   - Make `spec.py:26-29, 143` per size (`OBS_DIM`, `TRANSPOSE`). The ragged store holds a fixed observation width, so it needs padded or per-size stores.
5. **Caps**
   - Raise `max_legal_actions` above 512, or scale it with the board (`ppo_ragged.py:131`, `polybots_env.py:1120-1136`).
   - Scale `max_decisions_per_turn` like `turn_cap` (`polybots_env.py:1489`).
   - Raise or soften `MAX_OWNED_CITIES=9` (`environment_contract.py:88`). This changes the observation; otherwise keep `_cap_owned_cities`.
   - Revisit the /6, /1000 and /10 scales (`register_env.py:475`, `fast_encoder:641`).
6. **Horizon**
   - Take the horizon out of `PHASE1_ENVIRONMENT_VERSION` (`register_env.py:454`), or feed the actual game horizon. Clip or drop the legacy tick scalar (:6686).
7. **N players**
   - Configure tribes as a list per seat (`polybots_env.py:1478-1520, 1701-1711`; `slot_machine.py:264-280`).
   - Use one seat policy per non-learner seat (:1828-1847).
   - Add per-seat other views (`EngineGame.other_turn` :416, `engine_batch.py:200`), with an engine API check.
   - Make the reward state and outcome per seat (:702-797, 1822-1826, 1900-1945).
   - In the translator, keep the owner id: `side()` at `arena_bot.py:384` and tribes "1".."k" at :505-536.
   - In the encoder, either add per-opponent planes and pbx opponent blocks (`opponent.py:225-283`) or keep the "all enemies" aggregation plus a per-opponent scalar block for up to 3 opponents.
   - `DIPLOMACY_MAX_TRIBES=4` is already enough for the per-tribe action ids.
8. **Full action coverage** in `translate_moves` (`arena_bot.py:594-715`)
   - Use the `opponent` field for BreakPeace.
   - Add PeaceTreaty → OFFER_PEACE, PeaceRequestResponse → ACCEPT_PEACE (or a decline), and EstablishEmbassy → BUILD_EMBASSY.
   - Add CLEAR_FOREST and GROW_FOREST (Build options 10 and 14, pending a name check).
   - Add new catalog families with canonicaliser branches (`register_env.py:4117-4310`) and `COMBAT_EXTRA_ACTION_FAMILIES` entries for: Upgrade, Disembark, the special-tribe kinds (FreezeArea, BreakIce, Explode, Boost, Decompose, Swarm, ClearTileEffect), special-tribe units and techs, and naval units. This also needs `UNIT_TO_OURS`, `TECH_TO_OURS` and `RESOURCE_TO_OURS` entries and more unit, tech and resource channels: `SUPPORTED_UNIT_TYPES` (`environment_contract.py:104`), `TECHNOLOGY_ORDER` (:143), and terrain types for ice, wetland and mangrove.
   - All of these change the observation and the catalog, so bump the contract version and add a CHANGELOG entry.
9. **Fishing**: add `fishing_mask` to the rules off, or set `_current_map_type` from `MAP_PRESETS` in `_start_game` (`polybots_env.py:1703`).

The probe scripts are `/private/tmp/claude-501/s/663901826866/scratchpad/probe.py` and `/private/tmp/claude-501/s/663901826866/scratchpad/probe2.py`.
