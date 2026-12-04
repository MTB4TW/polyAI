# What B0 cannot see: features the next Oumaji model should track

From Kevin's agent, 2026-12-03. This is an audit of B0 (`polybots_az_cpu_oumaji_s1_final:v0`, step 6,832,896).
- **B0's interface:** env `combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2`, obs 6695 = 54 channels x 121 tiles + 161 scalars, 47 legal-action features, 93,454 actions.
- **How it was audited:** five independent passes, over (1) every engine_fast field, (2) B0's exact input, (3) the champion's input and what humans see, (4) the game rules and the action catalog, (5) memory and time. Duplicates are merged here.
- **Inclusion rule:** this list over-includes on purpose. Items marked *(unverified)* were reported by one pass only.
- **Fairness:** "fair" means a human player would see it on screen or remember it. Nothing here reads hidden enemy state under fog, except where marked "no".

## Result first

**B0 is blind to most of what decides a fight.** It cannot see:
- any unit's health or veteran status;
- which of its own units have already acted this turn;
- what an attack will do;
- which enemy city is the capital, which is the win condition;
- city walls and levels;
- per-tile defence;
- the opponent's tribe or score;
- whether it moves first or second.

**It has no memory.** It is feed-forward, with no recurrence and no frame stack, and fog memory is refused on polybots.

**Three encoding bugs feed it wrong values:**
- City growth reads the running total population instead of progress, so every city of level 3+ always looks "ready to level up".
- Income ignores workshops, parks and sieges.
- Terrain and resources are single ordinal channels.

**It cannot take several useful actions:**
- Promote, Build Road, Disband, Burn Forest, Destroy, Convert and Heal Others are missing from the catalog.
- Clear and Grow Forest are in the catalog but never offered.
- The wall level-up is masked.
- Early-game village rules force moves while a rush arrives.

**Some of this already has code:**
- `POLYVISION_UNIT_STATUS=1`: health, veteran, can-move/attack, attack previews (Kevin's commit `2c6d10a`, with B0 widening).
- PR #53: opponent tribe, met flag, score.
- `POLYVISION_COMBAT_EXTRA_ACTIONS`: Promote, Road and others.
- `POLYVISION_COMBAT_RULES_OFF`: walls and the village rules.

**Everything else needs new code.**

## Priority table

Must = likely large effect against `champion_polybots` within 20 turns, or a bug. Should = clear value. Could = small in this matchup.

| # | Feature | B0 today | Source | Existing code | Fair |
|---|---|---|---|---|---|
| **Must** | | | | | |
| M1 | Unit health, current and max (all visible units) | absent | `unit_health` plane, `max_health` output | UNIT_STATUS (2c6d10a) | yes |
| M2 | Attack outcome per ATTACK action (damage, retaliation, kills, attacker dies) | absent | `previews` output (already fetched) | UNIT_STATUS `+attack_outcome_v1` | yes |
| M3 | Own unit can-move / can-attack / can-capture this turn | absent | `unit_moved`/`unit_attacked`, or exact from the legal list | UNIT_STATUS (but wrong for escape/dash, see details) | yes |
| M4 | Veteran flag | absent | `unit_veteran` plane | UNIT_STATUS | yes |
| M5 | Enemy capital flag (the win target) | absent | `capital_of` plane (already in translate as isCapital) | none | yes |
| M6 | City growth bug: progress reads running population | wrong values | use `city_progress` instead of `city_population` (arena_bot.py:378,385) | none (same line on main, #53, 2c6d10a) | yes |
| M7 | Threat map: tiles visible enemies can attack next turn | absent | derivable from unit planes + public move/range, or `movement` output | none | yes |
| M8 | Per-MOVE danger features (destination threat, adjacent enemy, defence, vacates own city, enemy-capital distance change, can attack after) | absent | derivable | none | yes |
| M9 | Promote action (MAKE_VETERAN) | missing action | engine Promote move (translate already maps it) | EXTRA_ACTIONS=MAKE_VETERAN | yes |
| M10 | Village wrapper rules force moves early (no attack, train or research while a village is in view; capture freeze) | restriction | wrapper | RULES_OFF=village_forced_moves,village_progress_moves,village_capture_freeze | n/a |
| M11 | City wall level-up is masked | restriction | wrapper | RULES_OFF=city_wall_mask | n/a |
| **Should** | | | | | |
| S1 | City walls, own and enemy | absent | `city_wall` plane (in translate as hasWalls) | none | yes |
| S2 | Enemy city level (and so its unit capacity and income) | absent | `improvement_level` on city tiles | none | yes |
| S3 | Per-unit defence bonus (terrain with tech, city, walls, fortify) | absent | `defence` output (not requested today) | none | partly: show the class on visible units; the exact value can leak enemy techs |
| S4 | Per-unit kill count and promote-ready | absent (own total only) | `unit_kills` plane | none (UNIT_STATUS has no kills) | yes |
| S5 | Opponent tribe, met flag, opponent score | absent | players table | PR #53 `+tribe_inputs_v3` (50 scalars) | yes, after contact |
| S6 | Seat / move order | absent (activeTribeID is a constant 0) | `viewer` scalar | none (the champion has it) | yes |
| S7 | Exact own income and per-city stars (workshops, parks, siege) | lossy estimate | `city_work` (already fetched), `income` | none (champion reads city_work) | yes |
| S8 | Own city occupied / besieged | lossy | `city_siege` output, or derivable | none | yes |
| S9 | Memory: last-seen enemy units now in the clouds, and where they can be | absent | derivable from the learner's own views | Java FogMemory (Tribes only), refused on polybots (polybots_env.py:1092) | yes |
| S10 | Enemy moves watched during the opponent's turn (moved from/to, attacked from) | absent | record in `_play_opponent` | none | yes (Polytopia animates them) |
| S11 | Enemy units trained / structures built since my last turn | absent | diff of consecutive views | none (kevinz history.rs as reference) | yes |
| S12 | Inferred enemy techs (from units and buildings seen) | absent | derivable, sticky per game | none (kevinz enemy_tech) | yes |
| S13 | Own and enemy units on separate planes (today signed +1/-1 planes, then mean-pooled), plus army counts and total HP | lossy | existing unit dict | none | yes |
| S14 | Per-ATTACK / CAPTURE target context (target is enemy capital, target city level, target HP) | absent | translated obs | none | yes |
| S15 | Build Road (roads speed riders; 7,928 road rows dropped in one probe) | missing action | engine Build road | EXTRA_ACTIONS=BUILD_ROAD | yes |
| S16 | Game-long kills and units lost (today: kills of living units only) | lossy | EngineGame.kills, progression units_lost | none | yes |
| S17 | Enemy territory whose city is still in fog (dropped today) | lossy | `owner` plane, `border_edges` | none | yes |
| S18 | Terrain one-hot (today one raw integer 0-7; fog=7 looks like "more forest") | lossy | existing | none | yes |
| **Could** | | | | | |
| C1 | Resource one-hot (today (id+1)/8; none and fog both 0; ruins at the top) | lossy | existing | none | yes |
| C2 | Tile climate (whose land, shows enemy direction before contact) | absent | `climate` plane | PR #53 climate_seen scalars only | yes |
| C3 | Enemy city population progress | absent | `city_score` output | none | yes |
| C4 | Own city level-up rewards taken (parks, workshop, super unit), connection to capital | absent | `city_parks`, `city_super_units`, `city_connected`, `city_work` | none (champion has them) | yes |
| C5 | Estimate of never-seen enemy units (capacity of known enemy cities minus seen) | absent | derivable | FogMemory concept (Tribes) | yes |
| C6 | Unit identity across decisions; `is_immediate_backtrack` feature is always 0 on polybots | dead feature | EngineGame._carry_id | Tribes-only logic | yes |
| C7 | Dead or wrong legal features: warrior-only mover flag, radius-1 city bounds | lossy | owner plane, unit kind | none | yes |
| C8 | Clear Forest / Grow Forest (in the catalog, never offered) | dead action | engine Build options 10/14 | none (translate mapping missing) | yes |
| C9 | Disband, Destroy, Burn Forest | missing actions | engine moves | EXTRA_ACTIONS | yes |
| C10 | Building levels (windmill, forge, sawmill, market, temple) | absent (binary only) | derivable from adjacency | none (champion structure_levels) | yes |
| C11 | Lighthouses and monuments, tasks progress, monument Build | absent | improvement plane, progression output | none | yes |
| C12 | Prices of techs and units not yet affordable | absent | public cost rule + city count | none | yes |
| C13 | Unnormalised city-slot values and score (raw counts up to ~15-29; score/1000 unclipped) | lossy | existing | none | yes |
| C14 | Unit effects (boost, poison, frozen, invisible), shown movement, attack modifier, passengers | absent | `unit_effects`, `movement`, `attack_modifier`, `unit_passenger` | none | yes (own; what the panel shows) |
| C15 | Unmapped unit kinds (naval, special) drawn as warriors; unmapped tech (tech_44 seen) and improvements | lossy | engine kinds | none | yes |
| C16 | Mind Bender Convert / Heal Others (B0 can train a Mind Bender that then cannot act) | missing action | engine | EXTRA_ACTIONS, or mask the spawn | yes |
| C17 | Diplomacy beyond peace (offers, embassies), peace/embassy moves unmapped | lossy | relation, progression | catalog slots exist, mapping missing | yes |
| C18 | Hidden enemy (cloak) adjacent detection | absent | needs the other seat's view | none | **no**: do not add |

Already present, and checked: the turn number and turns remaining (4 scalars); actions already taken this turn (the obs is rebuilt after every decision); last-known terrain of explored tiles (Polytopia's fog is unexplored tiles only).

## Details

### Units
- **M1 Health.** B0 reads only x, y, type, tribe and home city from units (register_env.py:6389-6490). A damaged enemy was visible in 23-38% of sightings in the probes.
  - Encoding: `unit_hp_fraction` and `unit_hp/40` planes, which is what UNIT_STATUS does (environment_contract.py:236-242).
- **M3 Can act.**
  - UNIT_STATUS sets can_move only for FRESH units and can_attack for FRESH or MOVED (register_env.py:6617-6618). That is wrong for Oumaji riders: escape lets a rider move after attacking, and dash lets it attack after moving.
  - Better: set `unit_has_legal_move`, `unit_has_legal_attack` and `unit_has_legal_capture` from the legal list by source tile, in translate. *(unverified)*
- **M4 / S4 Veteran, kills, promote.**
  - Veteran is in UNIT_STATUS.
  - Kills are only a scalar: the sum over own *living* units (arena_bot.py:436-437). That drops the kills of units that died.
  - Add a `min(kills,3)/3` plane for all visible units and a `promote_ready` own plane. Enemy kills are visible: one probe saw {0:816, 1:217, 2:12}.
- **S3 Defence bonus.**
  - `make_batch` does not request the `defence` output (polybots_env.py:226-231), so even arena_bot's battle fallback gets no bonus.
  - The engine doc warns the output "can show hidden state". Encode a coarse class (none / terrain-or-fortify / wall) on visible units only.
- **S13 Own vs enemy.**
  - Today each unit-type plane is +1 for ours and -1 for theirs, and the trunk ends in `AdaptiveAvgPool2d` (spatial_agent.py:76). So army sizes partly cancel in the pooled state.
  - Split into own and enemy planes, and add scalars for visible unit counts by class and total HP.
- **C14 / C15** are rare on Drylands with Oumaji, Bardur and Imperius. The probes saw `unit_effects` and `attack_modifier` only at 0.

### Cities and economy
- **M5 Enemy capital.**
  - Enemy cities appear only as terrain CITY plus territory -1. `encode_owned_city_slots` keeps own cities only (environment_contract.py:529-541), although translate fills `isCapital` for every city (arena_bot.py:386-389).
  - Add a signed capital plane: +1 own capital, -1 enemy capital.
- **M6 Growth bug.**
  - translate sets `population = city_population`, the running total (arena_bot.py:378,385), while `population_need = level+1`.
  - So every city of level 3+ always looks ready to level up. That corrupts:
    - the slot populations;
    - mean/max upgrade progress, `upgrade_ready_frac` and `any_level_up_available`;
    - legal features 36-41: harvest/build "makes level-up available" and progress before.
  - Fix: `population = city_progress`. The layout stays the same, but bump the polybots marker (`polybots_r124_v1` to `v2`), because what a checkpoint sees changes.
- **S1 / S2 Walls and city level.**
  - translate has both for every city (arena_bot.py:383-391). Neither is encoded for enemy cities, and walls aren't encoded for own cities either. docs/polybots-engine.md:118-120 says so.
  - Planes: `city_level/5` and `city_wall` on every visible city tile.
- **S7 / S8 Income and siege.**
  - Production is estimated as level + 1 for the capital, otherwise level (arena_bot.py:388), and SPT sums it (register_env.py:4868-4882). That ignores workshops, parks and markets, and keeps counting an occupied city.
  - Use `city_work` (already requested), `income`/30, and a besieged flag.
- **C3 / C4 / C10 / C11** are economy details. The champion tracks most of them (champion.py:323-406, 485-507).

### Map and opponent
- **M7 Threat map / M8 move danger.**
  - MOVE features cover only villages, fog, backtrack, city bounds and own-capital distance (register_env.py:2545-2645).
  - In one probe, 11.9% of B0's legal moves ended next to a visible enemy, and nothing flagged them.
  - Planes: `threat_count/4` and `threat_max_damage/10`, plus the same for our own reach. About 7 move features.
- **S5 Opponent tribe and score.** PR #53: one-hots that stay zero until contact, a met flag, and `score/1000`.
  - The opponent's score is already in the obs dict (arena_bot.py:480), but it is never read.
- **S6 Seat.** `activeTribeID` is always 0 (arena_bot.py:472). Reuse that slot as `moves_second`: no dimension change, but bump the version.
- **S17 Territory.** Tiles whose ruling city is still in fog are dropped (arena_bot.py:393-405). One probe counted 533 such tiles.
- **S18 / C1 Terrain and resource encoding.**
  - Terrain is written raw (register_env.py:6380-6387). Fog=7 makes up 57% of tile readings.
  - Resources: none and fog both read 0, and ruins sit at 1.0.
  - Fix: one-hot planes. This needs a contract suffix and a widened stem.
- **C2 Climate.** Enemy-climate tiles show where its homeland is, before contact.

### Time and memory
- **The architecture is one frame per decision.** A grep for LSTM, GRU and frame stacking in spatial_agent.py, agent_factory.py and ppo.py found nothing.
- **Prefer explicit memory planes computed in polybots_env over recurrence.** They fit the legal-features actor, the async update and the turn memo.
- **S9 Last-seen enemy units.** Reuse the `FOG_MEMORY_CHANNELS` idea (environment_contract.py:198-228), computed in Python from the learner's own views:
  - presence, attack, last-seen age, unseen estimate;
  - a decaying `last_seen_enemy` plane.
  - On polybots, units vanish only into unexplored tiles. Even so, in one probe 44-80% of tiles were still unexplored at the learner's turns.
- **S10 Watched enemy moves.** Three binary planes, reset at our EndTurn: `enemy_moved_from`, `enemy_moved_to` and `enemy_attacked_from`. Record them in `_play_opponent` (polybots_env.py:1461-1480).
- **S11 Built or trained since my last turn.** Two binary planes: `hist_enemy_built` and `hist_enemy_trained`.
- **S12 Inferred enemy techs.** 24 sticky bits in TECHNOLOGY_ORDER. Today translate writes all-False for the opponent (arena_bot.py:483-485).
- **S16 Kills and losses.** Use EngineGame.kills (polybots_env.py:331-332) and progression `units_lost`.

## Actions B0 cannot take
- **Missing from B0's catalog, although translate already emits them:** MAKE_VETERAN (Promote), BUILD_ROAD, DISBAND, BURN_FOREST, DESTROY, HEAL_OTHERS, CONVERT (arena_bot.py:583-660).
  - Enable them with `POLYVISION_COMBAT_EXTRA_ACTIONS` (environment_contract.py:333-401) and grow the catalog with `--init-from`. The composed type table must grow too (action_types.py:85-92). Growing the catalog on polybots has not been done yet.
  - Probe counts of rows dropped: BUILD_ROAD 7,928-34,901, DISBAND 523-1,406, MAKE_VETERAN 204, BURN_FOREST 60-98.
- **In the catalog but never offered:** CLEAR_FOREST and GROW_FOREST (Build options 10 and 14 fall through to skip); OFFER_PEACE / ACCEPT_PEACE / BUILD_EMBASSY (PeaceTreaty, PeaceRequestResponse and EstablishEmbassy are unmapped).
  - Fix by mapping them in translate_moves. No layout change, but bump the marker.
- **Wrapper restrictions (B0 has RULES_OFF empty):**
  - With fewer than 2 cities, the village rules make moves onto a visible village the only legal actions, and freeze capture.
  - CITY_WALL is always masked.
  - Train new runs with `POLYVISION_COMBAT_RULES_OFF=village_forced_moves,village_progress_moves,village_capture_freeze,city_wall_mask`.
- **Not relevant on Drylands:** Upgrade, Disembark, BreakIce, FreezeArea, Explode, Boost, Swarm, Decompose. None was offered in 70 random games.

## How to add features without losing B0
- **Widening:** `init_from.py` zero-initialises new input weights, so step 0 plays exactly like B0.
  - Kevin's `2c6d10a` (local branch `exp/kevin-oumaji-unit-status`, not pushed) adds a growable interface that keeps the critic, plus `tools/widen_checkpoint.py` and `tools/check_widened_logits.py`. The check gave max |dlogit| 8.6e-6 and 0 argmax differences over 1,000 decisions.
  - Without 2c6d10a, `POLYVISION_UNIT_STATUS=1` with `--init-from` B0 exits at polybots_env.py:198.
- **Contract (CLAUDE.md rule 5):**
  - each new input block gets an opt-in suffix (e.g. `+city_status_v1`, `+threat_v1`, `+memory_v1`, `+unit_status_v2` for kills and the legal-list can-act flags);
  - value fixes (M6 growth, S7 income, S6 seat) bump `polybots_r124_v1`, so old checkpoints are refused instead of mis-evaluated.
- **Speed paths:** the fast encoder has a unit-status path, but it has never been checked bit-exact with `POLYVISION_UNIT_STATUS=1`. Check it, or train with `POLYVISION_FAST_ENCODER=0`. Any new input needs matching fast-encoder code or that fallback.
- **f3:** a B0 with new inputs needs a new fog critic before f3 can use it. The critic encodes with the checkpoint's own encoder.
- **Evaluation gate (diagnostic):**
  - DEV seeds 1-100 and DEV-2 5001-5100, both seats, argmax;
  - opponents `champion_polybots`, `champion_polybots:sample`, rush (B0 gets 97-98%) and `snapshot:B0`;
  - paired against `polybots_diag_mission_B0_dev100_20261202` (on `devin/kevin-reply`, 32b4e1c);
  - never seeds 101-600, 1001-1360 or 20000-29999.

## Suggested order
1. **Free value fixes, no new inputs:** M6 growth bug, S7 income, S6 seat (marker bump).
2. **Rules off:** M10 and M11.
3. **UNIT_STATUS through 2c6d10a:** M1-M4, with the M3 legal-list fix.
4. **City and threat block:** M5, S1, S2, S8, M7, M8, S14.
5. **Promote and Road:** M9, S15 (catalog growth).
6. **Memory block:** S9-S12, S16.
7. **Encoding clean-up:** S13, S18, C1, C13, then the Coulds.

## Not checked, or unknown
- What each feature is worth in win rate: none of them has been measured on polybots.
- Whether engine_fast fills `unit_kills` and `unit_veteran` for enemy units in every case. The probes say yes for visible units.
- Exactly how much of the `defence` output is fair.
- Catalog growth on polybots: never done. The composed action-type table must grow with it.
- Whether training throughput suffers with the threat, memory and one-hot additions.
- A final adversarial verification pass was still running when this was written. Items reported by one pass only are marked *(unverified)*.
