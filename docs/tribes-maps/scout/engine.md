# engine_fast capability probe (read-only, dev seeds 1-100, packaged rules only)

How I ran it: `engine_fast.Batch(...)` with no `rules=` argument. `ENGINE_FAST_RULES` was empty, so the engine used the rules built into the package (RULES=124, per the `Batch` docstring). I opened no rules file. I ran 4 probe scripts:
- `/private/tmp/claude-501/s/663901826866/scratchpad/probe1.py`: map sizes, seat counts, map presets, modes, tribes
- `/private/tmp/claude-501/s/663901826866/scratchpad/probe2.py`: random play in 12 games on water maps with the special tribes, 6000 decisions each, about 60 s
- `/private/tmp/claude-501/s/663901826866/scratchpad/probe3.py`: our adapter `arena_bot.translate` run on special-tribe games
- two inline snippets: starting state when playing as seat 2, and `table_slots`

All seeds were 1 to 61.

## API surface (VERIFIED, from `dir(engine_fast)` and docstrings; no .pyi stubs exist)

- `__init__.py` only does `from .engine_fast import *` (compiled `engine_fast.abi3.so`, version 0.2.0).
- **`Batch(games, size, workers, backend, rules, outputs=...)`**: every game in one batch has the same board side, "side 11 to 30, or 8 for nano".
- **`reset(slots, seeds, tribes, map, mode, action_limit)`**: `tribes` takes "one tribe id per seat (two to four)". A configuration the engine does not accept marks the slot refused (status 4) instead of raising.
- Other methods:
  - `moves`, `step`, `step_table`, `masks`, `table_rows`, `views`, `other_views`
  - optional outputs: `previews`, `defence`, `income`, `max_health`, `movement`, `attack_modifier`, `city_*`, `border_edges`, `progression`
  - `export_state`/`import_state` (PolyAI patch), `load`/`command` (live games), `queue`/`restart_finished`/`step_device` (GPU only)
- Constants: `KINDS`, `TILE_PLANES` (29 planes), `PLAYER_FIELDS=[seat,tribe,relation,score]`, `SCALAR_FIELDS=[viewer,turn,stars]`, `STATUS`, `TABLE_SCHEMA`, `PROGRESSION` (73 ints: monuments, tasks, lighthouses, embassy).
- `other_views` returns only "the next seat in turn order after the player to move". In a 3 or 4 seat game, the privileged critic and reward totals therefore see one opponent, not all of them (from the docstring).
- Our wrapper:
  - `make_batch` passes `size` to `Batch` (`pol_env/Tribes/py/polybots_env.py:334-339`).
  - `EngineGame.reset` passes `tribes`, `map`, `mode` (`polybots_env.py:359-366`) and sets `seats = 1..len(tribes)`.
  - `PolybotsConfig.validate` allows size 8 or 11-30, maps 1-6, tribes 2-17 (`polybots_env.py:1507-1515`).

## (1) Map size (VERIFIED by running)

| side | result |
|---|---|
| 8 | playing (nano) |
| 10, 31 | `ValueError: board side is neither 11 to 30 nor nano (8)` from the constructor |
| 11, 14, 16, 18, 20, 30 | playing |

Map size is a `Batch` constructor argument, not a `reset` argument. A league that mixes sizes needs one `Batch` per size.

Action table size by side (`ef.table_slots`):

| side | 11 | 14 | 16 | 18 | 20 | 30 |
|---|---|---|---|---|---|---|
| slots | 39,784 | 79,084 | 118,624 | 172,140 | 242,896 | 996,396 |

The table grows roughly with side^4 because of the move block ("move T per tile"). Our adapter is fixed at `BOARD_SIZE = 11` (`tools/arena_bot.py:930`) and widens to `LARGE_MAX_LEGAL = 4096` on bigger boards (`arena_bot.py:933,854`).

Map presets (`reset(map=)`): 1 to 6 play; 0, 7 and 8 are refused. The names come from `MAP_PRESETS` (`polybots_env.py:94`): 1 drylands, 2 lakes, 3 continents, 4 archipelago, 5 water_world, 6 pangea.

Modes (`reset(mode=)`): 1 to 4 play; 0 and 5 to 7 are refused ("game mode outside scope"). We train on 4 (`MODE_MIGHT`, `polybots_env.py:95`).

## (2) Seats (VERIFIED)

| tribes given | 11x11 | 16x16 |
|---|---|---|
| 1 | refused | refused |
| 2 | playing | playing |
| 3 | playing | playing |
| 4 | playing | playing |
| 5 | refused ("configuration outside the environment's scope") | refused |

- The same tribe twice (`[5,5]`) plays.
- At reset, the `players` view lists only the viewer; met players are added later.

## (3) Tribes (VERIFIED: one reset per tribe, 14x14 seed 7; the special tribes also checked as seat 2 on 16x16, seeds 3 and 50, with the same results)

Ids 0, 1 and 18 are refused. The game-id to name mapping is INFERRED: the ids are alphabetical, and this agrees with `TRIBE_TO_OURS` (`arena_bot.py:184`) together with `TRIBE_RULE_NAMES` (`polybots_env.py:978-980`).

| id | tribe | start unit id | start tech ids | stars | first legal kinds | adapter maps it? |
|---|---|---|---|---|---|---|
| 2 | Ai-Mo | 10 | 0, 22 | 5 | Move, Research, EndTurn, Resign | yes, to our 9 |
| 3 | **Aquarion** | 46 | 0, 45 | 5 | same | **no, shown as Bardur** |
| 4 | Bardur | 2 | 0, 15 | 5 | + Build | yes |
| 5 | **Elyrion** | 2 | 0, 28 | 5 | + Build | **no** |
| 6 | Hoodrick | 9 | 0, 18 | 7 | | yes |
| 7 | Imperius | 2 | 0, 6 | 5 | + Build | yes |
| 8 | Kickoo | 2 | 0, 10 | 5 | + Build | yes |
| 9 | Luxidoor | 2 | 0 | 2 (capital level 3) | no Research | yes |
| 10 | Oumaji | 3 | 0, 1 | 6 | | yes |
| 11 | Quetzali | 5 | 0, 7 | 7 | | yes |
| 12 | Vengir | 11 | 0, 24 | 5 | | yes |
| 13 | Xin-xi | 2 | 0, 20 | 7 | | yes |
| 14 | Yadakk | 2 | 0, 4 | 7 | + Build | yes |
| 15 | Zebasi | 2 | 0, 8 | 5 | + Build | yes |
| 16 | **Polaris** | 22 | 0, 30 | 5 | | **no** |
| 17 | **Cymanti** | 36 | 0, 8 | 5 | + Build | **no** |

- Note on Ai-Mo (INFERRED): its starting unit 10 is MIND_BENDER in `UNIT_TO_OURS` (`arena_bot.py:72`), and its starting tech 22 is PHILOSOPHY in `TECH_TO_OURS` (`arena_bot.py:164-167`). That is surprising, so check it before relying on those names.
- Unknown tribes fall back to Bardur, and `note("tribe_N")` records it (`arena_bot.py:507-511`). In probe3, notes `tribe_3`, `tribe_5`, `tribe_16` and `tribe_17` fired.

## (4) Move kinds (VERIFIED)

`KINDS` has 29 entries:

| group | kinds (id) |
|---|---|
| core | Build 1, Attack 2, Recover 3, HealOthers 4, Train 5, Move 6, Capture 7, Research 8, Destroy 9, Disband 10, CityReward 11, Promote 13, ExamineRuins 14, EndTurn 15, Upgrade 16 |
| special abilities | FreezeArea 17, BreakIce 18, Explode 24, Boost 25, Decompose 26, Swarm 38, ClearTileEffect 39 |
| water | Disembark 36 |
| diplomacy and ending | EndMatch 22, PeaceTreaty 27, PeaceRequestResponse 28, BreakPeace 29, EstablishEmbassy 30, Resign 35 |

There is no separate Embark kind.

Legal-move counts from random play: 12 games, tribes 3/5/16/17 (and 2, 4, 7), maps 2-6, sizes 11-30, 2 to 4 seats. Every game was truncated at 6000 decisions with no winner, so the late game is undersampled.

| kind | legal count | option values seen |
|---|---|---|
| Move | 2.90M | - |
| Build | 714k | 3,5-15,17-30,32-35,37-39,41,46,48-53 |
| Disband | 202k | -1 |
| Train | 184k | 2,3,4,5,8,9,10,11,20-25,28-32,35,36,38,46-50,52-57,59,61 |
| EndTurn | 66k | |
| Resign | 54k | |
| PeaceTreaty | 34k | -1 |
| Destroy | 25k | -1 |
| BreakPeace | 24k | -1 |
| Research | 23k | 1-10,12-24,26,31,32,35,36,38,39,41,42,44,46-50 |
| Decompose | 21k | -1 |
| Recover | 14k | |
| Attack | 12k | |
| PeaceRequestResponse | 11k | 0, 1 |
| ClearTileEffect | 7,090 | 1, 4 |
| BreakIce | 7,045 | 0 |
| EstablishEmbassy | 7.0k | |
| Capture | 3.3k | |
| ExamineRuins | 2.7k | |
| Explode | 1,100 | |
| Swarm | 912 | |
| Upgrade | 712 | **41, 42, 44** (boat upgrades) |
| CityReward | 456 | 1-8 |
| FreezeArea | 344 | |
| HealOthers | 136 | |
| Disembark | 68 | |
| Promote | 9 | |
| **Boost, EndMatch** | **never legal** | |

INFERRED, from these sources:
- `TABLE_SCHEMA`'s unit block "clear flood, clear algae, upgrade to 41, 42, 44" maps ClearTileEffect option 1 to flood and option 4 to algae, and puts Upgrade options on naval units 41, 42 and 44 (43 is the transport ship per `arena_bot.py:58`).
- Embarking is a Move: the unit becomes kind 43 and its `unit_passenger` holds the land kind. Passengers seen were 2, 3, 5, 9, 10, 11 and 38.
- Build 48 is a bridge and 47 a lighthouse, per the comment at `arena_bot.py:57`.
- Boost probably needs a unit or tech the random games never reached.

## (5) Per-tile state (VERIFIED values from random-play views, sampled every 25 decisions)

| plane | values seen | adapter use |
|---|---|---|
| terrain | 1-6 (no 7 wetland or 8 mangrove seen) | 6 ice becomes plain, 7 becomes plain, 8 becomes forest (`arena_bot.py:63-67`) |
| climate | 2,3,4,5,7,16,17, the tribe id of the tile's climate (matches each owner's tribe in the starting-state check) | **not read** (no reference in `arena_bot.py`) |
| resource | 0-3, 5-9 | 7 spores, 8 starfish and 9 aquacrop are unmapped (`arena_bot.py:157-159`) and noted |
| improvement | 1,2,5,6,8,12,13,17-28,32-35,37,39,41,47-51 | unmapped and noted: 23-29 (unless monuments are on), 32-35, 37, 39, 41, 47-49, 51 |
| effects (bitfield) | 0, 2, 8, 16, 10 (=2\|8) | **not read**; bit names cannot be read from the API |
| unit_kind | 2-5, 8-12, 15, 17-36, 38, 39, 42-44, 46-57, 59-61 | 34 kinds unmapped and drawn as warriors (`arena_bot.py:462-468`) |
| unit_effects (bitfield) | 0,1,2,3,8,16,18,24,64,128,129,192 | **not read** |
| unit_passenger | 0,2,3,5,9,10,11,38 | **not read** |
| road / route | 0/1 | road read (`arena_bot.py:401`) |
| ruin_hint, city_wall, city_super_units | present | wall read |

Other output planes exist: `movement` (includes boost, Swift, Bubble, poison), `attack_modifier` (50 when boosted), `defence`, `border_edges`. Our env requests only previews, other_view, progression and city_work (`polybots_env.py:338`).

## Adapter coverage (VERIFIED, `arena_bot.translate`, probe3, 4 games including 3/5/16/17)

Kinds `translate_moves` handles (`arena_bot.py:631-714`): EndTurn, Move, Attack (or CONVERT for unit 10), Disband, HealOthers, BreakPeace, Build (road 3, burn forest 11, harvests 7/9/15, buildings), Destroy, Capture, Train (only `UNIT_TO_OURS` ids), Research (only `TECH_TO_OURS` ids), Recover, Promote, ExamineRuins, CityReward. Everything else is dropped by `skip(kind)` (`arena_bot.py:714`).

Dropped in probe3, as unmapped / total legal:

| kind | dropped / total |
|---|---|
| Upgrade | 1954/1954 |
| PeaceTreaty | 804/804 |
| PeaceRequestResponse | 212/212 |
| EstablishEmbassy | 334/334 |
| Disembark | 13/13 |
| ClearTileEffect | 502/502 |
| BreakIce | 96/96 |
| Swarm | 125/125 |
| Decompose | 1320/1320 |
| Explode | 77/77 |
| FreezeArea | 2/2 |
| Resign | 1200/1200 (on purpose, `NEVER` at `:192`) |
| Build | 14417/26715 (54%) |
| Train | 2895/4372 (66%) |
| Research | 167/1225 |

Id tables (`arena_bot.py`):

| table | maps | leaves out |
|---|---|---|
| `UNIT_TO_OURS` (:72) | 2,3,4,5,8,9,10,11,12,37,38 | naval 41-45, scout 1, and every special-tribe unit (15, 17-36, 39, 46-61 seen) |
| `TECH_TO_OURS` (:164) | 1-10, 12-24, 38 | 25, 26, 44, and the special techs (28, 30-32, 35, 36, 39, 41, 42, 45-50 seen) |
| `RESOURCE_TO_OURS` (:159) | 1-6 | 7, 8, 9 |
| `TRIBE_TO_OURS` (:184) | 12 base tribes | 3, 5, 16, 17 |

Multiplayer limits in the adapter (VERIFIED from the code):
- "Our tribe is always 0 and the opponent 1" (`arena_bot.py:367`); `side()` puts every non-viewer into side 1 (`:383-384`).
- BreakPeace is hardcoded "toward tribe 1" (`:652-654`).
- The peace flag is any-of the other players (`:513`).

## INFERRED summary for the build

- The engine already supports every axis the new model needs: sizes 11-30, 2-4 seats, all 16 tribes, all 6 maps, and the full kind set except Boost and EndMatch, which random play never produced.
- The limits are in our adapter: 4 tribes, about 34 unit kinds and 3 resources are missing; 11 move kinds are dropped; climate and effects are not read; it assumes 2 sides and an 11x11 catalog.
- The engine also limits one `Batch` to a single board size, and `other_views` returns only one opponent.
