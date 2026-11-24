# PolyBot Arena: our combat checkpoints on the real rules

[PolyBot Arena](https://github.com/polybots-dev/polybots-arena) is a rated leaderboard for bots of *The Battle
of Polytopia*. Its server runs every game on the real rules (polybots-engine, rules version 124, game build
2.18.0.16751) and sends each bot its own seat's view over a WebSocket; the bot answers with an index into the
legal moves. No game files are needed on our side. It is the only way at the moment to measure a PolyAI checkpoint
on the real rules, against other people's bots.

`tools/arena_bot.py` is the adapter. It turns each arena turn into the observation and legal-action list our
Tribes engine would give the policy, encodes them with the env wrapper's own code (the path
`combat_selfplay.OpponentView` already uses), and plays the highest-logit action among the arena moves it can
express. **Expect poor transfer at first**: the rules, the observation and the actions all differ (below). The
point is to learn how far off we are.

To train on these rules rather than only play on them, see [polybots-engine.md](polybots-engine.md): the same
translation drives PPO on polybots-engine directly.

Arena results are **diagnostics**, not canonical results (CLAUDE.md rule 2): they are not our validation pool,
the opponents change, and the conditions are drawn by the arena.

## Running it

1. Register the bot in the PolyBots Discord: `/arena register name: <bot-name>`. The arena's Discord bot replies
   privately with a token. Keep it out of every file, commit and log.
2. Install the client (Python 3.11+): `pip install git+https://github.com/polybots-dev/polybots-arena`
   (into the repo's `.venv`).
3. Build the engine once (`.venv/bin/python local/playground.py build`, with JDK 11 on `PATH`). The bot starts the
   JVM at start-up for the wrapper's catalog and settings; it does not use it during games.
4. Run, with both checkpoint files side by side:

```bash
export POLYBOTS_ARENA_TOKEN=...   # paste it in the shell only
.venv/bin/python tools/arena_bot.py --model-path runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model \
    --version league4m-a1 --record arena_turns/
```

- `--sizes 11` and `--maps 1` (dryland) are the defaults: all our combat training maps are 11x11 Drylands, and the
  adapter refuses any other size. `--maps 1 2 6` adds lakes and pangea. The tribe rule cannot narrow tribes
  (only `mirror` or `random`), so every tribe can come up.
- `--version` is the label on the arena table. What a version accepts is fixed once it has played, and a new
  label starts a fresh rating: change it whenever the checkpoint, the adapter or the accepted conditions change.
- `--record DIR` saves every turn (all arrays, the names, our choice) as `.npz`; `arena_bot.load_turn` reads them
  back. Use it for the first games, to check the id tables (below) and as test data.
- `--heuristic-only` plays the fallback heuristic with no checkpoint (a baseline for the table).
- The bot prints a per-game summary when it stops: policy moves, heuristic moves, deferred village captures, the
  arena moves it could not express by kind, and the ids it did not recognise (`unit_N`, `tech_N`, `tribe_N`...).
- Stop with Ctrl-C between matches. A bot gone for over 60 seconds forfeits its game.
- Thinking time: about 5 ms per move on a Mac CPU and 1.4 s start-up, far inside the 10-minute bank.

## How a turn is translated

| Arena | Our engine |
|---|---|
| tile `y * size + x`; planes `[plane, tile]` | board arrays `[x][y]`; action tiles `x * size + y` |
| `explored == 0` | terrain FOG (7); nothing else shown |
| terrain 1 water, 2 ocean, 3 field, 4 mountain, 5 forest | shallow, deep, plain, mountain, forest |
| terrain 6 ice, 7 wetland, 8 mangrove | plain, plain, forest (we have none of them) |
| improvement 1 (city) whose tile is ruled by itself, owner > 0 | CITY terrain + a city record (level, capital, walls, population for our own cities, production = level + 1 if capital) |
| improvement 1 otherwise (unowned, or inside someone's borders) | VILLAGE terrain |
| improvement 2 (ruin) | RUINS resource |
| farm, windmill, port, lumber hut, sawmill, temples, mine, forge, market | building channels (the market stands in for our Customs House) |
| resource 1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit | ANIMAL, CROPS, FISH, WHALES, ORE, FRUIT |
| `ruling_city` of owned tiles | `cityID` territory plane |
| `unit_*` planes | unit records: type, owner, health (both games show 10 for a full warrior), veteran, kills, moved/attacked status, home city (our own units) |
| `scalars`: viewer, turn, stars | we are tribe 0, the other seat tribe 1; stars; tick = turns we have ended |
| `tech` | researched flags |
| `players` | tribe type (the four special tribes become Bardur), score, peace |

| Arena move | Our action |
|---|---|
| EndTurn | END_TURN |
| Move / Attack | MOVE / ATTACK (units are identified by their tile) |
| Capture | CAPTURE, CITY or VILLAGE |
| Train (unit we have) | SPAWN |
| Research (tech we have) | RESEARCH_TECH |
| Recover, Promote, ExamineRuins | RECOVER, MAKE_VETERAN, EXAMINE |
| CityReward | LEVEL_UP (option id -> reward, polybots-engine src/menu.rs) |
| Build of hunting (9), harvest fruit (15), fishing (7) | RESOURCE_GATHERING (animal, fruit, fish) |
| Build of a building we have (farm, mine, lumber hut, ...) | BUILD |
| everything else (Build of monuments, roads, bridges, forest actions, tribe improvements; Disband, Destroy, Upgrade, Disembark, peace and embassy moves, tribe abilities, Resign, EndMatch) | not offered to the policy |

The env's own action filter then applies as in training (for example, with fewer than 2 cities a village capture
is held back from the policy and played when it ends its turn; the bot does the same). If a turn cannot be encoded,
a heuristic plays it: capture, else an attack the preview says kills without losing the attacker, else end turn.
The heuristic also answers what the policy is never asked: it declines a peace request (the arena offers only
the two answers then) and confirms EndMatch when a game is over. The bot never resigns, and ends any turn that
reaches 200 of our moves.

## Ids

The game's numeric ids for terrain, unit kinds, techs, resources and improvements are the `idx` fields of the
game's rule data for rules version 28 (`GameLogicData28`, the asset polybots-engine reads for build 2.18). Neither
the arena nor polybots-engine publishes it; the tables in `tools/arena_bot.py` are read from the copy bundled with
[Kenzim/polytopia-sim](https://github.com/Kenzim/polytopia-sim) (`data/rules/v28.json`, commit `a272e23`), and are
**confirmed** three ways:

- every constant polybots-engine's source names agrees (city 1, ruin 2, road 3, ice bank 34, fungi 37,
  lighthouse 47, bridge 48; warrior 2, giant 12, dagger 37, cloak 38, pirate 40, transport ship 43, juggernaut 45;
  whale 4, starfish 8);
- 215 arena games the bot recorded (22,954 turns, all 16 tribes): every game's first turn shows exactly the
  tribe's starting techs and starting unit from the rule data; Train prices match the units (warrior 2, rider,
  archer and defender 3, swordsman and mind bender 5); and every harvest Build sits on its resource (harvest
  fruit on fruit, farm on crop, fishing on fish, hunting on game);
- the human games parsed from Kenzim/polytopia-matches (rules versions 120-124) agree on techs and resources.

| Table | Ids we map |
|---|---|
| terrain | 1 water, 2 ocean, 3 field, 4 mountain, 5 forest, 6 ice, 7 wetland, 8 mangrove |
| units | 2 warrior, 3 rider, 4 knight, 5 defender, 8 catapult, 9 archer, 10 mind bender, 11 swordsman, 12 giant, 37 dagger, 38 cloak |
| techs | 1 riding, 2 free spirit, 3 chivalry, 4 roads, 5 trade, 6 organization, 7 shields (Strategy), 8 farming, 9 construction, 10 fishing, 12 aquatism, 13 sailing, 14 navigation, 15 hunting, 16 forestry, 17 mathematics, 18 archery, 19 spiritualism, 20 climbing, 21 meditation, 22 philosophy, 23 mining, 24 smithery, 38 diplomacy (0 is "basic", which every tribe has) |
| resources | 1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit |
| improvements | 1 city, 2 ruin, 5 farm, 6 windmill, 7 fishing, 8 port, 9 hunting, 12 lumber hut, 13 sawmill, 15 harvest fruit, 17 temple, 18 forest temple, 19 water temple, 20 mountain temple, 21 mine, 22 forge, 50 market |
| tribes | 2-17 (arena README; the rule data agrees) |

`tools/tests/test_arena_bot.py` pins these tables, and checks them against `v28.json` when a polytopia-sim clone
is present at `/Users/devin/repos/human-games/polytopia-sim`.

City rewards are not in the rule data; their ids come from polybots-engine's `src/menu.rs`, which offers the
pairs [3 workshop, 4 explorer], [1 city wall, 7 resources], [8 population growth, 5 border growth] and [2 park,
6 super unit] at city levels 2, 3, 4 and 5+, with the city in the move's target (source -1). The earlier adapter read
the city from the source, so it never offered a city reward on the real engine, and guessed the level-4 pair the
wrong way round. Monuments (23-29) are left unmapped: the rule data does
not say which monument is which of ours.

The first arena version (`arena_adapter_v1`, label `league4m-a1`) used assumed tables that were wrong for techs
(off by one from id 7) and resources: its policy saw the wrong techs (Bardur's hunting read as forestry),
researched the wrong ones, and was never offered a fruit harvest. Its games do not measure the checkpoint.
`arena_adapter_v2` (the ids from `v28.json`) still never offered a city reward; `arena_adapter_v3` (2026-11-23)
offers them with the engine's option ids and shows walls on rivals' cities (engine_fast 0.2.0's `city_wall`).

## Gap list: how far our engine is from the real game

Our checkpoints were trained on the Tribes engine under `POLYVISION_RULES=polytopia_2_15`, which already brings
the 2020 Tribes rules close to Polytopia 2.15 ([rules-parity.md](rules-parity.md)). The arena plays build 2.18,
whose rules equal 2.15 (2.16-2.18 have no balance changes). What is left:

### Conditions we never trained on

| Gap | Arena | Our training | Effect |
|---|---|---|---|
| Board size | 11, 14, 16, 18, 20, 30 | 11 only (the network's input is 11x11) | only 11x11 accepted; the 11x11 table only |
| Map type | 6 types | Drylands only | dryland accepted by default; water maps need naval play we lack |
| Map generator | the game's own | Tribes `GenerateLevelCli` | different city spacing, terrain mix, village counts |
| Tribes | 16, drawn by the arena | us Bardur, opponent Imperius, Xin-xi or Oumaji (seat swap: we play those too) | 12 of 16 tribes exist in our engine; Aquarion, Elyrion, Polaris and Cymanti do not (their terrain, units and abilities are unknown to the policy). In the first 215 arena games we were given one of them in 60 (28%), Aquarion alone in 27 |
| Starting stars and capitals | per tribe (2.14.0) | per tribe under 2.15 rules | matches for the tribes we have |
| Game length | to a capital capture or the move limit (3,000 moves at 11x11) | 20 turns, then a timeout | the policy's turn scalars saturate after turn 20; it never learned a long game |
| Opponents | other people's bots | SimpleAgent and our own league | new play styles |
| Seat | either | either (seat-swap league) | fine |
| Win condition | capture the capital | CAPITALS mode | matches |

### Observation gaps

- Fog: both games show explored tiles in full and hide unexplored ones, so the fog matches. Fog memory is not
  rebuilt; fog-memory checkpoints are refused.
- Monuments, bridges and the special tribes' improvements (atolls, mycelium, sanctuaries, ice banks...) are not
  mapped; the other buildings fill our building channels.
- Enemy stars, techs and city population are not in the arena view; they are zero, as when our engine fogs them.
- City production is estimated (level, +1 for the capital); workshops and markets are not counted. The arena's
  `turn.income` is not used.
- Unit effects (poisoned, boosted, frozen, invisible), passengers on boats, roads' `route`, climate, lighthouses,
  tasks and diplomacy beyond peace are dropped.
- Units we lack (Raft, Scout, Rammer, Bomber, Juggernaut, Polytaur, Pirate, the special tribes' units) are drawn
  as warriors. Health is shown on the game's 10-per-warrior scale, which our engine uses too.

### Actions we lack

- Builds of monuments, roads, bridges, forest actions and tribe-special improvements. Harvests and the buildings
  we have (farms, mines, lumber huts, sawmills, windmills, forges, ports, temples, markets) are offered.
- Units we lack cannot be trained: all naval units and tribe specials. Disembark and Upgrade are not offered, so
  a unit that embarks (a Move onto a port or water, which we do offer) is shown as a warrior and cannot land.
- Disband, Destroy, Clear / Burn / Grow Forest (Build moves on the arena, ids unknown), HealOthers (mind
  bender), Peace Treaty, Embassy, Break Peace, tribe abilities (Freeze Area, Break Ice, Explode, Boost, Swarm,
  Decompose, Clear Tile Effect).
- Techs we lack (Free Diving, Ramming, Spearing, Strategy's peace treaty, tribe-specific techs) cannot be
  researched; Diplomacy is not offered.

### Rule differences still in our engine (from [rules-parity.md](rules-parity.md))

- Naval rework (2.8): our Boat/Ship/Battleship and Sailing/Whaling tree vs. the real Raft/Scout/Rammer/Bomber
  and Fishing/Sailing/Ramming/Navigation (C4, T2, E9, E10). The largest remaining gap, and the reason water maps
  are not accepted.
- Knight has 15 HP in our engine, 10 in the game (C1); Swordsmen can fortify in ours (C2); the mountain defence
  bonus needs Meditation in ours, Climbing in the game (C3). These change combat forecasts the policy learned.
- Push direction on forced spawns (C7), explorer movement (R4), ruin rewards on water (R2), lighthouses (R5).
- Economy differences that matter less in combat: lumber huts, clear forest, literacy, roads, markets (E1-E13).

### Expected size of the gap

The policy learned to beat SimpleAgent on 11x11 Drylands in 20 turns, as Bardur or one of three classic tribes.
On the arena the closest condition is 11x11 dryland between two of our 12 tribes; there the translation is fairly
complete for land combat (units, cities, villages, captures, attacks, training, research), and we would expect
it to play legal, aggressive openings and weaken as the game runs past turn 20 or meets the special tribes,
naval units or a stronger opponent. Measuring how much weaker is the point of the first games.

## Tests

`tools/tests/test_arena_bot.py` builds 11x11 arena turns by hand and checks the board orientation, fog, cities,
villages inside borders, territory, units, tech, every move mapping, the heuristic, turn counting, the deferred
village capture, recording and the CLI. With `POLYVISION_RUN_JAVA_TESTS=1` it also encodes a translated turn
through the real wrapper, and checks on 25 of the env's own states that the bot's encoding path gives exactly
the env's observation, legal ids and features. Nothing connects to the arena.
