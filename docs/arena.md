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

Arena results are **diagnostics**, not canonical results (CLAUDE.md rule 2): they are not our validation pool,
the opponents change, and the conditions are drawn by the arena.

## Running it

1. Register the bot in the PolyBots Discord: `/arena register name: <bot-name>`. The arena's Discord bot replies
   privately with a token. Keep it out of every file, commit and log.
2. Install the client (Python 3.11+), version 0.3.0 or later (protocol 3; the arena refuses older clients):
   `.venv/bin/pip install -U git+https://github.com/polybots-dev/polybots-arena`.
3. Build the engine once (`.venv/bin/python local/playground.py build`, with JDK 11 on `PATH`). The bot starts the
   JVM at start-up for the wrapper's catalog and settings; it does not use it during games.
4. Run, with both checkpoint files side by side:

```bash
export POLYBOTS_ARENA_TOKEN=...   # paste it in the shell only
.venv/bin/python tools/arena_bot.py --model-path runs/riders8m/riders_final_4m.cleanrl_model \
    --version riders8m-open1 --record arena_turns_riders8m-open1/
```

- The defaults put the bot on the **open table** ("Free tribe choice, any board size, any map type"): it
  accepts the `open` tribe rule, every board size (11, 14, 16, 18, 20, 30) and every map type (1-6). The arena
  lists a version on a table only if it accepts everything the table covers, so narrowing `--sizes` or `--maps`
  takes it off that table. `--tribe-rules open mirror random` also enters the drawn-tribe tables.
- Under the open rule the bot picks Bardur (`pick_tribe`, next section).

- The adapter follows the checkpoint's `.action_interface.json`, as `tools/evaluate_combat.py` does (next
  section). Both interfaces in use work: the 4M league checkpoint and Kevin's riders 8M one.

- `--version` is the label on the arena table. What a version accepts is fixed once it has played, and a new
  label starts a fresh rating: change it whenever the checkpoint, the adapter or the accepted conditions change.
- `--record DIR` saves every turn (all arrays, the names, our choice) as `.npz`; `arena_bot.load_turn` reads them
  back. Use it for the first games, to check the id tables (below) and as test data.
- `--heuristic-only` plays the fallback heuristic with no checkpoint (a baseline for the table).
- The bot prints a per-game summary when it stops: policy moves, heuristic moves, deferred village captures, the
  arena moves it could not express by kind, and the ids it did not recognise (`unit_N`, `tech_N`, `tribe_N`...).
- Stop with Ctrl-C between matches. A bot gone for over 60 seconds forfeits its game.
- Thinking time (Mac CPU, local engine_fast games): 5-8 ms per move at 11x11, 10-20 ms at 14-20, 28-42 ms at 30x30,
  slowest single move 0.5 s; start-up 1.4 s, plus about 1 s the first time each larger size comes up. The clock
  gives 10 minutes plus 0.5 s per move, so the bank grows. Below 90 s left in a game the heuristic plays every
  move (about 1 ms), so the bot cannot lose on time. A turn ends after 200 of our moves at 11x11, scaled by the
  board's area (1,487 at 30x30).

## The open table: tribe, board sizes, map types

**Tribe.** Under the open rule each bot picks its tribe for a match (`choose(pick)`, 30 s, not on the clock) and
plays it in both games, once in each seat. `pick_tribe` takes the first offered of Bardur, Imperius, Xin-xi,
Oumaji (`TRIBE_PREFERENCE`). Bardur is the learner's tribe in every training game; the seat-swap league added the
other three as the second seat. In the riders 8M checkpoint's head-to-heads, Bardur won more often than the
other three in every comparison but one: against the 12M league model the win rates were Imperius 71%, Xin-xi
66%, Bardur 65%, Oumaji 35%; against the riders sweep runs, Bardur about 36%, Imperius about 25%, Xin-xi about
20%, Oumaji about 16%. Bardur always moved first in those games, which helps it, so this is a choice and not a
measurement. The four special tribes are never picked: our engine does not have them.

**Board sizes above 11.** The riders network (`spatial_resnet_composed`) can run on any board: its weights are
3x3 convolutions pooled to one embedding, an embedding per action type, and per-tile features read from the
convolution grid at an action's tiles. No layer depends on the board size. Only three things in
`SpatialResNetAgent` assume 11x11: the reshape of the spatial planes, the tile a normalised coordinate falls on,
and the action-type table of the catalog. `SizedPolicy` redoes those three for n; on 11x11 it gives the agent's
own logits (tested). Our wrapper is size-general too: for each board size the bot builds one more wrapper, reset
on a plain n x n level with the checkpoint's settings, and checks that it differs from the checkpoint's interface
only in geometry. The scalars stay 161; the spatial planes grow to 59 x n x n. On a large board the bot can own
more than the 9 cities our observation has slots for: the capital, then the highest-level cities stay visible
(ties: nearest the capital), and the actions of the others are not offered. A turn with more than 4,096 legal
moves is played by the heuristic. Other architectures play only 11x11, and the heuristic plays every larger
board.

**How weak it is there.** The checkpoint never saw a board above 11x11, a game past turn 20, water to cross, or
an opponent other than SimpleAgent and our own league. Expect it to be weak on large boards and much weaker on
water maps. What we measured locally (engine_fast 0.2.0, against the scripted rush bot of
`pol_env/Tribes/py/polybots_env.py`, which itself never beat even our heuristic-only bot; diagnostics):
| Board | Dryland | Continents | Water world | Mean ms per move | Most thinking in one game |
|---|---|---|---|---|---|
| 11 | 2 wins | 1 win, 1 draw | 1 win, 1 draw | 5-8 | 22 s |
| 14 | 2 wins | 2 draws | 2 draws | 12-15 | 54 s |
| 16 | 2 wins | 2 draws | 1 win, 1 draw | 12-23 | 79 s |
| 18 | 2 wins | 1 win, 1 draw | 1 win, 1 draw | 13-19 | 104 s |
| 20 | 2 wins | 1 win, 1 draw | 2 draws | 14-22 | 105 s |
| 30 | 2 wins | 2 draws | 2 draws | 19-38 | 326 s |

Two full games per cell (one in each seat, to the arena's move limit, Bardur against Imperius or Xin-xi): 18 wins,
18 draws, no losses in 36. The heuristic-only bot drew all 36 of the same games. On dryland the network wins at
every size, up to 113 turns at 30x30. On water it mostly cannot reach the enemy. A separate run of one game per
size and map type (36 games, all six types, opponents including the special tribes, cut at 1,500 moves) had no
encoding error, and the heuristic played no move except the last EndMatch. The rush bot is a weak opponent, and
the open table's leaders are far stronger, so these numbers only show that the bot plays sensibly on every board.
They are not a strength estimate. Expect few wins outside 11x11 dryland.

**Map types and water.** Our engine has no 2.8 naval rules: the arena's boats are shown as warriors, and
Disembark and Upgrade are never offered, so a unit that embarks stays at sea. On continents, archipelago and
water world the bot mostly cannot reach the enemy and plays out the move limit (a draw). It never stalls: every
turn offers EndTurn, a turn that cannot be encoded is played by the heuristic, and the turn cap ends a loop.

## Checkpoint interfaces

The wrapper is built with the checkpoint's own settings, read from its environment version, and must then give
exactly the checkpoint's observation size, action catalog and feature layout (`validate_checkpoint_compatibility`),
or the bot refuses to start.

| | 4M league (`combat_pcritic_t1_league_swap_4m`) | riders 8M (`riders_final_4m`, Kevin) |
|---|---|---|
| observation | 6,695 | 7,300: + unit status planes (`+unit_status_v1`, PR #32): HP fraction, HP / 40, veteran, can move, can attack |
| legal-action features | 47 | 51: + attack outcome (`+attack_outcome_v1`): damage, retaliation, kills, attacker dies |
| actions | 93,454 | 108,881: + the extra families of PR #34 (`build_road`, `disband`, `burn_forest`, `destroy`, `make_veteran`, `heal_others`, `convert`, `declare_war`, `send_stars`) |
| wrapper rules | all on (village capture freeze, forced village moves, ...) | all off, which is how the real game plays |

**Unit status.** HP and veteran come from the arena's unit planes, and max HP from its `max_health` output (the
rule data's health, +5 for a veteran, if absent). Can-move and can-attack follow from the moved and attacked
planes, as our engine's turn status does.

**Attack outcome.** Our engine writes the damage the attack deals and the retaliation, uncapped, with no
retaliation after a kill. The arena's preview gives the same two numbers, except that it hides one when it kills
(the target, or the attacker by retaliation). Then the adapter computes it with a port of polybots-engine's
`battle` formula (`combat.rs`), using the rule data's attack and defence and the arena's `defence` output. On the
recorded games, the port reproduced every number the previews do show: 1,575 of 1,575 damages and 968 of 968
retaliations. It also put every kill at or above the target's health.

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
| Move / Attack | MOVE / ATTACK (units are identified by their tile; the preview gives the attack outcome) |
| Attack by a mind bender | CONVERT (the real game's mind bender converts; our engine never offers it ATTACK) |
| Capture | CAPTURE, CITY or VILLAGE |
| Train (unit we have) | SPAWN |
| Research (tech we have) | RESEARCH_TECH |
| Recover, Promote, ExamineRuins | RECOVER, MAKE_VETERAN, EXAMINE |
| CityReward (the city tile is the move's target) | LEVEL_UP, by option id (polybots-engine `src/menu.rs`) |
| Build of hunting (9), harvest fruit (15), fishing (7) | RESOURCE_GATHERING (animal, fruit, fish) |
| Build of a building we have (farm, mine, lumber hut, ...) | BUILD |
| Build of road (3), burn forest (11) | BUILD_ROAD, BURN_FOREST (burn forest by the city that rules the tile) |
| Destroy, Disband, HealOthers | DESTROY, DISBAND, HEAL_OTHERS |
| BreakPeace | BREAK_PEACE (our 2.15-rules diplomacy action) |
| everything else (Build of monuments, bridges, clear / grow forest, tribe improvements; Upgrade, Disembark, peace treaty and embassy moves, tribe abilities, Resign, EndMatch) | not offered to the policy |

An action reaches the policy only if the checkpoint's catalog has it: for the 4M, BUILD_ROAD, BURN_FOREST,
DESTROY, DISBAND, HEAL_OTHERS and CONVERT are dropped by the wrapper's mask, as in its training. Two of the
riders' families have no move in the real game: DECLARE_WAR (our engine's 2020 allegiance war) and SEND_STARS.
The arena never offers them.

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

City rewards are not in the rule data. polybots-engine's `src/menu.rs` offers the pairs [3 workshop, 4 explorer],
[1 city wall, 7 resources], [8 population growth, 5 border growth] and [2 park, 6 super unit] at city levels 2,
3, 4 and 5+, with the city tile in the move's target (source -1). Adapters before v3 read the source, so no city
reward was ever offered to the policy (a turn with only a pending reward fell to the heuristic), and their
pair guess had the level-4 pair reversed. Monuments (23-29) are left unmapped: the rule data does
not say which monument is which of ours.

The first arena version (`arena_adapter_v1`, label `league4m-a1`) used assumed tables that were wrong for techs
(off by one from id 7) and resources: its policy saw the wrong techs (Bardur's hunting read as forestry),
researched the wrong ones, and was never offered a fruit harvest. Its games do not measure the checkpoint.

## Gap list: how far our engine is from the real game

Our checkpoints were trained on the Tribes engine under `POLYVISION_RULES=polytopia_2_15`, which already brings
the 2020 Tribes rules close to Polytopia 2.15 ([rules-parity.md](rules-parity.md)). The arena plays build 2.18,
whose rules equal 2.15 (2.16-2.18 have no balance changes). What is left:

### Conditions we never trained on

| Gap | Arena | Our training | Effect |
|---|---|---|---|
| Board size | 11, 14, 16, 18, 20, 30 | 11 only | all accepted; larger boards run the same network on the larger grid (`SizedPolicy`), untrained there |
| Map type | 6 types | Drylands only | all accepted; water maps need naval play we lack (mostly draws) |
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
- The attack outcome ignores the boost (+0.5 attack) and tentacle effects when it has to compute a hidden number.
- Unit effects (poisoned, boosted, frozen, invisible), passengers on boats, roads' `route`, climate, lighthouses,
  tasks and diplomacy beyond peace are dropped.
- Units we lack (Raft, Scout, Rammer, Bomber, Juggernaut, Polytaur, Pirate, the special tribes' units) are drawn
  as warriors. Health is shown on the game's 10-per-warrior scale, which our engine uses too.

### Actions we lack

- Builds of monuments, bridges, clear / grow forest and tribe-special improvements. Harvests, roads, burn forest
  and the buildings we have (farms, mines, lumber huts, sawmills, windmills, forges, ports, temples, markets) are
  offered.
- Units we lack cannot be trained: all naval units and tribe specials. Disembark and Upgrade are not offered, so
  a unit that embarks (a Move onto a port or water, which we do offer) is shown as a warrior and cannot land.
- Clear and Grow Forest (improvements 10 and 14; our engine has them, but no checkpoint's catalog offers them),
  Peace Treaty, Embassy, tribe abilities (Freeze Area, Break Ice, Explode, Boost, Swarm, Decompose, Clear Tile
  Effect). Disband, Destroy, Burn Forest, roads, HealOthers, Convert and Break Peace are offered to checkpoints
  that have them (riders 8M).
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
through the real wrapper, and checks that the bot's encoding path gives exactly the env's observation, legal ids
and features on the env's own states: 25 states with the default interface, and 150 with the riders 8M
interface (built from `tools/tests/data/riders8m_action_interface.json`, which needs no weights). Real
recorded previews pin the attack outcome and the battle port. For the open table it also checks the tribe pick,
the low-time fallback, the city cap, `SizedPolicy` against the agent on 11x11, encoding and playing 14x14 and
30x30 turns, and (offline, against the installed polybots_arena) that main's hello passes the server's own
parser with every size, map type and the open rule, and that a pick is answered with Bardur. Nothing connects
to the arena.
