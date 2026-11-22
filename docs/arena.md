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
| CityReward | LEVEL_UP (the reward told apart by the pair offered) |
| Build costing at most 2 stars on fruit, game or fish | RESOURCE_GATHERING |
| everything else (Build of farms, mines, ports, temples...; Disband, Destroy, Upgrade, Disembark, peace and embassy moves, tribe abilities, Resign, EndMatch) | not offered to the policy |

The env's own action filter then applies as in training (for example, with fewer than 2 cities a village capture
is held back from the policy and played when it ends its turn; the bot does the same). If a turn cannot be encoded,
a heuristic plays it: capture, else an attack the preview says kills without losing the attacker, else end turn.
The bot never resigns, and ends any turn that reaches 200 of our moves.

## Ids: confirmed and assumed

The game's numeric ids for unit kinds, techs, resources, improvements and city rewards come from the game's rule
data, which neither the arena nor polybots-engine publishes. The ids that polybots-engine's source names as
constants are **confirmed**; the rest are **assumed** from the game's enum order:

| Table | Confirmed | Assumed |
|---|---|---|
| terrain | all 8 | - |
| units | 2 warrior, 12 giant, 37 dagger, 38 cloak | 3 rider, 4 knight, 5 defender, 8 catapult, 9 archer, 10 mind bender, 11 swordsman |
| improvements | 1 city, 2 ruin | - (no others are used) |
| resources | 4 whale/fish | 1 game, 2 fruit, 3 crop, 6 metal |
| techs | none | all (`TECH_TO_OURS`) |
| city rewards | 1 city wall, 2 park, 6 super unit | the other five, from the pair a city is offered |
| tribes | 2-17 (arena README) | - |

**Check them on the first recorded games** (`--record`): the starting unit of most tribes is a warrior (2);
Oumaji's is a rider; each tribe's starting tech shows in `turn.tech` on turn 0 (Bardur hunting, Imperius
organization, Xin-xi climbing, Oumaji riding); a Train move's `price` gives the unit (warrior 2, rider, defender
and archer 3, swordsman and mind bender 5, catapult and knight 8, giant 10 or more); tier-1 Research moves cost
5 with one city. A wrong unit id makes the policy misread units; a wrong tech id makes it research the wrong tech.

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
| Tribes | 16, drawn by the arena | us Bardur, opponent Imperius, Xin-xi or Oumaji (seat swap: we play those too) | 12 of 16 tribes exist in our engine; Aquarion, Elyrion, Polaris and Cymanti do not (their terrain, units and abilities are unknown to the policy) |
| Starting stars and capitals | per tribe (2.14.0) | per tribe under 2.15 rules | matches for the tribes we have |
| Game length | to a capital capture or the move limit (3,000 moves at 11x11) | 20 turns, then a timeout | the policy's turn scalars saturate after turn 20; it never learned a long game |
| Opponents | other people's bots | SimpleAgent and our own league | new play styles |
| Seat | either | either (seat-swap league) | fine |
| Win condition | capture the capital | CAPITALS mode | matches |

### Observation gaps

- Fog: both games show explored tiles in full and hide unexplored ones, so the fog matches. Fog memory is not
  rebuilt; fog-memory checkpoints are refused.
- Buildings other than cities and ruins are not mapped: the 19 building channels stay empty (our own farms,
  mines, temples and monuments are invisible to the policy).
- Enemy stars, techs and city population are not in the arena view; they are zero, as when our engine fogs them.
- City production is estimated (level, +1 for the capital); workshops and markets are not counted. The arena's
  `turn.income` is not used.
- Unit effects (poisoned, boosted, frozen, invisible), passengers on boats, roads' `route`, climate, lighthouses,
  tasks and diplomacy beyond peace are dropped.
- Units we lack (Raft, Scout, Rammer, Bomber, Juggernaut, Polytaur, Pirate, the special tribes' units) are drawn
  as warriors. Health is shown on the game's 10-per-warrior scale, which our engine uses too.

### Actions we lack

- Every Build except harvesting: farms, mines, lumber huts, sawmills, windmills, forges, ports, temples, monuments,
  roads, bridges, markets. Our combat policy never builds much, but the economy behind its army is thinner.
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
