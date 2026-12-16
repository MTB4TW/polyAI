# Human games as a supervised dataset for the combat policy

Status, 22 November 2026: the format is known and a parser is built (`tools/human_games/`). Of 12,567 human games,
12,194 parse to their last byte. Turning them into (observation, action) pairs for our policy is not started; the
plan and what blocks it are at the end. Every number on this page is a count over the data. None is an evaluation
result.

## The source

- **Data:** [Kenzim/polytopia-matches](https://github.com/Kenzim/polytopia-matches), commit `51460a6`
  (22 Nov 2026). Owner: GitHub user `Kenzim` ("Kenzi"). It holds 12,567 finished games under
  `games/<2 chars>/<id>/` (`init.bin`, `cur.bin`, `meta.json`). Size: 340 MB of `.bin` files, 524 MB checked out,
  87 MB packed `.git` (GitHub reports 70 MB). `lists/dead_ids.tsv` lists 1,806 ids that the server no longer had.
  `lists/game_info.tsv` covers only 1,929 of the games. The start dates there run from 2025-07-18 to 2026-11-21.
- **Decoder:** the `polyai-human` crate is in [Kenzim/polytopia-ai](https://github.com/Kenzim/polytopia-ai)
  (`crates/polyai-human`), by the same owner. `Cargo.toml` declares it `AGPL-3.0-only`, but the repo has no
  LICENSE file. It does no decoding of its own: it calls `SaveFile::parse_server` from
  [Kenzim/polytopia-sim](https://github.com/Kenzim/polytopia-sim) (`src/engine/load.rs`, `src/engine/replay.rs`).
  polytopia-sim is a Rust rules engine for Polytopia licensed `MIT OR Apache-2.0`. Our parser is a Python port of
  those two files (polytopia-sim commit `a272e23`). No AGPL code was copied.
- Local clones: `/Users/devin/repos/human-games/{polytopia-matches,polytopia-ai,polytopia-sim}`, outside the repo.
  `.git/info/exclude` lists `polytopia-matches/`, `human-games/` and `local/human_games/`. Parser outputs go to
  `local/human_games/` in the main checkout.

### Licence and terms: read before using the data for anything shared

- polytopia-matches has **no licence**. By default that means all rights are reserved, and nobody has been granted
  permission to reuse it.
- The README says the games were "fetched read-only from the game server". polytopia-ai's `docs/human-data.md`
  says how: the game's REST API with a logged-in client's token, at a modest request rate. The approval it cites
  is the repo owner's own decision, not Midjiwan's. I have not checked Midjiwan's terms of service. Automated
  fetching with a client token is the kind of access such terms often forbid. **That is a real risk:** the data
  should not leave Devin's machine until someone has read the terms.
- The blobs contain **player names and account ids** (two strings per seat). The parser reads past them and never
  stores them. Nothing it writes holds them.
- So: keep the data and everything derived from it local. Commit no game files, per-game outputs, shards or
  models trained on the data, and don't upload any of it to W&B, until the terms question is settled. This page
  and the code hold only aggregate counts and two game ids used in tests.

## The format

Each `.bin` is one game state **as the game's backend returns it**: a 4-byte little-endian rules version, then
the serialised `GameState`, whose first field is the same version again. This is the form polybots-engine's
`load(slot, state, account)` and polybots-client's `decide(game_id, state)` take. `init.bin` is the state before
the match starts. `cur.bin` is the final state followed by the whole command stack:

```
cur.bin  = i32 version . GameState . u16 n_triggers . trigger* . u16 n_commands . command* . u16 0 . bool . i32
GameState = i32 version . header (turn, player, status, seed) . GameSettings (mode, limits, map size, preset)
            . u16 w . u16 h . w*h tiles (terrain, owner, capital_of, resource, improvement/city, unit, fog, ...)
            . u16 n_players . players (id, name, account, auto_play, tribe, stars, score, tech, kills, ...)
command  = u16 kind . u8 player . fields by kind (tiles as two i32, unit ids u32, ids u16 or u8)
```

There are 35 command kinds: Move (6), Attack (2), Train (5), Build (1), Research (8), Capture (7), EndTurn (15),
CityReward (11), StartMatch (20), EndMatch (22), Resign (35), and so on (`binfmt.COMMAND_NAMES`). A command
carries no turn number. A player's turn number is the initial turn (0) plus the number of EndTurns it has issued.
Nature (player 255) ends its turn last in every round. The parser checks that the last command's turn equals the
final state's `current_turn`, and that holds for every game it parses.

Reading the structure needs **no rules file**. The game's ids (units, techs, resources, improvements) are plain
numbers in the blobs. polytopia-sim's bundled rules data (`data/rules/v28.json`, game versions 120 to 124) names
them. The games themselves confirm those names: every tribe's starting unit and starting tech, and the resource
under every harvest (see "Ids" below).

### Rules versions

| Version | Games | Parses with our parser |
|---|---:|---|
| 124 | 424 | yes |
| 123 | 3,413 | yes |
| 122 | 6,103 | yes |
| 121 | 1,697 | yes |
| 114 to 120 | 557 | yes (all of them: 300 / 62 / 10 / 5 / 146 / 34 for 114, 115, 116, 118, 119, 120) |
| 112 and older | 373 | no: the layout differs somewhere (not investigated; the upstream loader refuses below 121 as well) |

polybots-engine takes **version 124 only**: its rules file is checked by hash, and `load` refuses any other
version. Its README says version 123 has the same rule data, and that 1,097 recorded version-123 games replay
exactly. The 3,413 version-123 games here would therefore be usable with polybots-engine if the version check let
them through.

## What the parser gives (`tools/human_games/`)

- `binfmt.py`: the byte-level reader (`read_blob`, `read_game_state`, `read_commands`). It reports whether a blob
  was read to its exact end, which is the check that the layout is right.
- `games.py`: `parse_game(dir)` returns a `Game` with the rules version, map size and preset, mode, seats, tribes,
  which seats were human, turns, winner and why, resignations and kicks, decisions per seat, and the command list
  with each command's index, turn, player, kind and fields.
  - A seat is human if `init.bin` does not mark it `auto_play`. The final state sets `auto_play` on a seat once it
    resigns or is kicked, so the final state can't be used for this.
  - The winner, in order: one seat owns every capital tile (`capitals`, Might's win condition); one seat still has
    cities (`elimination`); every other seat resigned or was kicked (`resignation`); otherwise `none`.
- `summarize.py`: the statistics below (`--out` writes one JSON line per game, `--commands-dir` one command file
  per game).
- `combat_coverage.py`: which human decisions our action space can express, and the id checks.
- Tests: `tools/tests/test_human_games.py`. Five tests build blobs byte by byte, so they need no data. Two more
  read the sample games `002ca0f9…` and `8249e4b3…` when `POLYAI_HUMAN_GAMES` points at the `games/` folder.

```bash
python -m tools.human_games.summarize --matches /Users/devin/repos/human-games/polytopia-matches \
    --out /Users/devin/repos/polyAI/local/human_games/games.jsonl \
    --json /Users/devin/repos/polyAI/local/human_games/stats.json --workers 8
```

```bash
python -m tools.human_games.combat_coverage --matches /Users/devin/repos/human-games/polytopia-matches --workers 8
```

Each takes about a minute for all 12,567 games.

## Statistics (12,194 parsed games)

| | |
|---|---|
| Players | 12,168 are 1v1. 26 have 3 to 10 seats. Every seat is human in every 1v1 game |
| Mode | Might 12,094, Glory 100 |
| Map size | 14x14 10,000; 11x11 1,008; 16x16 884; 18x18 164; 20x20 98; 30x30 39; 17x17 1 |
| Map type | Lakes 8,302; Dryland 2,200; Continents 630; Pangea 523; Archipelago 469; Water world 70 |
| Outcome | resignation or kick 10,063 (466 kicks); capitals taken 2,120; no winner 11 |
| Turns | median 15 (p10 9, p90 24) |
| Decisions (commands except StartMatch, EndMatch, Resign) | 5.24 million; median 347 per game (p10 128, p90 795) |
| First seat wins (1v1) | 8,308 of 12,163 (68%) |
| Tribes, times played | imperius 2,764; xinxi 2,690; bardur 2,262; oumaji 2,240; hoodrick 2,046; zebasi 1,989; quetzali 1,874; yadakk 1,714; aimo 1,628; luxidoor 1,300; vengir 1,240; cymanti 823; kickoo 743; elyrion 585; polaris 283; aquarion 282 |

`game_info.tsv` agrees with the parser on size and teams for every game it lists. It differs on turns for 7 games.

**1v1 on 11x11, our training setting: 1,004 games** with 259,201 decisions. 685 ended in a resignation and 319 by
capital capture. Median 12 turns (p90 20). Versions: 124: 79; 123: 567; 122: 269; 121: 55; 114 to 120: 34. Map
types: Dryland 577, Lakes 253, Pangea 95, Archipelago 32, Water world 25, Continents 22. Tribes: hoodrick 267,
bardur 211, vengir 185, zebasi and imperius 169, xinxi 164, oumaji 137, luxidoor 108, aquarion 106, kickoo 101,
cymanti 94, yadakk 92, aimo 85, quetzali 67, elyrion 36, polaris 17.

Note: these games end early. Most of them end with a resignation, so a winner label usually means "the other
player gave up". That is a weaker signal than a capital capture.

## From commands to (observation, action) pairs

The parser gives commands, not positions: only the first and last states are stored. To get the position before
each human decision, the game has to be **replayed through a real-rules engine**. Each position then has to be
**translated** into our combat observation and action list. There are two routes.

### Step 1: replay

**Route A: polybots-engine** (`load` plus `command`, as the brief proposed).
- Needs `rules.json` extracted from a desktop Steam install of the game. Devin doesn't have one yet. This is the
  blocker for route A.
- Takes version 124 only: 424 games, 79 of them 1v1 on 11x11.
- `load` is designed for a live game: it gives the view of the player whose turn it is (`account` must be that
  seat's account id, which is in the blob), and `command(slot, index)` returns the bytes to send. It does not
  apply them. Replaying needs `step` on a loaded slot, which the README warns against ("do not step a loaded slot
  and expect the backend to agree"), or a fresh `load` per position. A fresh load is impossible, because the
  intermediate states aren't stored. So route A also needs a check that `load` plus `step` follows a recorded game
  move for move. Each human command also has to be matched to an entry of `moves()` (by kind, tiles and id).

**Route B: polytopia-sim** (recommended).
- polytopia-sim already replays these blobs: `SaveFile::parse_server`, then `Engine::from_state`, then
  `command_from_raw`, then `apply`. polyai-human uses exactly this to make training shards from the same games.
- Its own rules data covers versions 51 to 124, so **no Steam install is needed**. Its server-blob loader reads
  versions 121 to 124, which is 11,637 games here.
- Its README says 44 recorded games replay command for command. polyai-human counts illegal and unmapped
  commands, and drops any game that has one.
- It also ships `polytopia_sim.engine_fast`, a CPU drop-in for polybots-engine's `Batch` with the same view
  arrays. The arena adapter reads those arrays, so its translation could be reused unchanged.
- Blocker: **no Rust toolchain on this Mac**, and the Python bindings have no "start from a server state and step
  through its commands" entry point. `Game.open("init.bin+cur.bin")` opens the final state, and `replay()`
  returns only summary counts. The missing piece is a small binding: for each command, yield the mover's view
  (`write_view` in `python/src/batch.rs`), the legal moves, and the index of the human's move. Build it in a local
  fork or a separate crate, on a machine with Rust (Farmshare or a `rustup` install), and do not vendor it here.
- Because polytopia-sim is a separate implementation of the rules, the first job is to measure how often replays
  go illegal on our subset. Then spot-check a few games against polybots-engine once `rules.json` exists.

### Step 2: translate into our observation and actions

Use `tools/arena_bot.py` (branch `feat/arena-adapter`): arena view to our combat observation dict and action list.
The human's move is labelled with our action that matches it, or dropped if nothing matches.

- **Expressible moves** (the adapter's mapping): EndTurn, Move, Attack, Capture, Recover, Promote, ExamineRuins,
  CityReward, Train of our units, Research of our techs, and the 2-star harvests (hunting, fishing, fruit).
  Everything else is not: other buildings, Decompose, Swarm, Upgrade, Disband, diplomacy, tribe abilities, and
  units or techs we lack. A position whose human move is not expressible gives no training pair, but replay still
  applies the move, so later positions stay correct.
- **Our observation drops** buildings other than cities and ruins, unit effects and the special tribes' units
  (`docs/arena.md` has the gap list). The policy will see less than the human saw.
- **Board:** our network takes 11x11 only.

**Fix the adapter's id tables first.** The games show that two of its "assumed" tables are wrong for versions
120 to 124:

- **Techs:** ids 7 and above are off by one. Real ids: 7 shields, 8 farming, 9 construction, 10 fishing,
  12 aquatism, 13 sailing, 14 navigation, 15 hunting, 16 forestry, 17 mathematics, 18 archery, 19 spiritualism,
  20 climbing, 21 meditation, 22 philosophy, 23 mining, 24 smithery, 38 diplomacy. There is no whaling, and id 11
  is unused. The adapter has 7 farming, 14 hunting, 19 climbing, 24 shields and 27 diplomacy.
  - Evidence: every Bardur player owns tech 15, every Xin-xi player 20, every Hoodrick player 18, every Quetzali
    player 7 and every Vengir player 24. These are their starting techs: hunting, climbing, archery, shields,
    smithery.
- **Resources:** 1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit. The adapter has 2 fruit, 3 crop and 6 ore.
  - Evidence: 6,011 fruit harvests stand on resource 6, all 4,987 hunts on resource 1, and 1,736 of 1,739
    fishing builds on resource 3.
- **Units:** the adapter's assumed ids are right. Every tribe's starting unit matches: Oumaji 3 rider, Hoodrick 9
  archer, Quetzali 5 defender, Vengir 11 swordsman, Aimo 10 mind bender, the others 2 warrior.

### How much survives

Counts of human decisions. A decision is expressible if the mapping above has an action for it. "Turn ≤ 20" is
our episode horizon.

| Filter, applied in order | 1v1 11x11 games | decisions | expressible | expressible, turn ≤ 20 |
|---|---:|---:|---:|---:|
| 1v1, 11x11 | 1,004 | 259,201 | 232,444 | 223,533 |
| + both tribes in our engine (not aquarion, elyrion, polaris or cymanti) | 826 | 210,341 | 193,876 | 187,017 |
| + route A: version 124 | 73 | 14,550 | 13,388 | 12,925 |
| + route B: versions 121 to 124 | 794 | 201,581 | 185,875 | 179,666 |
| + route B and Dryland only (our training maps) | 451 | 103,566 | 95,263 | 92,771 |

Over all 1v1 sizes the same filters give 12,168 games and 5.17M decisions, of which 4.54M are expressible. With
our tribes and route B: 10,126 games and 3.70M expressible decisions. Those are usable only if the network takes
other board sizes, or after cropping.

So: about **186k labelled positions from 794 games** if replay drift is small (route B, 11x11, any map type), or
**95k from 451 games** on Dryland only. Route A, as the brief proposed, gives about 13k. The non-expressible 10%
are mostly Decompose (Cymanti), lumber huts, roads, clearing forest, farms, mines and monuments.

### Next steps, in order

1. Fix `TECH_TO_OURS` and `RESOURCE_TO_OURS` on `feat/arena-adapter` (above). This matters for live arena play
   too, not just for this dataset.
2. Settle the terms question before training on the data.
3. Install Rust (or use Farmshare), build polytopia-sim's Python bindings, and add the step-through-a-server-game
   binding. Measure illegal and unmapped replay rates on the 794 games.
4. Write the translator: for each human decision, build the arena view, run `arena_bot`'s obs and action
   encoding, find the human's action among ours, and write shards to `local/human_games/`. Keep the shards out of
   git.
5. Behaviour-clone a combat checkpoint on those shards (a new training mode, behind its own flag). Judge it by
   combat win rate, as CLAUDE.md requires, not by imitation accuracy.
