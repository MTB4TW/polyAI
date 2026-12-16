# Human imitation data (Elo-weighted behaviour cloning)

`tools/human_replay.py` turns human Polytopia games into imitation examples for a polybots checkpoint (by default
the allfeat 1M one, `runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model`). A later training run
(`ppo.py` with a learner-side human BC loss) will read the shards. Nothing here trains or evaluates anything, and
every count below is a diagnostic.

## Rebuild the shards

```bash
PYTHONPATH=$HOME/engine-fast-patched .venv/bin/python tools/human_replay.py --out runs/human_bc/latest
```

This needs the patched engine (`export_state` / `import_state`) and the Java wrapper. It takes a few seconds and one
core. `--replay-only` replays and counts without the encoder or JVM and writes nothing. Rebuild whenever more games
arrive or the encoding changes: the shards are derived data, and the raw records and states stay where they are.

## Sources

- **Play-page games**: records in `outputs/human_games_polybots/*.json` (`human_game_polybots_v1`). The tool
  resets the engine with the record's seed and tribes, then steps the recorded indices, checking each recorded move
  row against the engine's row. Held-out seeds (101-600, 1001-1360, 20000-29999) are skipped. Elo defaults to 1500
  (`--play-page-elo` changes it).
- **Real games**: the backend's state bytes, read from `~/.local/state/polyai-bot/states/<game>/<n>.bin` and from
  the older `unreadable/<game8>_*.bin`. Elo and results come from the bot's `games.jsonl` `game_summary` facts
  (`opponent_rating_before`, else the rating the game list showed, else 1500). If that log has no result, the
  winner of an ended snapshot is used.

## How a real game is replayed

A state holds the current game plus its command history, but not the starting position. Truncating the command
list does not rewind the game, and engine_fast's map generator does not reproduce real maps from the game's seeds
(checked: 56-73 of 121 terrain tiles match). So a game can only be replayed forward from its earliest snapshot that
engine_fast can play, meaning either the bot or the human is to move in it. For each such snapshot the tool runs
`Batch.load` for that account, then `export_state`, then `import_state`. Each later command is then recovered as
the only legal move whose `Batch.command` bytes equal the recorded bytes. Nature's commands (player 255) are skipped
because the engine plays them itself. Each later snapshot the replay reaches is compared with it (the mover's legal
moves and view). On a mismatch, or a command with no unique match, the replay restarts from the next snapshot.

**Positions before the first saved snapshot are lost.** To get whole games, the bot must save every state it
receives: the human-to-move states and the final (ended) state as well as its own decisions.

## Labels and weights

- A position is recorded only when the human is to move. It is encoded from the human's own view (the engine's
  view of the player to move) through the policy's own `arena_bot.translate`, the wrapper encoding, and the extra
  inputs with the human seat's own memory. The bot's moves are replayed but never become examples.
- The target is the policy slot that `PolicySeat._move` would turn into the human's engine move:
  engine row → translated action `j` (`arena_index`) → slot with `id_to_raw[ids[slot]] == j`. `teacher` is one-hot
  on that slot.
- Some moves get no label but are still applied, and are counted by reason:
  - moves the adapter cannot express (`not_translated:<kind>`, for example Resign);
  - actions the wrapper hides (`not_in_policy_actions:<kind>`, `deferred_village_capture`).
  - Games in which the human only ended turns are skipped (`passive_game`); `--keep-passive-games` keeps them.
- Weight per position: `clip(10 ** ((elo - 1500) / 400), 0.25, 4) * (1.0 if that player won else 0.5)`. An
  unfinished game counts as not won.

## Shards

Shards are compressed `.npz` files under `runs/human_bc/<name>/` (git-ignored), with file mode 600 and folder mode
700. They use the `tools/kevinz_distill` format (`generate.SHARD_FIELDS`, without `priv`) with these values:
`value` = outcome, `unexpressed` = 0, `role` = 2 (human). Each position also carries `weight`, `elo`, `won`, `cmd`
(the command number in its game, to find the raw state again) and `source` (0 play page, 1 real game). The folder
also gets `stats.json`, with counts, unlabelled reasons and one entry per game.

The state files hold the whole game, fog included. Keep them private: never commit, upload or print them.

## What exists (4 Dec 2026, diagnostic)

| source | games | human decisions replayed | labelled positions |
|---|---|---|---|
| play page | 1 (seed 40060) | 8 | 0: the human only ended turns (8 of 8 label with `--keep-passive-games`) |
| real 11x11 | 3 (0d24b6f2, 9a65b778, a9b5ead7) | 0 | 0: one snapshot each, with every human move before it |
| real 14x14 | 2 (21ef8d3f, edc44e1f) | 12 | 0: other board size (replayed and checked, not encoded) |

The replay is validated on 21ef8d3f: 8 snapshots, every command matched uniquely, 6 later snapshots equal to the
replay, and the human's view from `load` equals the replayed one. On the policy's side, 107 of 117 legal moves in
5 rich play-page positions get a label. The 10 that don't are 5 Resign moves (not translated) and 5 research
options the wrapper hides.

**How much more data is needed:** from the saved command lists, a human makes about 4-7 commands a turn, so a
fully saved 20-turn game should give roughly 100-150 labelled positions. At about 8 real games a day that is
roughly 1,000 positions a day. A small-coefficient auxiliary BC loss probably needs at least about 5,000 weighted
positions (about 40 fully saved games, or about 5 days) before its effect can be measured. A BC-heavy fine-tune
would need tens of thousands, comparable to the kevinz distillation sets.
