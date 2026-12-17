# Server command kinds: audit of our bot's saved states

Data used: our bot's saved game states only: `~/.local/state/polyai-bot/states/` (82 games, 12,780 `.bin` files) and `~/.local/state/polyai-bot/unreadable/` (18 files). They were read with `/Users/kevinlai/repos/polyAI-wt-f3/tools/human_games/binfmt.py` and its `read_blob(raw, True)`. I printed no usernames or account ids; the bot's seat was found by comparing in memory against `BOT_ACCOUNT_ID`. I edited nothing and committed nothing. I did not open any rules data. Scratch scripts are in `/private/tmp/claude-501/s/663901826866/scratchpad/` (`scan.py`, `pend.py`, `pact.py`, `ctx.py`, `seat.py`, `et.py`, `rs.py`, `ef.py`).

## Summary
1. **Kinds 32, 33 and 37 never occur** in any of our bot's states, and neither does any unnamed kind. Every command in every file parses with the current kind table. The earlier "unknown kinds" finding cannot be confirmed or explained from our own data. Their meaning stays INFERRED, at low confidence.
2. **'Stay' (21) is real and parses exactly.** It occurs 8 times, all in one game, and every time it is issued by the **computer (AI) player**. Neither the bot nor any human ever sent it.
3. **The real parse gap is not a command kind.** 661 of 12,780 states (5.2%), spread over 75 of 82 games, raise `FormatError("N pending actions after the command stack")`. They are server snapshots taken mid-command, with a queue of pending engine *actions*, which use a different enum from commands. `binfmt.read_blob` treats a non-empty queue as an error. engine_fast loads all of them.
4. **The Resign layout is confirmed:** player byte = player to move, then resigning player u8, kicker u8 (0 = server) and kicked bool. The bot's own kick command sets the resigning-player byte from the player to move, which matches this layout.

## VERIFIED

### Parser and kind table
- `COMMAND_NAMES` (`polyAI-wt-f3/tools/human_games/binfmt.py:33-39`) names 1-11, 13-18, 20-22, 24-30, 35, 36, 38 and 39. Kinds 32, 33 and 37 carry placeholder names (`:38`). Kinds 12, 19, 23, 31, 34 and anything ≥40 have no branch and raise `unknown command type` (`:345`).
- Payload layouts (`_read_command`, `:316-346`): every command starts with u16 kind and u8 player (`:317-318`).
  - Kind 32 is read like the diplomacy commands 27/29/30: wc (two i32) plus u8 (`:337-339`).
  - Kinds 33 and 37 are read like the unit/tile commands: wc only (`:324-325`).
  - Kind 21 Stay: wc only (`:324-325`).
  - Kind 35: u8 n, u8 unit (the kicker), bool flag (`:342-343`).
- A non-empty pending queue raises at `:377-379`. The tribes12 copy has the same parser: `.worktrees/tribes12/tools/human_games/binfmt.py:312-341, 373-375`.
- engine_fast's `KINDS` (I printed it via the Python API) has the same ids for 29 kinds. It has **no** 20, 21, 32, 33 or 37, and names 28 `PeaceRequestResponse`.

### Kind counts (latest state per game, 82 games; a command stack only grows, so this is the union)
| kind | name | n |
|---|---|---|
| 6 | Move | 5872 |
| 15 | EndTurn | 2687 |
| 2 | Attack | 2029 |
| 5 | Train | 1590 |
| 1 | Build | 1521 |
| 11 | CityReward | 741 |
| 8 | Research | 410 |
| 7 | Capture | 370 |
| 3 | Recover | 145 |
| 14 | ExamineRuins | 126 |
| 20 | StartMatch | 82 |
| 22 | EndMatch | 71 |
| 13 | Promote | 60 |
| 16 | Upgrade | 22 |
| 35 | Resign | 21 |
| 38 | Swarm | 20 |
| 21 | Stay | 8 |
| 24 | Explode | 8 |
| 27 | PeaceTreaty | 5 |
| 28 | PeaceResponse | 5 |
| 4 | HealOthers | 4 |
| 26 | Decompose | 2 |

- Kinds 32, 33, 37 and every unnamed kind: **0**.
- Across all 12,780 files, no file failed with an unknown command type and none parsed non-exactly (`consumed != size`). The only failures were the 661 pending-queue errors.
- `unreadable/`: 13 parse exactly and 5 fail with the pending-queue error.

### Stay (21): layout and context
- Raw bytes: `1500 03 05000000 06000000`, i.e. kind 21, player 3, wc (5,6). Total 11 bytes, consistent with the wc-only branch.
- All 8 occurrences are in game `eb38730a`, by player 3. In that game player 3 is the only player whose account is the all-zero computer id (seat check in `seat.py`/`et.py`); player 2 is our bot.
- Where it falls:
  - It is the **first command of player 3's turn**, right after `EndTurn/p2`, in 6 of 8 cases.
  - Its tile is a city tile: `Train/p3 a(5,6)` and `CityReward/p3 a(5,6)` follow later.
  - The same tile repeats turn after turn: (5,6) at commands 70 and 186, then (4,5) at commands 783 to 855.
  - Typical sequence: `EndTurn/p2 >> Stay/p3 a(4,5) << Recover/p3 a(5,6); Research/p3; EndTurn/p3`.

### Resign (35)
All 21 cases are 6 bytes: `2300 PP 01 00 FF`.
- The resigning-player byte is **always 1**, and in every game the player with `resigned_at_command` set is player 1, at exactly the index of the Resign command (`rs.py` output; field read at `binfmt.py:303`).
- The player byte is 1 in 16 games and 2 in 5 games. In the 5 games it is 2 (the bot's seat), the opponent resigned while the bot was to move, and the game is left in status 3 (FinalTurn). This confirms that the player byte is the player to move, as the bot's docstring says ("Every command carries the player to move", `real_game_bot.py:1448`).
- Kicker byte: always 0 (the server). Kicked flag: True in 6 of 21 games.
- Each kicked case follows the pattern `EndTurn/p2; EndTurn/p255; Resign/p1 kicked=True; EndMatch/p1`. Player 255 (Nature) writes an empty EndTurn at the end of every round: 874 such EndTurns, all with no command between them and the previous EndTurn.
- EndTurn breakdown with nothing before it in that turn: bot 56, humans 18, computer 1.

### Bot command handling (`polyAI-wt-f3/tools/real_game_bot.py`)
- Constants: `END_MATCH_COMMAND=22` (`:1100`), `END_TURN_COMMAND=15` (`:1102`), `RESIGN_COMMAND=35` (`:1439`).
- `end_match_command` packs `<iHB` (`:1105-1110`).
- `timed_out_command` (`:1442-1488`) returns None when `binfmt.read_blob` raises or the read is not exact (`:1454-1460`). So for the 5.2% of states with a pending queue, the bot cannot build a timeout command at all.
- The kick is packed at `:1478` as `<iHBBB?`: version, 35, stamp, mover.id, ours[0], True. The resigning-player byte = mover.id, which matches the verified layout. However, kicker = our seat, whereas the server writes 0.
- In the event log, both kicks sent (`87a7d625` at index 57 and `16bf0a89` at index 75) are absent from those games' latest saved states. Both tails are still `EndTurn, EndTurn` with status 2.
- The direct EndTurn path is off by default (`:835`; refused Dec 16). Skip-turn goes through the backend SkipTurn call instead (`:850-900`).

### The pending queue: what it holds
- The bot's `unreadable_state` errors from engine_fast include "queued action of kind 30" (3) and "queued action of kind 54" (2). So engine_fast itself calls these entries *queued actions*, and 30 and 54 are action ids, not command ids.
- `Batch.load` with the current `/Users/kevinlai/engine-fast-patched` build loads 40 of 40 sampled pending-queue states, and 15 of 15 sampled states from the Stay game (`ef.py`).
- Each entry is u16 action type, u8 player, then a payload. The queue appears after the last command, usually just after a Build, Train or CityReward.
- Payload sizes inferred by fitting every file. With these sizes, **640 of 661 files then parse exactly** (the queue followed by the existing bool and i32, 5 bytes):

| action id | payload | count | example |
|---|---|---|---|
| 62 | 2 bytes (u16 = 1) | 642 | `3e00 01 0100` |
| 85 | 0 | 642 | `5500 01` |
| 27 | 16 (i32 a, i32 b, wc) | 1285 | (5,0)@(8,8), then (40,0)@(8,8) |
| 44 | 4 | 137 | |
| 26 | 20 | 100 | |
| 45 | 2 | 37 | |
| 40 | 8 | 29 | |
| 28 | 16 | 13 | |
| 48 | 4 | 5 | |
| 54 | 8 | 5 | |
| 25 | 8 | 2 | |

- **Action 30 is variable-length:** neither 20 nor 24 bytes fits. Its bytes look like i32s followed by a list of coordinates. This accounts for the 21 files that still fail.
- Action ids 62, 85, 27 and 44 almost always come as a group: one 62, one 85, then two 27s, sometimes followed by a 44.

## INFERRED (names, with confidence)
- **21 Stay: the name is right; meaning (medium confidence):** the AI keeps a unit on a city tile (a hold or garrison choice), probably so that the move list shows an explicit "do nothing" for the computer player. Humans and our bot never send it, and engine_fast leaves it out of `KINDS`. Nothing to fix in the parser.
- **32, 33, 37: no evidence in our data.** The layouts in `binfmt.py:324-325` and `:337-339` were ported from polytopia-sim (docstring at `:3`) and are unchecked.
  - Low confidence: kind 32 has the diplomacy shape (wc plus opponent u8, like 27/29/30), which suggests a 4th diplomacy command such as DestroyEmbassy. The engine_fast binary contains the string `DestroyEmbassy` next to EstablishEmbassy.
  - Low confidence: kinds 33 and 37 have a unit/tile shape (wc only), which suggests unit abilities from the later tribe patches. The binary strings include `Infiltrate`, `Bubble`, `Flood` and `Eat`.
  - Nothing places them near diplomacy, kicks, auto-skip or timeouts. In our data, kicks and auto-skips use only 15 and 35.
  - **Recommendation:** keep the placeholder names, but log the raw bytes and the surrounding commands whenever one is seen, so they can be identified from the first real occurrence.
- **Pending queue (high confidence that it is a queue of engine actions):**
  - The (27,27) pairs sit at the tile just built on, with values 5 and 40. Medium confidence: these are score/reward effects of the build, matching the engine_fast action-name string `IncreaseScore`.
  - Low confidence: 62 and 85 bracket the queue (perhaps a turn-effect or `EndCommand`-style marker).

## Proposed parser fixes
1. **High confidence, highest value.** In `read_blob` (`binfmt.py:377-379`, and tribes12 `:373-375`), stop raising on a non-empty queue. Parse it with the size table above: `{62:2, 85:0, 27:16, 44:4, 26:20, 45:2, 40:8, 28:16, 48:4, 54:8, 25:8}`. On an unknown or variable id (30 for now), mark the blob as a "partial read", keep the parsed state and commands, and set an `exact=False` / `pending_unparsed=True` flag instead of raising. Expected effect: 640 more of the 661 states read exactly, and `timed_out_command` (`real_game_bot.py:1454-1460`) works on them. The command stack is already fully parsed before the queue, so the cost to fidelity is nothing.
2. **High confidence.** Rename `Command.n` for kind 35 to `resigned_player` and `Command.unit` to `kicker` (as the comment at `:342` already says). Document that `player` on every command is the player to move, so the resigner should be read from the resigned-player byte, not the player byte.
3. **Medium confidence.** For the kick at `real_game_bot.py:1478`, consider kicker = 0, as the server writes. Our kicker = our seat did not show up in any later saved state.
4. **Low confidence.** Name 28 `PeaceRequestResponse` to match engine_fast `KINDS`. This is cosmetic.
5. Add regression fixtures from our own states only: one pending-queue state per action id and one Stay state. Do not copy the state bytes to anything shared: they hold the whole game (fog included) and account fields.