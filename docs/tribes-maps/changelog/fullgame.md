### Full game: real-position coverage of DISEMBARK / FREEZE_AREA / BOOST, branch audit, naming checks

What: new tests in `tools/tests/test_full_game_coverage.py`, plus one small fix in `tools/arena_bot.translate_moves`
and comments in `tools/arena_bot.py`. All numbers are diagnostic and come from dev seeds 1-4 and 61-100.

- **DISEMBARK and FREEZE_AREA on real positions.** Special-tribe games on water maps are steered: seat 1 prefers
  research, training, upgrades and building, and seat 2 only ends its turns. The steering runs until the engine
  has offered each move in 3 positions. For every offered move the test checks:
  - it is translated onto the engine's source tile, where our unit stands;
  - it canonicalises, through the wrapper's own canonicaliser, to that tile's id in its family;
  - the id decodes back to that row and tile, encodes again, and the integer columns carry the tile;
  - playing the move acts on that tile. Disembark turns the boat there (kinds 42, 43, 44) into its passenger on
    the same tile and clears the passenger. FreezeArea turns only tiles next to the unit into ice (6).

  These moves have target -1. The engine gives only the unit's tile, and the translator uses it.
- **BOOST is never legal in engine play.** I steered about 200k decisions: all 16 tribes in mode 4 (Cymanti
  also in modes 1-3), dry and water maps, every tech researched, every trainable unit trained about 3 times,
  units gathered near the capital. The engine never offered Boost. Without the rule data (forbidden) or the engine source (outside the project
  folder) I cannot tell which unit or condition enables it.

  Instead, the test appends rows shaped like the engine's other unit abilities (source = our unit's tile;
  target, option, opponent and price -1) to a real 14x14 Cymanti position. Those rows translate to BOOST on that
  tile and pass the same round trip. The real moves in that position translate exactly as before. The
  real-position steering also checks BOOST wherever the engine does offer it.
- **Whole legal sets.** Every visited seat-1 position (seeds 81-84) canonicalises to distinct ids, so no two moves
  share an id and none is silently dropped. Each tile family's tile is the engine's tile:
  - the source for the unit abilities, UPGRADE and CLEAR_TILE_EFFECT;
  - the target for DECOMPOSE, which `engine_fast.TABLE_SCHEMA` lists in its per-tile block;
  - one of our cities for GAME_TRAIN.

  These positions also produced GAME_TRAIN/BUILD/RESEARCH, UPGRADE, CLEAR_TILE_EFFECT, BREAK_ICE, SWARM and
  DECOMPOSE. The test needs no JVM: the canonicaliser reads only the catalog.
- **Branch audit of `full_game_move`** (pure tests, sizes 11/14/16/30), checked with the canonicaliser, decode and
  integer-column round trips:
  - tile choice: the source first, then the target (GAME_TRAIN uses the target first); no tile gives `_NO_FAMILY`;
  - Upgrade and ClearTileEffect ids outside their families give `_NO_FAMILY`;
  - Train, Research and Build: trainable, mapped and basic ids go to the ordinary branches; unmapped ids get raw-id
    rows; ids outside the families give `_NO_FAMILY`;
  - Build 10/14 canonicalises to the same id with and without a ruling city;
  - per-seat offsets for every (me, opponent, seats) pattern up to 4 seats, with `_NO_FAMILY` for no seat or
    our own seat; PeaceRequestResponse option 1 is accept and anything else is decline; negative prices give
    star cost 0;
  - every other kind is not handled by the full game.
- **Fix:** under the full game, `translate_moves` read the move's `opponent` column unconditionally. A turn whose
  `move_fields` lack that column raised a KeyError on the first move that reached the full-game branch. Now:
  - the column is read only when present, as the N-player BreakPeace branch already did;
  - without it, per-seat moves have no seat and are left out (noted in `unmapped`), and everything else
    translates as before.

  Every engine and arena format seen so far has the column, so no checkpoint or training run is affected.
- **Temple and monument naming, engine-checked without rule data.** Base-tribe games, seat 1 builds and never
  attacks, dev seeds 1-4:
  - Build 17 / 18 / 19 / 20 are offered only on field / forest / water or ocean / mountain, which matches
    TEMPLE / FOREST_TEMPLE / WATER_TEMPLE / MOUNTAIN_TEMPLE;
  - 24 is offered only once no Research move is left, and first right after the last one (TOWER_OF_WISDOM);
  - 25 is offered only with 5 or more cities connected to the capital, and first right after the fifth connects at
    least once (GRAND_BAZAR);
  - 26 is offered only with 100 or more stars (EMPERORS_TOMB);
  - 23 is offered only with Meditation researched (ALTAR_OF_PEACE). Its peace condition is not isolated: seat 1
    never attacks in these games.

  The current mapping agrees with all of these, so no table changed. The names remain only labels of catalog rows.
  The full game's own families (`GAME_BUILD/B<id>`, `fg_improvement_<id>`) and `winter_rewards`' monument terms
  decide by raw id. The `arena_bot.py` comments record this evidence.

Why: REPORT §A3 listed DISEMBARK / FREEZE_AREA / BOOST as "code but no asserted real-position coverage" and the
temple / monument naming as unverifiable.

Flags: none new. The fix is inside the `POLYVISION_FULL_GAME` branch and changes nothing when the column is
present. With the full game off the column is never read; the test checks that translations with and without the
column are identical.

Contract: unchanged. No checkpoint sees or does anything different.

Tests: `tools/tests/test_full_game_coverage.py` has 12 tests: 6 pure and 6 engine (skipped without engine_fast).
They take about 95 s on CPU. `tools/tests/test_full_game.py` and `tools/tests/test_arena_bot.py` still pass.

Open:
- Which unit enables Boost.
- The peace part of 23's condition.
- `full_game.seat_count` falls back to the seats the view names when a turn has no `n_seats`. `EngineGame` sets
  `n_seats` only for 3+ seats; live arena turns do not set it. In a 3-4 seat live game before everyone has been met,
  the per-seat offsets could therefore be computed modulo too small a count. This is not reachable in training.
