# Independent fairness audit of TK (coordinator workflow wf_91d2cf25-b96, 20:00 UTC Dec 3)

Code audited: claude/h1-tactical 83d1ca2 (kill_only code identical to acb1632, where TK's DEV results were measured).
Three independent auditors (data flow, behavioural twins with a positive control, skeptic), then a judge who re-read the cited code.

Auditor verdicts: dataflow=leak (high), behavioral=leak (high), skeptic=leak (medium)

## Judge verdict: leak

Leak, but a narrow one, and it is not what produced the +20. All three auditors name the same path, and I confirmed it by reading the code at 83d1ca2.

**The path**
- At the replan cap (or a deadline), `_move_worlds` plays `index = self._candidate_seat(0).move(turn, view.turns_ended[me])` (tools/search_polybots.py:580), with `turn = view.turn()` (556).
- `OwnView.turn()` returns `self._game.turn()`, the real game's turn (tools/world_sampler.py:73-74). Its previews come from the real batch (pol_env/Tribes/py/polybots_env.py:299).
- The champion wrapper sets `_forks = None` after each plan (tools/search_champion_candidates.py:141), so line 93 hands the move to the base seat. With `--tactical-all` that seat is a `TacticalSeat` (search_polybots.py:283), which forces a kill via `tactical_choice(attack_options(turn), self.w)` (1430).
- The engine computes those previews with `battle()` on the true Game: it uses `defender.health` and `defence_bonus()`, which loops over the owner's `available_tech` (polybots-engine-src src/combat.rs:128-136, 222-225, 300-312). The engine's batch/src/outputs.rs:1-2 says previews are not part of the view.
- f3's fallback is plain B0. B0's interface lacks `+unit_status_v1`, so preview features are never encoded (register_env.py:2855-2858). The channel is therefore new in TK.
- In practice it carries only the enemy's techs. Engine health is always a multiple of 10 (`round_damage`, combat.rs:182-189), so the view's tens are exact.

**The planning path is fair**
- Candidates run on world forks imported from sampled checkpoints (608, 655).
- world_sampler.py never reads previews. `view_differences` compares planes, scalars, tech and players only (875-887). `_find_move` matches `moves[:, :5]` only (1245-1251).
- The behavioral auditor's result files agree: TK 0/20 and TKS 0/10 pairs differ with an identical view; TK_fb and TKS_fb 8/8; F3_fb 0/20; oracle 9/10; the 82c7068 copy 0/8. All runs were deterministic.

**How big the effect can be**
I checked this on the committed 200-game TK run (38dc828, run at acb1632, whose kill_only code is identical to 83d1ca2's).
- There were 182 unplanned moves in 64 games. Once a turn has one unplanned move, every later move in that turn is unplanned too.
- In Might mode the engine emits GameOver only after a Capture, an EndTurn or a resign (capture.rs:320, turns.rs:334, step.rs:768; score_limit is 0). So a forced attack is never a game's last move.
- It follows that a game with a single unplanned move had no forced kill and plays the same under the fix (82c7068/ad11836). Only 9 kill_only games (4 of them TK wins) and 8 kill_soften_only games had two or more unplanned moves.
- So the fair 200-game result lies in [+2.5, +7.0] for kill_only (reported +4.5 ± 3.8) and in [+2.0, +6.0] for kill_soften_only (reported +3.0). The likely effect is about 0: real and view-sampled kill flags differ on only 2-3% of attacks (the auditors' 95/3054 and 12/648), and f3 already takes 82% of kills.

**The +20**
It was an interim look at about 44 games, the best of about 8 arms. It fell to +7.8 ± 4.7 at 103 games and +4.5 ± 3.8 at 200 (seeds 1-50 +8.0, seeds 51-100 +1.0; mission/log.md:195-208, docs/experiments.md at 38dc828).

**Corrections to the auditors**
- Dataflow and skeptic underrate how often the path is reached. It is reached in every win (TK 59/59, f3 50/50) through an endgame artifact: every TK win has replans_missing ≥ 8 and won_in_search = 36. A kill is almost never on offer at that point.
- None of the three flagged the latent `_counter_openers` path listed below.

My scripts and extracted data are in /private/tmp/claude-501/-Users-devin-repos-polyAI/6d63d41b-cb1f-42e3-b802-08315d1e116a/scratchpad/tkaudit-verify/ (split.py, capped.py, tk_episodes.jsonl, tks_episodes.jsonl).

## Leak paths

- LIVE in TK from 23d92c3 through 83d1ca2, including acb1632 where both TK results were measured; fixed in 82c7068/ad11836. Past --max-replans 8, or past --turn-deadline, unplanned real-game moves are played by _candidate_seat(0) on the real turn (tools/search_polybots.py:556 and 580; reached through tools/search_champion_candidates.py:93 and 141). With --tactical-all that seat is a TacticalSeat (search_polybots.py:283). It forces tactical_choice(attack_options(turn)) (1430, 1303-1330) on the engine's previews of the true state, whose defence bonus reads the enemy's real techs (combat.rs:128-136). Size: bounded to at most 9 of 200 kill_only games and at most 8 of 200 kill_soften_only games. Only 4 TK wins could have been made by the leak, so it accounts for at most +2.0 points of +4.5, likely about 0. Timed configs reach the fallback more often.
- LATENT, pre-existing (also in claude/mission-fast2:794), off in the TK and f3 configs (counter_candidates 0). _counter_plans passes the REAL turn to _counter_openers: `openers = self._counter_openers(view.turn(), base, forks, me)` (search_polybots.py:816). That function reads the real previews (790) and chooses the kill-flagged attack as the opener, `add((kills or hits)[0])` (801-803). That opener becomes a candidate that can then be played. Its docstring claim 'Reads our view and the forks' replies only' is wrong.
- LATENT for unit-status proposers (B0-US), and NOT closed by 82c7068. Any PolicySeat run on the real turn, including 82c7068's _fallback_seat, encodes real previews when the checkpoint has +unit_status_v1. The chain is ab.translate_moves to attack_outcome (tools/arena_bot.py:270-296 and 591), then _append_attack_outcome_features (register_env.py:2855-2858 and 6649-6671).
- PRE-EXISTING, rare, in both arms: when nothing is encodable, PolicySeat._move (polybots_env.py:503-506) and TacticalSeat._move (search_polybots.py:1442-1444) fall back to ab.heuristic_move(turn). On the real turn it plays 'an attack the preview says kills' (arena_bot.py:664-678).

## Required checks

- Settle the size exactly and cheaply. Rerun at ad11836, with the identical config, the kill_only games with two or more unplanned moves: (6,2) (8,2) (53,2) (64,2) (69,2) (72,2) (93,2) (97,2) (98,2). Do the same for kill_soften_only: (1,2) (3,1) (8,2) (15,2) (69,2) (93,2) (97,2) (98,2). The other 191 and 192 games are provably unchanged by the fix. In the full ad11836 rerun (already started per mission/log.md:206), check that those games reproduce line for line. Any difference outside the listed games means something else differs between the runs.
- Report TK only from code at ad11836 or later. Treat every acb1632 and 944c6ce number, and the +20, as void. Re-pair any arm whose reference was the acb1632 TK run (for example the H4 'paired vs TK' runs, if that is what they used).
- Harden OwnView.turn() so the searcher can never read real previews: hand out a copy with previews (and any optional outputs) removed, or raise LeakError when they are read. Add a test that asserts this. This one change closes all four paths, including _counter_openers and unit-status (B0-US) proposers, which the 82c7068 PolicySeat fallback leaves open.
- Add a behavioural regression test of the fallback itself. Run the real TacticalSeat with max_replans=-1, so every move is a real-turn fallback, on enemy-tech twins and HP twins and assert identical real moves. Add an oracle positive control. Today test_tactical_fair (38dc828) replaces _fallback_seat with a stub (lines 48-49) and only checks its type (lines 192-197). The behavioral auditor's tkaudit-negcontrol/run_twins.py already does this test and can be ported.
- Fix _counter_openers to read a world fork's turn, or refuse --counter-candidates together with --worlds.
- Decide on finalist status from fresh data only, using the pre-registered rule: DEV-2 or new seeds, paired against f3. Also run against champion_polybots:sample (the argmax reply model is white-box against champion_polybots) and under the finals config (--turn-deadline, --cap-fallback plan). Log unplanned_moves and real-turn preview reads, which should be 0 by construction.
- Investigate the endgame artifact. In every win the winning capture is 'missing' for 8 replans and is finally played by the fallback (TK 59/59 wins with replans_missing >= 8 and won_in_search 36; f3 50/50 wins with an unplanned move). Because of this, any rule placed in _fallback_seat reaches the real game in every win.

## Other concerns

- Fairness depends on which rule applies. The arena itself sends previews and defence to bots: polybots_arena/protocol.py:15-16 OUTPUTS = ("previews", "defence", "income", "max_health"), described as 'what the game's own screen shows'. So the leak breaks the project's own-view rule, not the arena's rules. The team should pick one rule explicitly. If real-turn previews are allowed, the worlds should model them consistently.
- Statistics: +4.5 ± 3.8 at 200 games is 1.2 standard errors. It is the best of about 8 H1 arms, and its halves differ (+8.0 on seeds 1-50, +1.0 on seeds 51-100). The 44-game +20.5 ± 7.0 was an interim look with optional stopping.
- Pairing checks out. The TK and f3 configs differ only in tactical_all, tactical_candidates and counter_candidates (0 vs null) and in shard metadata. The model, fog critic, champion-value mix, max_replans 8, cap_fallback plan and the absence of a deadline or oracle are the same. All 200 (seed, seat) keys are paired, with no duplicates.
- Do not estimate the leak by splitting games on TK's unplanned moves (+48.4 ± 7.0 on the 64 games with any vs -16.2 ± 3.2 on the 136 without). That split selects on TK's own wins, since every TK win has an unplanned move, so it says nothing about the leak.
- On the auditors: the dataflow auditor's '~1 leak-steered decision per 44 games' undercounts how often the path is reached (64 of 200 games) but is about right on effect. The test gap it noted for 82c7068 (no enemy-tech twins) was filled later by 4b309e6, but only for the planning path.
- The evaluate_polybots --trace change is read-only. attack_trace_entry runs after the learner has returned its move (evaluate_polybots.py:121-124), and the harness, not the search, does the reading.

Auditor scripts and data: scratchpad tkaudit-dataflow/, tkaudit-negcontrol/, tkaudit-skeptic/, tkaudit-verify/ (session scratchpad, not durable).
