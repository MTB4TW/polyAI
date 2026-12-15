# League ladder on the levers branch (CHANGELOG 165)

Entry to paste into `CHANGELOG.md` (newest first). Branch `lever/ladder`, from `exp/kevin-levers-overnight`
(`3d3f0281`). Tools and docs only: no environment, reward, observation, action-space, network or trainer change, so
no contract version bump. Phase 1 untouched.

## [Phase2-League_Ladder_Port-165] - (2026-12-14)

Port of Kevin's league ladder (winter CHANGELOG 129, commit `b67cea9d`, `docs/winter/league-ladder.md` on the winter
branch) to the levers branch, so the levers runs (all from B_250k) can be ranked against B_250k, s11, the champion
and the scripted bots with one Elo table instead of one-opponent win rates.

- `tools/league_ladder.py` (unchanged from winter apart from the doc path in its docstring): `add NAME SPEC` builds
  a roster (`model:PATH`, `champion_polybots`, `heuristic`, `rush`; `--held-out`), `play` runs every missing pair
  through `tools/evaluate_polybots.py` (one niced subprocess per pair, `--jobs` at a time, both seats, Oumaji
  learner, argmax, CPU, `--max-turns 20`, `--unit-safety off`, seeds `--seed-start ..` restricted to 1-100 /
  5001-5200), `fit` writes `ladder.json` / `ladder.md`: Bradley-Terry Elo anchored at the champion = 1000 (one
  virtual draw per player vs the anchor), 95% bootstrap intervals, minimum win rate over non-held-out players, win
  rate vs held-out players, payoff matrix. Timeouts score 0.5; `stopped` games are left out and counted.
- No evaluator change was needed: this branch's `tools/evaluate_polybots.py` already has every flag the ladder
  passes (`--model-path` / `--learner champion_polybots`, `--opponents snapshot:PATH | champion_polybots | rush |
  heuristic`, `--seats 1 2`, `--learner-tribe oumaji`, `--max-turns`, `--unit-safety off`, `--output-root`,
  `--eval-id`) and the same `summary.json["finished"]` / `episodes.jsonl` `outcome` fields the ladder reads. Winter's
  evaluator differs only in long-game options (`--action-limit`, `timeout_reason`, encoder-horizon clamp), which the
  ladder does not use.
- `tools/tests/test_league_ladder.py` (14 tests, no games played; ported unchanged).
- `outputs/league/roster.json`: B_250k (repository-relative `runs/init/winter_B_250k/...`), s11 (absolute path in
  the winter worktree), champion (anchor), heuristic (held out), rush. Needed by `test_committed_roster_parses`.
- `docs/league-ladder.md` (from `docs/winter/league-ladder.md`): usage, protocol and caveats, adapted to this roster
  (9 pairs) and to running beside training (`nice -n 19` parent, `--nice 19`).

Smoke (polybots diagnostic, not canonical; 2 games per pair, far too few to rank anything): roster B_250k, s11,
champion, rush in a scratch `--out`, `play --seeds 1 --seed-start 5001 --jobs 2 --nice 19` then `fit` (about 2.5
minutes on this Mac under 8 training runs): all 6 pairs exit 0, 12 games, 0 stopped, including B_250k (monuments_v1)
as learner against the s11 snapshot (no monuments). Outcomes per pair (seat 1, seat 2): B_250k vs s11 win/win, vs
champion timeout/loss, vs rush win/win; s11 vs champion loss/win, vs rush win/timeout; champion vs rush win/win.
Elo: B_250k 1047 (890 to 1190), champion 1000, s11 864 (611 to 1062), rush 652 (496 to 765). Smoke only.
`tools/tests/test_league_ladder.py`: 14 passed.
