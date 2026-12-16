# League ladder (stage A0)

Ported from the winter branch (winter CHANGELOG 129, commit `b67cea9d`, `docs/winter/league-ladder.md` there) to the
levers branch as CHANGELOG 165 (`docs/levers/ladder.md`). The tool and its tests are unchanged apart from this doc's
path; this branch's `tools/evaluate_polybots.py` already has every flag the ladder passes.

Every number the ladder produces is a **polybots diagnostic (not canonical)** (CLAUDE.md rule 2). The canonical
protocol is still the Phase 1 evaluator; this is the combat harness proposed in
`docs/winter/architecture-deepdive.md` sections 3.3-3.4 and stage A0 of section 6 (on the winter branch).

## What it is

`tools/league_ladder.py` keeps a roster of frozen combat players, plays every pair of them on polybots-engine
through `tools/evaluate_polybots.py`, and fits:

- a **payoff matrix**: each player's win rate against each other player;
- **Bradley-Terry Elo** with 95% intervals, anchored so the ported champion (`champion_polybots`) is 1000, which keeps
  numbers comparable as the roster grows;
- the **minimum win rate** of each player over the other non-held-out players (AlphaStar's forgetting measure: a
  checkpoint that beats the champion but loses to an older checkpoint is not robust), and against whom;
- the **win rate vs held-out players**: validation agents that are never training opponents (today `heuristic`; `rush` is the simple opponent in training, so it is not held out), to catch
  overfitting to the league.

Files:

| Path | What |
|---|---|
| `outputs/league/roster.json` | the players: `{name, spec, held_out, note}` |
| `outputs/league/games/<LEARNER>__vs__<OPPONENT>/` | one evaluator folder per pair (config.json, episodes.jsonl, summary.json, ladder_pair.json) |
| `outputs/league/games/_logs/` | evaluator output per pair |
| `outputs/league/ladder.json`, `ladder.md` | the fitted ladder and payoff matrix |

A `spec` is one of `model:PATH` (a `.cleanrl_model` with its `.action_interface.json` sidecar beside it; a relative
path is relative to the repository, a checkpoint in another worktree takes an absolute path), `champion_polybots`
(kevinz917's champion ported onto engine_fast, argmax), `heuristic` (the arena adapter's fallback) or `rush` (the
scripted attacker).

## How to run it

The engine needs its Python path, as for any polybots evaluation:

```bash
export PYTHONPATH=/Users/kevinlai/engine-fast-patched KEVINZ_BOT_SRC=/Users/kevinlai/repos/kevinz-bot/src
.venv/bin/python tools/league_ladder.py play --jobs 2          # every missing pair: seeds 5001-5040, both seats
.venv/bin/python tools/league_ladder.py fit                    # writes outputs/league/ladder.json and ladder.md
```

`play --dry-run` prints the evaluator commands without running them. `--only NAME` plays only that player's pairs.
`--out DIR` redirects everything (roster included, unless `--roster` says otherwise), for scratch ladders.

Each pair is one `evaluate_polybots.py` subprocess under `nice -n 10` (`--nice N`), `--jobs` at a time, with
`--seats 1 2 --learner-tribe oumaji --policy argmax --device cpu --max-turns 20 --unit-safety off` (off whatever
`POLYVISION_POLYBOTS_UNIT_SAFETY` says, so no learner gets a play-time filter its opponent lacks). A pair plays once,
in one orientation: a model is the learner when there is one (two models: the one with `monuments_v1` in its
sidecar's `phase1_environment_version` first, then roster order), otherwise the champion
(`--learner champion_polybots`). The opponent is `snapshot:PATH`, `champion_polybots`, `heuristic` or `rush`. Two
fixed bots never play each other.

Results are cached: a pair folder (either orientation) with a finished `summary.json` is done, so re-running `play`
plays only what is missing. An unfinished folder (a crash or Ctrl-C) is deleted and replayed.

Cost: about 1.5 s per game on one CPU core, 80 games per pair, so about 2 minutes per pair per job (more on a busy
or throttled Mac). The committed 5-player roster (B_250k, s11, champion, heuristic held out, rush) has 9 pairs (the
two fixed bots never meet): roughly 10 minutes at `--jobs 2`. While training runs share the machine, run the parent
itself under `nice -n 19` and pass `--nice 19` (the subprocess default is 10).

## Adding a new checkpoint

```bash
.venv/bin/python tools/league_ladder.py add s12 model:runs/<run>/model_checkpoint_1500000.cleanrl_model --note "..."
.venv/bin/python tools/league_ladder.py play --only s12
.venv/bin/python tools/league_ladder.py fit
```

`add NAME SPEC [--held-out]` appends to the roster and warns when the checkpoint or its sidecar is missing. A new
player costs one pair per existing player (N - 1 pairs), not a full replay. Mark a player `--held-out` only if it will
never be used as a training opponent.

Names may not start with `_` or `.` (`_logs` sits beside the pair folders). Names are cache keys: do not reuse a
name for a different checkpoint. Remove the old player's pair folders first, or pick a new name.

## Protocol

- **Ladder rows**: map seeds 5001-5040, both seats, 80 games per pair (the `play` defaults).
- **Headline comparisons** (for example a stage A1 change against s11, or anything vs the champion): 400 paired
  games, seeds 5001-5200 in both seats, with `tools/evaluate_polybots.py --baseline` for the paired difference. 80
  games give a 95% interval of about +-11 points near 50%; 400 games about +-5.
- Development seeds only: 1-100 and 5001-5200 (`play` refuses others). Seeds 101-600, 1001-1360 and 20000-29999 are
  never used; there is no test pool here.
- Scoring: a win is 1, a timeout (turn or action limit) 0.5, a loss 0. `stopped` games (engine refusal or failure)
  are left out of the fit and counted in `ladder.json`.
- Elo: Bradley-Terry by the MM algorithm on these fractional scores, Elo scale (400 points = 10:1 odds), anchor 1000.
  One virtual draw of every player against the anchor is a weak prior, so a perfect record stays finite (`--prior-draws`).
  Intervals: 200 bootstrap resamples of games within each pair (seed 0), 2.5th-97.5th percentiles.

## Caveats

- **Not canonical.** These are polybots diagnostics on one map type (11x11 Drylands), two players, 20 turns a side.
- **Tribes are not symmetric across orientations.** The learner seat is always Oumaji; the opponent is Bardur when it
  is the champion and otherwise cycles Imperius / Xin-xi / Oumaji with the seed (evaluate_polybots' schedule). So
  "A vs B" and "B vs A" are not the same games, and pairs with the champion as learner have it playing Oumaji (its
  own training tribe is Bardur). Elo here measures strength under that protocol, not tribe-neutral strength.
- **Monuments across checkpoints.** The evaluator builds its encoder from the learner, and can hide monuments from a
  snapshot trained without them but cannot show them to a learner trained without them (that pair fails with
  `CheckpointCompatibilityError`). So a monuments model is always the learner against an older one (e.g. B_250k
  against s11), and in those pairs the older snapshot plays a game where monuments can be built that it never
  saw in training (they are hidden from its observation).
- **Argmax only.** Deterministic policies on fixed seeds: two checkpoints that share most of their weights can give
  correlated games, and the bootstrap over games treats games as independent.
- **Intervals understate uncertainty when a player's every pair has one outcome** (all wins or all losses): the
  bootstrap cannot vary those games. `ladder.md` marks such intervals with `*`.
- **The prior pulls towards the anchor.** With few games, a player's Elo leans towards 1000; with 80 games per pair
  the effect is small (one virtual game against hundreds of real ones).
- **Elo is transitive by construction.** Rock-paper-scissors cycles show up only in the payoff matrix and the minimum
  win rate, which is why both are reported.
- **The cache does not check the protocol.** A finished pair counts as done whatever seeds it was played on
  (`ladder_pair.json` records them). Change the protocol in a fresh `--out` folder.
- The committed roster names `B_250k` by a repository-relative path (`runs/init/...`, git-ignored: link `runs/init`
  from a worktree that has it) and `s11` by an absolute path into the winter worktree.
