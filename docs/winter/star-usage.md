# Star usage by turn (polybots diagnostic, not canonical)

Kevin's question: are they using up most of their stars even toward the later game stages?

## Short answer

Early on, yes. Late in the game, no, and the newer runs hoard more.

- **Turns 1-10:** all three checkpoints spend about 75-82% of the stars they have and end the turn with 1-2 stars.
  This part looks healthy.
- **Turns 11-20:** spending drops. s11 still spends 54-60% and ends with 3-4 stars. Run A 750k ends turns 16-20
  with 7.9 stars on average, and 48% of those turns end at 8 or more (the STAR_HOARD threshold). Run B 750k is the
  worst: 7.5 stars left in turns 11-15 and 15.6 in turns 16-20, with 61% of late turns ending at 8 or more. Income
  stays at about 5 a turn, so this is unspent income, not a lack of stars.
- **Where the stars go:** about 80% go to units after turn 5. Tech gets 22% in turns 1-5, then little. Buildings
  get about a third early and close to nothing late. Roads are almost never bought (3% in one bucket for B), and
  unit upgrades never.
- **Late turns are nearly all lost games.** Wins against the champion come early (s11's wins end by own turn 12,
  A's by 14, B's by 14). So "late game" here means "losing, with the champion closing in". B's late hoard comes from
  those losing games: in its last two turns before a loss it holds 10.8 stars on average (50% of those turns at 8
  or more), stars that could have been units.
- **Turn cap off (50 turns per side):** the cap barely matters against the champion. 120 games, and only one went
  past own turn 20 (an s11 loss at turn 21). None hit the 50-turn limit. Mean game length was 12.0 (s11), 13.3
  (A 750k) and 13.8 (B 750k) own turns. Win rates: s11 25.0%, A 22.5%, B 12.5% (40 games each). That is close to
  the 20-turn runs on seeds 5001-5040, which covered more games (23.8%, 23.8%, 11.3%).

One caution: all three checkpoints were trained with a 20-turn horizon. Hoarding that grows as turn 20 gets closer could be a horizon effect (stars left when the episode ends cost nothing
in training) as much as a losing-position effect. These games can't separate the two, because nearly every long
game is a lost game.

## Tables

Seeds 5001-5020, both seats, learner Oumaji, argmax, against `champion_polybots`, 50-turn limit per side.
"share spent" is the total spent divided by the total stars on hand (stars at turn start plus stars gained during
the turn), pooled over the bucket. "ends with >= 8" is the share of turns that end with 8 or more stars. The last
column gives the share of the bucket's spending that went to each category, in %.

### s11 (coach v1 modal s11 1.5M)

40 games: 10 won, 30 lost, 0 hit the turn limit; mean game length 12.0 own turns (longest 21).

| own turns | turns seen | stars at start | income | spent | stars left at END_TURN | share spent | ends with >= 8 | cities | unit / tech / build / road / upgrade / other |
|---|---|---|---|---|---|---|---|---|---|
| 1-5 | 199 | 4.9 | 3.5 | 4.7 | 1.0 | 82% | 1% | 1.2 | 45 / 22 / 34 / 0 / 0 / 0 |
| 6-10 | 169 | 6.7 | 5.3 | 5.2 | 2.0 | 72% | 7% | 2.1 | 82 / 2 / 16 / 0 / 0 / 0 |
| 11-15 | 99 | 7.8 | 5.1 | 4.8 | 3.2 | 60% | 11% | 2.3 | 82 / 5 / 12 / 0 / 0 / 0 |
| 16-20 | 22 | 8.7 | 4.7 | 5.0 | 4.2 | 54% | 14% | 2.3 | 72 / 26 / 2 / 0 / 0 / 0 |
| 21-30 | 1 | 7.0 | 3.0 | 3.0 | 4.0 | 43% | 0% | 2.0 | 100 / 0 / 0 / 0 / 0 / 0 |

### Run A 750k

40 games: 9 won, 31 lost, 0 hit the turn limit; mean game length 13.3 own turns (longest 20).

| own turns | turns seen | stars at start | income | spent | stars left at END_TURN | share spent | ends with >= 8 | cities | unit / tech / build / road / upgrade / other |
|---|---|---|---|---|---|---|---|---|---|
| 1-5 | 200 | 5.0 | 3.6 | 4.8 | 1.0 | 82% | 0% | 1.2 | 43 / 21 / 35 / 0 / 0 / 0 |
| 6-10 | 186 | 6.6 | 5.5 | 5.4 | 1.6 | 77% | 2% | 2.2 | 73 / 9 / 18 / 0 / 0 / 0 |
| 11-15 | 123 | 8.7 | 5.4 | 4.4 | 4.4 | 50% | 20% | 2.3 | 79 / 13 / 8 / 0 / 0 / 0 |
| 16-20 | 33 | 12.3 | 5.0 | 4.5 | 7.9 | 36% | 48% | 2.7 | 85 / 11 / 4 / 0 / 0 / 0 |

### Run B 750k (+monuments_v1)

40 games: 5 won, 35 lost, 0 hit the turn limit; mean game length 13.8 own turns (longest 20).

| own turns | turns seen | stars at start | income | spent | stars left at END_TURN | share spent | ends with >= 8 | cities | unit / tech / build / road / upgrade / other |
|---|---|---|---|---|---|---|---|---|---|
| 1-5 | 200 | 5.1 | 3.6 | 4.9 | 1.2 | 81% | 0% | 1.2 | 42 / 24 / 34 / 0 / 0 / 0 |
| 6-10 | 192 | 6.6 | 5.2 | 5.4 | 1.8 | 75% | 5% | 2.1 | 67 / 13 / 19 / 0 / 0 / 0 |
| 11-15 | 139 | 11.1 | 5.7 | 4.4 | 7.5 | 37% | 40% | 2.3 | 82 / 3 / 12 / 3 / 0 / 0 |
| 16-20 | 28 | 18.1 | 3.6 | 2.5 | 15.6 | 14% | 61% | 2.0 | 86 / 0 / 14 / 0 / 0 / 0 |

### Wins and losses split (turns 11 and later)

| checkpoint | games | own turns | turns seen | stars left at END_TURN | ends with >= 8 |
|---|---|---|---|---|---|
| s11 | won | 11-15 | 3 | 4.3 | 33% |
| s11 | lost | 11-15 / 16-21 | 96 / 23 | 3.2 / 4.2 | 10% / 13% |
| A 750k | won | 11-15 | 9 | 10.4 | 56% |
| A 750k | lost | 11-15 / 16-21 | 114 / 33 | 4.0 / 7.9 | 17% / 48% |
| B 750k | won | 11-15 | 8 | 8.4 | 38% |
| B 750k | lost | 11-15 / 16-21 | 131 / 28 | 7.5 / 15.6 | 40% / 61% |

## Method

- `tools/star_usage.py` runs `tools/evaluate_polybots.py`'s own `main()`, with the same flags, and wraps only its
  `play_game`. A recorder sits in front of the learner seat. At every learner decision it reads the learner's own
  view (the `stars` scalar and its own cities, through `tools/coach_metrics.own_cities`) and the move it picked. It
  never changes a move, so the games are exactly the evaluator's games.
- Stars spent: at each decision, a drop in stars since the previous decision counts as spent by the previous move,
  in that move's category. Train is unit, Research is tech, a road Build (improvement 3) is road, any other Build is
  build, Upgrade is upgrade, and everything else is other. A rise counts as gained (ruins, captures, city rewards).
  Income is the stars at turn start minus the stars left at the previous END_TURN.
- The evaluator's 200-decision cap sometimes ends a turn by itself (10 / 9 / 5 turns out of about 490 / 542 / 559).
  On those turns the last move's cost is not seen, so stars left is a little high.
- Command (each checkpoint ran in parallel at nice 10):

      PYTHONPATH=/Users/kevinlai/engine-fast-patched KEVINZ_BOT_SRC=/Users/kevinlai/repos/kevinz-bot/src \
      nice -n 10 .venv/bin/python tools/star_usage.py --tag s11 --model-path MODEL --learner-tribe oumaji \
        --opponents champion_polybots --seed-start 5001 --seeds 20 --max-turns 50 \
        --output-root outputs/polybots_diagnostics/star_usage/evals \
        --eval-id star_usage_s11_vs_champ_oumaji_dev5001_40_t50
      .venv/bin/python tools/star_usage.py --aggregate outputs/polybots_diagnostics/star_usage/*.jsonl

- `--max-turns 50` is the evaluator's own game limit, separate from the checkpoint's 20-turn encoder horizon
  (`config.json`: `max_turns` 50, `encoder_horizon` 20). Past turn 20 the encoder sees its turn input capped at the
  horizon. I did not check what the encoder shows past turn 20, because only one game got there. This needed no
  change to `polybots_env.py`.
- Files: rows `outputs/polybots_diagnostics/star_usage/{s11,A750k,B750k}.jsonl` (one row per learner turn),
  bucket summaries `*.summary.json`, and the evaluator folders, with win rates and game lengths, under
  `outputs/polybots_diagnostics/star_usage/evals/`.
- Checkpoints: s11 = `runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model`. A 750k and B 750k = the
  copies in `.worktrees/winterB/runs/diag/{A750k,B750k}/model_checkpoint_750000.cleanrl_model`.
- 40 games per checkpoint is small. Late buckets hold only 22-33 turns, so treat the late numbers as rough.
