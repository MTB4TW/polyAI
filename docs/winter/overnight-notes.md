# Winter overnight notes (Dec 11, 2026)

Working notes for the 10am summary. Every number is a polybots diagnostic, not canonical.

## Setup timeline

- 02:30 Bot cut to 1 worker. Run A (coach_s11_1500k continued, s11 recipe, no anchor, LEVEL_UP 1, STAR_HOARD 0.05 above
  8, GIANT 5) launched on CPU: about 40 steps/s, PPO update 26-50 s per 1,024 samples.
- 02:50 Mac GPU (MPS, AMD on the Intel i9) tried: update about 10 s per 1,024, run A about 70 steps/s alone.
- 03:15 Run B (the winter features, `cluster/winter/long_b.sh`) launched on the GPU. Two runs on the GPU slowed each other
  badly (A fell to 16-23 steps/s), and 16 envs per run was slower, not faster. Final layout from 03:30: B alone on the
  GPU (about 40 steps/s), A on CPU at nice 15 (about 30 steps/s). Both restarted from 0 at that point.

## 05:13 check-in: 250k checkpoints

Both runs healthy (A 265k, B 283k steps).

Run B training metrics (W&B `metrics/...`, first 20% of logged iterations vs last 20%, about 10 games per iteration):

| metric | early | recent |
|---|---|---|
| monuments built per game | 0.43 | 0.53 |
| giants gained per game | 0.026 | 0.047 |
| giant damage per game | 0.13 | 0.28 |
| riders trained per game | 10.9 | 10.3 |
| warriors trained per game | 2.5 | 3.9 |
| archers / defenders / knights trained per game | 0.11 / 0.02 / 0.003 | 0.04 / 0.05 / 0.009 |
| stars unspent at turn end (mean) | 2.7 | 3.2 |
| stars spent per game | 58 | 64 (tech 7.7 -> 10.8) |
| roads per game | 0.10 | 0.18 |
| explorers per game (late, after 85% revealed) | 2.0 (0.39) | 2.1 (0.42) |
| city level max | 2.91 | 3.05 |
| training win rate (league + rush mix) | 0.47 | 0.38 |

Against the champion (argmax), Oumaji, dev seeds 5001-5040, both seats, 80 games each, argmax policy
(`outputs/polybots_diagnostics/winter_*_vs_champ_oumaji_dev5001_40`):

| | s11 (start) | A 250k | B 250k |
|---|---|---|---|
| win rate | 23.7% | 25.0% | 28.7% |
| paired vs s11 | | +1.2 +- 6.0 | +5.0 +- 6.1 |
| monuments per game | 0.01 | 0.01 | 0.76 |
| giants per game | 0.00 | 0.00 | 0.05 |
| city levels by turn 15 | 2.75 | 3.26 | 4.65 |
| cities by turn 10 | 2.21 | 2.30 | 2.54 |
| units lost per game | 12.3 | 13.3 | 15.4 |
| exposed moves per game | 10.6 | 12.6 | 13.8 |

Reading: after 250k steps (about 2 hours) B builds monuments in most games, levels its cities much faster (4.65 vs
2.75 by turn 15) and wins slightly more (not significant). Riders still dominate the unit mix; the diversity reward
pays little so far (0.02 per game). The movement penalty has not reduced exposed moves yet (B makes more and loses more
units, partly because its games are longer). Explorer waste fires about 0.4 times per game: the penalty applies to the
explorer chosen as a city level-up reward.

Pitfall found: `tools/evaluate_polybots.py` defaults to Bardur; these checkpoints train as Oumaji. A first run without
`--learner-tribe oumaji` gave s11 0/80 and was thrown away.

## 07:13 check-in: 500k checkpoints

Both runs healthy (A 633k at about 46 steps/s, B 618k at about 45; A sped up once the 05:13 evaluations ended).

Same diagnostic (champion argmax, Oumaji, dev seeds 5001-5040, both seats, 80 games each, argmax):

| | s11 | A 250k | A 500k | B 250k | B 500k |
|---|---|---|---|---|---|
| win rate | 23.7% | 25.0% | 12.5% | 28.7% | 20.0% |
| paired vs s11 (pts) | | +1.2 +- 6.0 | **-11.2 +- 5.6** | +5.0 +- 6.1 | -3.8 +- 5.7 |
| monuments per game | 0.01 | 0.01 | 0.01 | 0.76 | 0.85 |
| giants per game | 0.00 | 0.00 | 0.01 | 0.05 | 0.10 |
| city levels by turn 15 | 2.75 | 3.26 | 3.36 | 4.65 | 4.19 |
| cities by turn 10 | 2.21 | 2.30 | 2.40 | 2.54 | 2.70 |
| units lost per game | 12.3 | 13.3 | 16.4 | 15.4 | 15.8 |
| exposed moves per game | 10.6 | 12.6 | 14.2 | 13.8 | 14.8 |

Reading: both runs dropped against the champion between 250k and 500k, A by about two standard errors. This is the
drift Devin saw in the coach v1 no-anchor runs (peak early, then drift), even though the champion is half of the
league's scripted games (POLYVISION_COMBAT_LEAGUE_SCRIPTED=champion_polybots, prob 0.5). B keeps its behaviour changes
(monuments up to 0.85, giants doubled to 0.10, more cities by turn 10) while losing less than A, so the winter terms are
not what is hurting. Units lost and exposed moves keep rising in both runs: the movement penalty is not winning against
the rest of the reward yet. 40 seeds is small; the 10am summary should treat B 250k as the best checkpoint so far and
say that more time has not helped yet on this measure.

## 09:17: 750k checkpoints

A 1.01M steps, B 0.96M. Same diagnostic: A 750k 23.8% (+0.0 +- 5.6 vs s11; monuments 0.04, giants 0.00, city levels
by turn 15 3.62, units lost 12.7, exposed moves 12.6). B 750k 11.2% (-12.5 +- 6.0; monuments 0.62, giants 0.09, city
levels 3.17, units lost 14.9, exposed moves 13.5). A's 500k dip recovered; B kept falling.
