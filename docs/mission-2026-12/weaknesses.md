# Weaknesses of B0 / B1 against the champion (evaluator; polybots diagnostic, not canonical)

v1, 2026-12-02 ~21:30 UTC. Data: B0 DEV grid with per-turn traces (`polybots_diag_mission_B0_dev100_20261202`,
seeds 1-100 both seats, 200 games per opponent); B1 and true-fork search (final states only, no traces yet:
`polybots_diag_worlds4_reply_k32_vs_champion_20261202`, `polybots_diag_fair_reply_k32_vs_champion_20261202`).
Traced B1 games are running; v2 adds them. Tool: `tools/mission_loss_analysis.py FOLDER`; traces from `--trace`
(`TRACE_FIELDS` in `tools/evaluate_polybots.py`: cities, kills, explored tiles, units, score of both sides at the
start of each learner turn). "t" = start of our t-th turn. Branch `claude/mission-eval-76a9dd`.

## 1. Army size falls behind by turn 4-6, and that decides the game (top weakness)

Enemy units minus our units, B0 vs argmax champion:

| Outcome | n | gap t=4 | gap t=6 | gap t=8 |
|---|---:|---:|---:|---:|
| loss | 157 | +1.3 | +2.2 | +3.6 |
| timeout | 28 | +0.5 | -0.2 | -0.3 |
| win | 15 | +0.1 | -1.5 | -2.7 |

Outcome by the gap at t=6: champion ahead by >=2 units in 106/200 games -> **0% win, 97% loss**; gap <=0 in 58
games -> 22% win, 41% loss. Same against champion:sample (gap >=2 in 94/200: 2% win; gap <=0: 31% win, 11% loss).
Our unit count plateaus at ~3.3 from t=6 in losses while the champion's grows 5.4 -> 7.1 -> 9.5 -> 11.9 (t=6..12).
Cities are still even at t=6 in losses (2.1 vs 2.3), so this is production/spending, not land.

## 1b. Hoarding or income? Neither early. B0 never researches after turn 1 (added v1.1, ~22:00 UTC)

Data: `polybots_diag_mission_B0_spend_20261202` (B0 vs champion and champion:sample, seeds 1-100, both seats; same
400 outcomes as the grid), `spend` per learner turn = stars at the start, stars unspent at EndTurn, moves by kind.
Means per turn, B0 vs argmax champion:

| Outcome | turns | stars at start | stars unspent | trains | builds | research |
|---|---|---:|---:|---:|---:|---:|
| win (15) | t0-2 / t3-5 / t6-9 / t10+ | 4.9 / 5.6 / 8.2 / 11.0 | 1.6 / 1.0 / 2.6 / 3.8 | 0.5 / 1.5 / 1.8 / 2.8 | 0.6 / 1.1 / 0.5 / 0.0 | 0.33 / 0 / 0 / 0 |
| loss (157) | same | 5.1 / 5.2 / 7.7 / 10.3 | 1.3 / 1.4 / 2.6 / **6.0** | 0.5 / 1.1 / 1.8 / 1.8 | 0.6 / 0.9 / 0.5 / 0.1 | 0.33 / 0 / 0 / 0 |
| timeout (28) | same | 4.9 / 5.3 / 8.0 / 15.2 | 1.4 / 0.8 / 1.1 / **8.3** | 0.4 / 1.2 / 2.2 / 2.8 | 0.7 / 1.2 / 0.6 / 0.2 | 0.33 / 0 / 0 / 0 |

- **Early (t0-5): not hoarding, not income.** We spend all but ~1-1.4 stars a turn and income is the same in wins and
  losses (~5 stars). Units trained by t5: 4.9 in losses vs 5.8 in wins, a small gap. The t=6 army gap (+2.2) is
  therefore mostly **our units dying** (champion kills 1.9 of ours by t6 in losses) plus the champion out-producing
  us. We cannot see the champion's stars, so its income is not measured.
- **Late (t10+): hoarding.** In losses we end turns with 6.0 unspent stars (8.3 in timeouts, 8.9 vs sample) while
  training under 2 units a turn: stars pile up when the army is gone or cities are lost.
- **Tech: B0 researches exactly one tech, on turn 1, in 399 of 400 games (one game: 2).** Research moves are legal
  and mapped (`tools/arena_bot.py` maps every tech but diplomacy), so this is a policy habit: no archers, riders,
  defenders or upgrades all game, only the starting unit line. Likely a big lever for unit quality (kill ratio 0.23).

## 2. We lose the fights: kill ratio 0.23 in losses, 0.30 in timeouts

| B0 vs champion | kills ours | kills theirs | ratio |
|---|---:|---:|---:|
| loss (157) | 4.0 | 17.6 | 0.23 |
| timeout (28) | 9.1 | 30.3 | 0.30 |
| win (15) | 2.8 | 4.0 | 0.70 |

Even our wins have ratio < 1: we win by a fast capital strike (wins end at turn 8.3 on average), not by trading.
B1 and the true-fork search have the same profile (loss ratios 0.25 / 0.27): search adds fast wins, not trades.

## 3. Expansion stalls at ~2.4 cities; the champion keeps growing and takes ours

Cities (ours / theirs) in losses: t=4 1.6/1.6, t=8 2.4/2.8, t=12 2.3/4.0, t=19 1.8/4.7. Only 62% of losses ever
reach 3 cities (at t=7.3). We fall behind on cities in 97% of losses, first at t=7.9; our first city falls at
t=13.5 on average. In timeouts we hold 3.2-3.9 cities but lose units 3:1.

## Smaller findings

- **Timeouts are not near-wins.** Against the argmax champion we are ahead on score at the end of 1 of 28 timeouts
  (cities ahead in 13, behind in 13); against champion:sample 3 of 107. Counting timeouts as draws (Elo) flatters us.
- **Exploration is not the gap.** Explored tiles at t=4: 77 (loss) vs 81 (win); t=6: 94 vs 104. The difference shows
  after the army falls behind, so it looks like a consequence.
- **Seat.** Plain B0 barely depends on seat (champion 8% / 7%, champion:sample 17% / 14%, rush 97% / 99%). The
  searches do: B1 16% / 10%, true-fork K=32 36% / 22%. v2 checks by turn where seat 2's search loses.
- **Losses come late.** B0 losses end at turn 14.7 (mostly 12-18), though decided by the t=6 army gap.
- **B0 vs B0 is not 50%.** The learner side beats the same checkpoint as `snapshot:` 60.5% (W 121 / L 49 / T 30;
  seat 1 65%, seat 2 56%), both sides argmax with the same seat wrapper; cause not found yet. So "win rate vs B0 >= 50%"
  is an easy guard: compare a candidate with B0's own 60.5% on the same games (paired), not with 50%.

## 2. B1 (search) vs champion: same failure, search does not fix the economy (added 2026-12-02 ~23:35 UTC)

Source: `polybots_diag_mission_B1_grid_20261202` (seeds 1-50, both seats, traced; polybots diagnostic, not canonical).
B1 vs champion 13% (W13/L74/T13; seat 1 16%, seat 2 10%), paired vs B0 +6.0 +- 4.0 (n=100).

- Unit gap unchanged: in losses own units 3.4 vs enemy 5.4 at t6, 3.7 vs 7.3 at t8 (B0: same shape).
- Kill ratio in losses 0.25 (B0 0.23). Search picks better turns tactically only at the margin.
- Economy: B1 trains **4.4 units by t5 in losses** (B0 4.9), researches ~1 tech per game, and sits on
  **8.6 unspent stars per turn from t10** in losses (4.7 in wins). Same single-research habit as B0: the search
  only reorders the policy's own candidate turns, so it inherits the policy's build order.
- Seat 2 is weaker for the search (10% vs 16%), as before; vs snapshot:B0 it is 62/66 (no seat-2 deficit there).

Implication: the gain from search is tactical and small (+6 points); the army/tech gap at t5-t8 needs a policy change
(RL reward, imitation of the champion's build order, or a scripted opening), not more search.

## 3. Timeouts vs champion:sample: f2 and B0 (added 2026-12-03 ~02:00 UTC; existing episodes only)

Sources: f2 `polybots_diag_worlds4_f1_champvalue_mix_vs_sample_20261202` (seeds 1-50) +
`polybots_diag_mission_f2_vs_sample_51_100_20261203`; B0 `polybots_diag_mission_B0_dev100_20261202` (same 200 games).
Polybots diagnostic (not canonical).

| At the turn cap | f2 (106 timeouts / 200) | B0 (107 / 200) |
|---|---:|---:|
| Cities: ahead / level / behind | 28 / 16 / 62 | 30 / 18 / 59 |
| Mean cities, ours vs theirs | 2.88 vs 3.80 | 2.90 vs 3.77 |
| Kills, ours vs theirs | 11.0 vs 25.7 | 8.9 vs 26.9 |
| Enemy down to 1 city | 7 | 4 |
| Ahead on cities and enemy at most 2 cities | 16 | - |
| Units, ours vs theirs (B0 trace, turn 19) | not recorded | 4.3 vs 14.8; ahead in 8, behind in 98 |
| Score ahead (B0 trace) | not recorded | 3 of 107 |

- Timeouts are mostly slow losses, not near-wins: B0 is behind on units in 98 of 107 at the cap (4.3 vs 14.8) and
  behind on score in 104. f2's end cities and kills look the same (behind on cities in 62 of 106).
- Paired: on f2's 106 timeouts B0 won 9, lost 36, timed out 61. On B0's 107 timeouts f2 won 28, lost 18, timed out 61.
  f2's gain over B0 is partly turning B0 timeouts into wins, but it also turns some of B0's losses into timeouts.
- Not recorded in any existing episode: whether we saw the enemy capital, its distance from our nearest unit, and
  turns since we were last in striking range. f2 (35b4bc9) logs only end cities and kills; B0's trace has cities,
  units and score but no capital fields. Adding them means a trace field and replays: minutes for B0 on the Mac;
  ~1 VM-hour for f2's 106 timeouts (the games are deterministic, so a replay reproduces them).

Answer: no sizeable set of timeouts that a late capture push would convert. At most about 16 of 200 f2 games
(8%) are ahead on cities with the enemy at 2 cities or fewer, only 7 have the enemy down to its capital, and in the
B0 games the enemy's army is three times ours at the cap. A late push can't win those; the army gap from turn 5 to 8 is what has to close.

## 4. f2+two-ply losses vs the argmax champion (added 2026-12-03 ~08:15 UTC)

Source: 20 of the 52 losses in search's `polybots_diag_worlds4_f2_twoply_vs_champion_20261203` (seeds 1-50; 10 per
seat), replayed on polyai-eval with the frozen code (5b81238) plus read-only hooks: the evaluator's traced
`play_game` and a log of every candidate set the search scored (scratchpad `lossrun/traced_search.py`).
**20/20 replays reproduce the original games exactly.** 549 plans logged. Polybots diagnostic (not canonical);
the search is champion-modelled.

Per-turn means (start of our turn t, 20 losses):

| t | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| own units | 2.0 | 2.8 | 3.8 | 4.1 | 4.6 | 4.4 | 2.6 |
| enemy units | 2.6 | 3.6 | 5.4 | 7.0 | 8.7 | 11.2 | 12.4 |
| own / enemy cities | 1.0 / 1.0 | 1.5 / 1.6 | 2.3 / 2.2 | 2.6 / 2.8 | 3.0 / 3.1 | 2.9 / 3.4 | 2.5 / 4.0 |
| kills ours / theirs | 0 / 0 | 0.2 / 0.6 | 1.0 / 1.8 | 2.4 / 4.6 | 3.4 / 8.2 | 4.4 / 12.3 | 5.2 / 17.1 |
| search's chosen score (-30 loss .. 100 win) | 58 (t2) | 57 | 43 | 28 | 7 | -16 | -22 |

When it turns:
- **Army gap first** (unit gap >= 2 at t5.5 on average, by t6 in 15/20; >= 4 at t9.2). Cities stay level until
  t8-t10 (behind on cities first at t7.4; first city lost t12.1, in 16/20).
- **Kill trades go bad from t6-t8**: their kills 4.6 vs our 2.4 at t8, 12.3 vs 4.4 at t12 (final kill ratio 0.3).
- Missed captures are not the problem: a capture was proposed but not chosen in 1 of 20 games (2 of 549 plans).
- Stars are not hoarded early (unspent 0.9-2.4 at t2-t8); income is low (3.8 stars at t2). We train 0.4-0.9 units
  per turn at t2-t4 and 1.9-2.5 from t8.

Was the right move among the candidates?
- **Never proposed: more units early, and tech.** At t2-t5 the best candidate in the pool trains only 0.1-0.2 units
  more than the chosen one (pool max 0.56 / 1.24 / 1.03 / 1.48 at t2-t5): the 32 candidates are all B0-like turns.
  Research: 85% of turn-1 plans research once; from t2 on, **no candidate researches in 94-100% of plans**
  (never more than one tech in 16/20 games).
- **Proposed but not chosen: more aggressive turns.** In 215 of 549 plans some candidate attacked more than the
  chosen one (Build 121, Train 59, Research 33): the search prefers the quieter turn.
- **The critic does not see it coming**: the chosen score stays high (57 at t4, 43 at t6) while the army gap opens,
  and only drops below 0 at t12, after the trades are lost. 117/549 plans kept B0's own turn; ~20 unique candidates
  per plan from t4.

Top 3 fixable patterns:
1. **Early army (t2-t6)**: we fall 1.6-2 units behind by t6 and the candidate pool never contains a turn that trains
   more. Fix: macro candidates that train every turn (all-in production / spend-down), and a critic or bonus that
   values unit count at t4-t8.
2. **Single tech**: no research after turn 1 in almost every plan. Fix: research-line candidates (e.g. the tech that
   unlocks the next unit or roads) and RL/imitation targets for research decisions.
3. **Late, optimistic value**: the search scores losing positions as winning until t10-t12, so it doesn't change
   course while the army gap and kill trades turn. Fix: train the critic on positions from these games (army gap at
   t6-t8 vs outcome), or score with army and kill differences at t4-t10.
