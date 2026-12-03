# Leaderboard (polybots diagnostic, not canonical)

Maintained by the evaluator only (branch `claude/mission-eval-76a9dd`). Updated 2026-12-03 ~08:20 UTC (phase 3).

**Primary metric (phase 3, `mission/plan-phase3.md`): win rate vs `champion_polybots` (argmax).** Disclosure:
every search agent below models this opponent with the champion's own network (reply model, and half of f2's
value score), i.e. it is champion-modelled / white-box; plain policies are not. Robustness checks:
`champion_polybots:sample`, `snapshot:B0` (compare with B0's own 60.5% as learner, not 50%) and rush (guard >= 95%).
W/L/T are shown separately; runtime is per learner turn (hard limit for finalists: 30 s per turn on one core).
DEV: Oumaji, map 1, 11x11, 20 turns, argmax, both seats; search agents seeds 1-50, plain 1-100. Seeds 101-600 are
fog-critic training seeds (not replications); DEV-2 replications use 5001-5200 (certified, README).
Fair = plays from our own view only (no hidden state).

| Rank | Agent | Kind | **vs champion** (W/L/T; champion-modelled) | vs champion:sample (W/L/T) | vs snapshot:B0 (W/L/T) | vs rush | Runtime per turn | Evaluation |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | **f3** = f2+two-ply (search-f3, 5b81238): f2 + `--two-ply` | search, fair, champion-modelled | **29%** (29/52/19), seeds 1-50; paired vs f2 +11 +- 5.3, vs B0 +22 +- 5.0 | 38% (38/14/48), seeds 1-50; vs f2 +9 +- 5.5 | pending (search-57) | pending (search-52 rush guard) | mean 12.7 s (champion runs) / 16.3 s (sample); **44 of 100 champion games and 66 of 100 sample games had a turn > 30 s** (max 175 s), measured on loaded VMs (9 procs on 8 cores) without a deadline | search's `polybots_diag_worlds4_f2_twoply_vs_{champion,sample}_20261203`; seeds 51-100 and DEV-2 running. Evaluator audit: 20 of its champion losses replayed, 20/20 identical (`polybots_diag_mission_f2twoply_loss_traces_20261203`). Guards still pending. |
| 2 | f2 (search-f2, 35b4bc9): sampled-world search K=32 W=4 + champion-value mix | search, fair, champion-modelled | **18%** (18/58/24), seeds 1-50; vs B0 +11.0 +- 4.2 | 27% (54/40/106), seeds 1-100; vs B0 +11.5 +- 3.6; DEV-2 5001-5100 23.5% | 73% (73/14/13; B0 own 63% on these seeds) | 100% | mean 7.5 s (per-game average; max single turn not recorded) | `polybots_diag_worlds4_f1_champvalue_mix_vs_{champion,sample}_20261202`, `polybots_diag_mission_f2_*_2026120{2,3}`; replay audit 4/4 |
| 3 | B1: B0 + sampled-world search K=32 W=4 | search, fair, champion-modelled | 13% (13/74/13), seeds 1-50; vs B0 +6.0 +- 4.0 | 18% (18/26/56); vs B0 +0.0 +- 4.7 | 64% (64/17/19) | 98% (98/0/2) | ~4-12 min per game on polyai-eval (8 workers) | `polybots_diag_mission_B1_grid_20261202`, `polybots_diag_mission_B1_vs_sample_20261202` |
| 4 | B0: `oumaji_s1` final (6.83M) | plain policy | 7.5% (15/157/28), seeds 1-100 | 15.5% (31/62/107) | 60.5% (121/49/30, self) | 98% (196/3/1) | < 0.1 s | `polybots_diag_mission_B0_dev100_20261202` |
| - | m1 (rl-06): B0 fine-tuned on research/train decisions from two-ply teacher games | plain policy | DEV 11.5% (seeds 1-100; +4.0 +- 2.4 vs B0); **DEV-2 5001-5100: 8.0% (16/164/20), -0.5 +- 2.5 vs B0** | DEV 19.0% (+3.5 +- 3.0); **DEV-2 15.5% (31/63/106), -3.5 +- 3.0** | 63% (B0 own 63%; 0) | 96% (-1 +- 2.2) | < 0.1 s | rl's `polybots_diag_macro_m1_*_20261203`; evaluator's `polybots_diag_mission_m1_dev2_vs_champions_20261203` (paired with B0's DEV-2 games). DEV gains do not replicate on DEV-2 (signs flip): not adopted as a plain policy. Stage 2 (m1 inside f2+two-ply) pending |
| - | rl-00 @4M (`oumaji_searchimit_s1`) | plain policy | 3.0% (6/171/23) | 10.0% (20/67/113) | 45.5% (91/58/51) | 92.5% (fails guard) | < 0.1 s | `polybots_diag_mission_rl00_4m_dev100_20261202` |
| withdrawn | f2+ens2 (value-cand-01) | search | 18% (18/59/23); vs f2 +0.0 +- 3.8 | 32% (63/30/107); vs f2 +4.5 +- 3.5; DEV-2 -1.0 +- 3.3 | 66% (66/18/16); vs f2 -7 +- 4.8 | 100% | as f2 | value's `polybots_diag_value_*_20261203` |
| - | `oumaji_vs_champion_s1` 2M / final (run 2) | plain policy | 6% / - | - | 46% / 23% | 92% / 67.5% | < 0.1 s | `polybots_diag_oumaji_vs_champion_2m_*_20261201` |

**Two-ply reproducibility (08:20Z Dec 3).** Batched two-ply follow-up turns (c2b243b, in fd155b9 and later) round floats differently from the sequential 5b81238 code, so about 1 game in 4 diverges (imitation's control: 38/50 games identical); `POLYAI_TWOPLY_SEQUENTIAL=1` restores the 5b81238 games exactly (search). The f3 pairings above (5b81238) and any pairing between batched and sequential two-ply runs **hold in expectation, not game for game**. Same code on different VMs is bit-identical: f3 at fd155b9 on x5 vs polyai-value, 3/3 games with every move and score equal; 5b81238 on polyai-eval vs search's VMs, 20/20 (loss replays). f2 and B0 are unaffected. Finals: every two-ply finalist runs one batched commit, and two-ply results are paired only with runs of that same code.

Not deployable (read hidden state, ORACLE): true-fork K=32 + two-ply 48% (seeds 1-25), + one more cycle 56%;
true-fork K=32 29%, K=64 32%; full oracle K=64 40% vs champion.

Turn limit (user question, eval-08): B0's 20-turn timeouts are slow losses: at 30/50 turns vs sample they end
6 W / 77 L / 24 T and 8 W / 97 L / 2 T; vs champion all become losses. Past turn 20 the policy is out of
distribution (encoder horizon 20). Keep 20 turns.


## Phase 4 (Dec 3, 17:55-20:50Z): health tactics; no new finalist (polybots diagnostic, not canonical)

- H0 baseline (eval-13): f3 on DEV 1-100, both seats, vs the argmax champion, 25.0% (200 games, traced). f3 takes 82% of
  kill opportunities; 39% of its attacks are losing trades (the champion's: 5%, mostly ranged archers). Folder
  `polybots_diag_mission_h0_f3base_dev_1_100_20261203`.
- Screens vs that baseline (paired, +-1 SE): H1 T6 -2 +- 3, T12 -4 +- 5, losing-trade masks -8 to -10; H2 fog critic v2
  -5.7 +- 7.3, champion weight 0.75 -1.8 +- 4.5, HP material -7.2 +- 4.2; imitation's forced-archery arm -26 to -32.
- TK kill_only (every candidate takes a kill its attacker survives): DEV +4.5 +- 3.8 (200 games; audit-fair range
  +2.5..+7.0); **DEV-2 (ad11836, 400 champion games) -5.2 +- 2.5 (22.8% vs f3 28.0%)**; vs sample +5.0 +- 4.6, snapshot:B0
  -1.0 +- 4.4, rush 97% (-2.0 +- 1.4). Fails the pre-registered rule (DEV-2 > 0): not a finalist. Timed check 0/50 games
  over 30 s for TK and f3. Folders `polybots_diag_mission_h0_{f3dev2,tkdev2}_vs_*`, `..._h0_{tk,f3}timed_dev2_*`.
- **The deliverable stays f3 (mission-safe-f3, 1b4651d)** with its held-out result above (21.0% vs the champion, 1000 games).

## Finals (held-out, Dec 3; full report: mission/finals.md)

Polybots diagnostic (not canonical); champion-modelled (white-box) for f2/f3. Held-out seeds 20001-20500 vs the champion, 20001-20100 robustness, both seats.

| Agent | vs champion (1,000 games) | vs sample | vs snapshot:B0 | vs rush | Turns > 30 s | Held-out Elo |
|---|---|---|---|---|---|---|
| **f3** (1b4651d, timed) | **21.0%** (210/596/194); vs f2 +4.2 +- 1.6, vs B0 +12.8 +- 1.5 | 31.0% (62/46/92) | 72.5% (145/31/24) | 99.0% | 0 games of 1,600 (slowest 27.6 s) | 1153 (1132-1177) |
| f2 (35b4bc9) | 16.8% (168/645/187); vs B0 +8.6 +- 1.4 | 28.5% | 67.5% | 98.5% | untimed | 1118 (1093-1143) |
| B0 | 8.2% (82/802/116) | 18.0% | 59.5% | 97.0% | - | 1000 (anchor) |

Champion 1301, champion:sample 1097. No claim of beating the champion holds. f3 is the strongest agent (+4.2 over f2 vs the champion) but lost ~5 points from DEV (selection).

## Time per game and per turn (f2, polybots diagnostic)

From `duration_seconds` in f2's 200 DEV games (polyai VM, 1 thread per game, 4 games in parallel; the time includes
the opponent's moves, which are a small share): **mean 118 s per game (max 416 s); per learner turn, averaged over
each game, mean 7.5 s, worst game 20.8 s.** On the loaded Mac (4 audit games): 14.4 s per turn on average, max 19.0 s.
The single slowest turn is not measured: the f2 code is frozen at 35b4bc9 and records only game durations.

## Ratings

Generated by `tools/mission_ratings.py` (names: `mission/agents.json`). Games against `snapshot:` opponents are left out of the Elo fit: the learner seat beats the same checkpoint 60.5%, which would inflate any learner. 

Bradley-Terry Elo (DEV seeds 1-100; timeout = draw; B0 = 1000; 95% bootstrap over map seeds, 300 resamples; 2700 games, games against snapshot: opponents left out of the fit). Polybots diagnostic (not canonical).

| Agent | Elo | 95% interval | Games |
|---|---:|---|---:|
| champion | 1292 | 1253 to 1330 | 900 |
| f2+ens2 | 1126 | 1090 to 1166 | 400 |
| f2 | 1103 | 1065 to 1136 | 400 |
| champion:sample | 1058 | 1033 to 1092 | 900 |
| B1 | 1040 | 991 to 1091 | 300 |
| B0 | 1000 | 1000 to 1000 | 600 |
| rl-00@4M | 941 | 904 to 978 | 600 |
| polybots_az_cpu_oumaji_vs_champion_s1@2000000 | 894 | 825 to 952 | 400 |
| rush | 359 | 279 to 422 | 900 |

Records (W/L/T, win rate, seat 1 / seat 2 win rate) and paired win-rate differences (same opponent, seed, seat; +- one standard error):

| Agent | Opponent | Games | W/L/T | Win | Seat 1 | Seat 2 | vs B0 (paired) | vs f2 (paired) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| f2+ens2 | champion | 100 | 18/59/23 | 18% | 18% | 18% | +11.0% +- 4.5% (n=100) | +0.0% +- 3.8% (n=100) |
| f2+ens2 | champion:sample | 200 | 63/30/107 | 32% | 27% | 36% | +16.0% +- 4.0% (n=200) | +4.5% +- 3.5% (n=200) |
| f2+ens2 | rush | 100 | 100/0/0 | 100% | 100% | 100% | +3.0% +- 1.7% (n=100) | +0.0% +- 0.0% (n=100) |
| f2 | B0 | 100 | 73/14/13 | 73% | 72% | 74% | - | - |
| f2 | champion | 100 | 18/58/24 | 18% | 22% | 14% | +11.0% +- 4.2% (n=100) | - |
| f2 | champion:sample | 200 | 54/40/106 | 27% | 26% | 28% | +11.5% +- 3.6% (n=200) | - |
| f2 | rush | 100 | 100/0/0 | 100% | 100% | 100% | +3.0% +- 1.7% (n=100) | - |
| B1 | B0 | 100 | 64/17/19 | 64% | 62% | 66% | - | -9.0% +- 5.7% (n=100) |
| B1 | champion | 100 | 13/74/13 | 13% | 16% | 10% | +6.0% +- 4.0% (n=100) | -5.0% +- 4.6% (n=100) |
| B1 | champion:sample | 100 | 18/26/56 | 18% | 20% | 16% | +0.0% +- 4.7% (n=100) | -11.0% +- 5.3% (n=100) |
| B1 | rush | 100 | 98/0/2 | 98% | 98% | 98% | +1.0% +- 2.2% (n=100) | -2.0% +- 1.4% (n=100) |
| B0 | champion | 200 | 15/157/28 | 8% | 8% | 7% | - | -11.0% +- 4.2% (n=100) |
| B0 | champion:sample | 200 | 31/62/107 | 16% | 17% | 14% | - | -11.5% +- 3.6% (n=200) |
| B0 | rush | 200 | 196/3/1 | 98% | 97% | 99% | - | -3.0% +- 1.7% (n=100) |
| rl-00@4M | B0 | 200 | 91/58/51 | 46% | 45% | 46% | - | -27.0% +- 6.2% (n=100) |
| rl-00@4M | champion | 200 | 6/171/23 | 3% | 4% | 2% | -4.5% +- 2.3% (n=200) | -16.0% +- 4.2% (n=100) |
| rl-00@4M | champion:sample | 200 | 20/67/113 | 10% | 13% | 7% | -5.5% +- 3.3% (n=200) | -17.0% +- 3.6% (n=200) |
| rl-00@4M | rush | 200 | 185/5/10 | 92% | 93% | 92% | -5.5% +- 2.0% (n=200) | -7.0% +- 2.6% (n=100) |
| polybots_az_cpu_oumaji_vs_champion_s1@2000000 | B0 | 200 | 91/79/30 | 46% | 41% | 50% | - | -24.0% +- 6.1% (n=100) |
| polybots_az_cpu_oumaji_vs_champion_s1@2000000 | champion | 200 | 12/173/15 | 6% | 5% | 7% | -1.5% +- 2.2% (n=200) | -12.0% +- 4.3% (n=100) |
| polybots_az_cpu_oumaji_vs_champion_s1@2000000 | rush | 200 | 185/5/10 | 92% | 92% | 93% | -5.5% +- 2.0% (n=200) | -4.0% +- 2.0% (n=100) |

Folders used (games): `polybots_diag_mission_B0_dev100_20261202` (600), `polybots_diag_mission_B1_grid_20261202` (300), `polybots_diag_mission_B1_vs_sample_20261202` (100), `polybots_diag_mission_f2_audit_vs_champion_20261202` (4), `polybots_diag_mission_f2_rush_snapshot_20261203` (200), `polybots_diag_mission_f2_vs_sample_51_100_20261203` (100), `polybots_diag_mission_rl00_4m_dev100_20261202` (800), `polybots_diag_oumaji_vs_champion_2m_h2h_oumaji_s1_20261201` (200), `polybots_diag_oumaji_vs_champion_2m_vs_champion_20261201` (400), `polybots_diag_value_f2_ens_vs_rush_20261203` (100), `polybots_diag_value_f2_ens_vs_sample_20261203` (100), `polybots_diag_value_f2_ens_vs_sample_51_100_20261203` (100), `polybots_diag_worlds4_f1_champvalue_mix_vs_champion_20261202` (96), `polybots_diag_worlds4_f1_champvalue_mix_vs_sample_20261202` (100), `polybots_diag_worlds4_f2_ens_vs_champion_20261203` (100)

