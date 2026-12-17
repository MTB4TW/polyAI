# League ladder: polybots diagnostic (not canonical)

Bradley-Terry Elo, champion anchored at 1000; win 1, timeout 0.5, loss 0; stopped games left out; prior: 1 virtual draw(s) of every player against the anchor; 95% intervals from 200 bootstrap resamples of games within each pair (seed 0). 4400 games, 0 stopped. Win rates count a timeout as half a win. Held-out players (H) are never training opponents and are left out of the minimum win rate. * every pair of that player had a single outcome, so its interval understates the uncertainty.

| Player | Elo | 95% interval | Games | vs anchor | Min win rate (vs) | vs held-out |
|---|---:|---|---:|---:|---|---:|
| lev_e12_35 | 1104 | 1072 to 1137 | 1040 | 56% | 52% (lev_e11) | - |
| lev_e11 | 1078 | 1044 to 1113 | 1120 | 64% | 48% (lev_e12_35) | - |
| lev_e12 | 1068 | 1036 to 1099 | 1040 | 62% | 43% (lev_e12_35) | - |
| lev_e7 | 1018 | 982 to 1046 | 1120 | 51% | 34% (lev_e12_35) | - |
| champion | 1000 | 1000 to 1000 | 640 | - | 36% (lev_e11) | - |
| lev_e6 | 995 | 965 to 1030 | 1120 | 47% | 33% (lev_e12_35) | - |
| lev_3 | 942 | 906 to 972 | 1120 | 34% | 32% (lev_e11) | - |
| B_250k | 856 | 822 to 885 | 960 | 33% | 9% (lev_e12_35) | - |
| rush | 365 | 273 to 431 | 640 | 14% | 0% (lev_e12_35) | - |

## Payoff matrix (polybots diagnostic (not canonical))

Row player's win rate against the column player (games in brackets).

| | lev_e12 | lev_e12_35 | lev_e11 | lev_e7 | lev_e6 | lev_3 | B_250k | champion | rush |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lev_e12 |  | 43% (160) | 46% (160) | 56% (160) | 62% (160) | 68% (160) | 81% (80) | 62% (80) | 99% (80) |
| lev_e12_35 | 57% (160) |  | 52% (160) | 66% (160) | 67% (160) | 65% (160) | 91% (80) | 56% (80) | 100% (80) |
| lev_e11 | 54% (160) | 48% (160) |  | 55% (160) | 59% (160) | 68% (160) | 78% (160) | 64% (80) | 99% (80) |
| lev_e7 | 44% (160) | 34% (160) | 45% (160) |  | 51% (160) | 62% (160) | 73% (160) | 51% (80) | 99% (80) |
| lev_e6 | 38% (160) | 33% (160) | 41% (160) | 49% (160) |  | 55% (160) | 70% (160) | 47% (80) | 100% (80) |
| lev_3 | 32% (160) | 35% (160) | 32% (160) | 38% (160) | 45% (160) |  | 56% (160) | 34% (80) | 98% (80) |
| B_250k | 19% (80) | 9% (80) | 22% (160) | 27% (160) | 30% (160) | 44% (160) |  | 33% (80) | 98% (80) |
| champion | 38% (80) | 44% (80) | 36% (80) | 49% (80) | 53% (80) | 66% (80) | 67% (80) |  | 86% (80) |
| rush | 1% (80) | 0% (80) | 1% (80) | 1% (80) | 0% (80) | 2% (80) | 2% (80) | 14% (80) |  |

Fitted 2026-12-17T05:24:39.244593+00:00. Every number on this page is a polybots diagnostic (not canonical).
