# League ladder: polybots diagnostic (not canonical)

Bradley-Terry Elo, champion anchored at 1000; win 1, timeout 0.5, loss 0; stopped games left out; prior: 1 virtual draw(s) of every player against the anchor; 95% intervals from 200 bootstrap resamples of games within each pair (seed 0). 4080 games, 0 stopped. Win rates count a timeout as half a win. Held-out players (H) are never training opponents and are left out of the minimum win rate. * every pair of that player had a single outcome, so its interval understates the uncertainty.

| Player | Elo | 95% interval | Games | vs anchor | Min win rate (vs) | vs held-out |
|---|---:|---|---:|---:|---|---:|
| lev_e12_35 | 1073 | 1041 to 1109 | 1040 | 48% | 48% (champion) | - |
| lev_e11 | 1050 | 1018 to 1089 | 1040 | 56% | 48% (lev_e12_35) | - |
| lev_e12 | 1050 | 1012 to 1087 | 1040 | 56% | 42% (lev_e12_35) | - |
| champion | 1000 | 1000 to 1000 | 640 | - | 44% (lev_e11) | - |
| lev_e7 | 987 | 956 to 1028 | 1040 | 45% | 35% (lev_e12_35) | - |
| lev_e6 | 962 | 931 to 1005 | 1040 | 45% | 31% (lev_e12_35) | - |
| lev_3 | 888 | 852 to 925 | 1040 | 30% | 26% (lev_e12) | - |
| B_250k | 709 | 664 to 758 | 640 | 29% | 8% (lev_e11) | - |
| rush | 219 | 93 to 308 | 640 | 9% | 0% (lev_e11) | - |

## Payoff matrix (polybots diagnostic (not canonical))

Row player's win rate against the column player (games in brackets).

| | lev_e12 | lev_e12_35 | lev_e11 | lev_e7 | lev_e6 | lev_3 | B_250k | champion | rush |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lev_e12 |  | 42% (160) | 47% (160) | 61% (160) | 67% (160) | 74% (160) | 87% (80) | 56% (80) | 100% (80) |
| lev_e12_35 | 58% (160) |  | 52% (160) | 65% (160) | 69% (160) | 69% (160) | 92% (80) | 48% (80) | 100% (80) |
| lev_e11 | 53% (160) | 48% (160) |  | 56% (160) | 59% (160) | 70% (160) | 92% (80) | 56% (80) | 100% (80) |
| lev_e7 | 39% (160) | 35% (160) | 44% (160) |  | 50% (160) | 66% (160) | 92% (80) | 45% (80) | 100% (80) |
| lev_e6 | 33% (160) | 31% (160) | 41% (160) | 50% (160) |  | 58% (160) | 87% (80) | 45% (80) | 100% (80) |
| lev_3 | 26% (160) | 31% (160) | 30% (160) | 34% (160) | 42% (160) |  | 68% (80) | 30% (80) | 98% (80) |
| B_250k | 13% (80) | 8% (80) | 8% (80) | 8% (80) | 13% (80) | 32% (80) |  | 29% (80) | 98% (80) |
| champion | 44% (80) | 52% (80) | 44% (80) | 55% (80) | 55% (80) | 70% (80) | 71% (80) |  | 91% (80) |
| rush | 0% (80) | 0% (80) | 0% (80) | 0% (80) | 0% (80) | 2% (80) | 2% (80) | 9% (80) |  |

Fitted 2026-12-17T05:24:39.381440+00:00. Every number on this page is a polybots diagnostic (not canonical).
