# League ladder: polybots diagnostic (not canonical)

Bradley-Terry Elo, champion anchored at 1000; win 1, timeout 0.5, loss 0; stopped games left out; prior: 1 virtual draw(s) of every player against the anchor; 95% intervals from 200 bootstrap resamples of games within each pair (seed 0). 5280 games, 0 stopped. Win rates count a timeout as half a win. Held-out players (H) are never training opponents and are left out of the minimum win rate. * every pair of that player had a single outcome, so its interval understates the uncertainty.

| Player | Elo | 95% interval | Games | vs anchor | Min win rate (vs) | vs held-out |
|---|---:|---|---:|---:|---|---:|
| champion | 1000 | 1000 to 1000 | 880 | - | 65% (lev_2) | - |
| B_250k | 942 | 918 to 969 | 880 | 33% | 33% (champion) | - |
| lev_1234 | 932 | 904 to 965 | 880 | 29% | 29% (champion) | - |
| lev_23 | 921 | 892 to 955 | 880 | 29% | 29% (champion) | - |
| lev_3 | 876 | 844 to 906 | 880 | 34% | 34% (champion) | - |
| lev_1 | 875 | 841 to 907 | 880 | 31% | 29% (lev_234) | - |
| lev_234 | 868 | 837 to 899 | 880 | 26% | 26% (champion) | - |
| lev_2 | 863 | 833 to 897 | 880 | 35% | 35% (champion) | - |
| lev_C | 806 | 778 to 837 | 880 | 26% | 26% (champion) | - |
| lev_4 | 805 | 770 to 836 | 880 | 31% | 25% (lev_3) | - |
| s11 | 694 | 659 to 731 | 880 | 25% | 21% (lev_23) | - |
| rush | 250 | 176 to 316 | 880 | 14% | 0% (lev_234) | - |

## Payoff matrix (polybots diagnostic (not canonical))

Row player's win rate against the column player (games in brackets).

| | B_250k | s11 | champion | rush | lev_1234 | lev_23 | lev_234 | lev_1 | lev_2 | lev_3 | lev_4 | lev_C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B_250k |  | 75% (80) | 33% (80) | 98% (80) | 63% (80) | 59% (80) | 68% (80) | 59% (80) | 62% (80) | 56% (80) | 69% (80) | 60% (80) |
| s11 | 25% (80) |  | 25% (80) | 99% (80) | 27% (80) | 21% (80) | 32% (80) | 23% (80) | 21% (80) | 21% (80) | 23% (80) | 26% (80) |
| champion | 67% (80) | 75% (80) |  | 86% (80) | 71% (80) | 71% (80) | 74% (80) | 69% (80) | 65% (80) | 66% (80) | 69% (80) | 74% (80) |
| rush | 2% (80) | 1% (80) | 14% (80) |  | 2% (80) | 3% (80) | 0% (80) | 1% (80) | 4% (80) | 2% (80) | 1% (80) | 2% (80) |
| lev_1234 | 37% (80) | 73% (80) | 29% (80) | 98% (80) |  | 68% (80) | 72% (80) | 61% (80) | 65% (80) | 59% (80) | 66% (80) | 60% (80) |
| lev_23 | 41% (80) | 79% (80) | 29% (80) | 97% (80) | 32% (80) |  | 71% (80) | 66% (80) | 64% (80) | 60% (80) | 66% (80) | 68% (80) |
| lev_234 | 32% (80) | 68% (80) | 26% (80) | 100% (80) | 28% (80) | 29% (80) |  | 71% (80) | 57% (80) | 59% (80) | 62% (80) | 59% (80) |
| lev_1 | 41% (80) | 77% (80) | 31% (80) | 99% (80) | 39% (80) | 34% (80) | 29% (80) |  | 64% (80) | 54% (80) | 69% (80) | 66% (80) |
| lev_2 | 38% (80) | 79% (80) | 35% (80) | 96% (80) | 35% (80) | 36% (80) | 42% (80) | 36% (80) |  | 61% (80) | 67% (80) | 58% (80) |
| lev_3 | 44% (80) | 79% (80) | 34% (80) | 98% (80) | 41% (80) | 40% (80) | 41% (80) | 46% (80) | 39% (80) |  | 75% (80) | 68% (80) |
| lev_4 | 31% (80) | 77% (80) | 31% (80) | 99% (80) | 34% (80) | 34% (80) | 38% (80) | 31% (80) | 33% (80) | 25% (80) |  | 62% (80) |
| lev_C | 40% (80) | 74% (80) | 26% (80) | 98% (80) | 40% (80) | 32% (80) | 41% (80) | 34% (80) | 42% (80) | 32% (80) | 38% (80) |  |

Fitted 2026-12-15T16:01:25.391539+00:00. Every number on this page is a polybots diagnostic (not canonical).
