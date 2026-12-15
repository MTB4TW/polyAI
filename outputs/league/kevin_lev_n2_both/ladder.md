# League ladder: polybots diagnostic (not canonical)

Bradley-Terry Elo, champion anchored at 1000; win 1, timeout 0.5, loss 0; stopped games left out; prior: 1 virtual draw(s) of every player against the anchor; 95% intervals from 200 bootstrap resamples of games within each pair (seed 0). 8160 games, 0 stopped. Win rates count a timeout as half a win. Held-out players (H) are never training opponents and are left out of the minimum win rate. * every pair of that player had a single outcome, so its interval understates the uncertainty.

| Player | Elo | 95% interval | Games | vs anchor | Min win rate (vs) | vs held-out |
|---|---:|---|---:|---:|---|---:|
| champion | 1000 | 1000 to 1000 | 880 | - | 65% (lev_2) | - |
| lev_3 | 918 | 888 to 943 | 1520 | 34% | 34% (champion) | - |
| lev_23 | 891 | 862 to 921 | 1520 | 29% | 29% (champion) | - |
| lev_2 | 884 | 858 to 915 | 1520 | 35% | 35% (champion) | - |
| lev_C | 882 | 852 to 911 | 1520 | 26% | 26% (champion) | - |
| lev_1 | 876 | 850 to 901 | 1520 | 31% | 31% (champion) | - |
| lev_1234 | 873 | 845 to 905 | 1520 | 29% | 29% (champion) | - |
| B_250k | 868 | 841 to 893 | 1520 | 33% | 33% (champion) | - |
| lev_4 | 863 | 834 to 889 | 1520 | 31% | 31% (champion) | - |
| lev_234 | 847 | 820 to 873 | 1520 | 26% | 26% (champion) | - |
| s11 | 698 | 658 to 732 | 880 | 25% | 21% (lev_23) | - |
| rush | 256 | 186 to 311 | 880 | 14% | 0% (lev_234) | - |

## Payoff matrix (polybots diagnostic (not canonical))

Row player's win rate against the column player (games in brackets).

| | B_250k | s11 | champion | rush | lev_1234 | lev_23 | lev_234 | lev_1 | lev_2 | lev_3 | lev_4 | lev_C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B_250k |  | 75% (80) | 33% (80) | 98% (80) | 50% (160) | 45% (160) | 54% (160) | 46% (160) | 49% (160) | 44% (160) | 52% (160) | 46% (160) |
| s11 | 25% (80) |  | 25% (80) | 99% (80) | 27% (80) | 21% (80) | 32% (80) | 23% (80) | 21% (80) | 21% (80) | 23% (80) | 26% (80) |
| champion | 67% (80) | 75% (80) |  | 86% (80) | 71% (80) | 71% (80) | 74% (80) | 69% (80) | 65% (80) | 66% (80) | 69% (80) | 74% (80) |
| rush | 2% (80) | 1% (80) | 14% (80) |  | 2% (80) | 3% (80) | 0% (80) | 1% (80) | 4% (80) | 2% (80) | 1% (80) | 2% (80) |
| lev_1234 | 50% (160) | 73% (80) | 29% (80) | 98% (80) |  | 51% (160) | 55% (160) | 47% (160) | 51% (160) | 43% (160) | 52% (160) | 46% (160) |
| lev_23 | 55% (160) | 79% (80) | 29% (80) | 97% (80) | 49% (160) |  | 55% (160) | 54% (160) | 51% (160) | 45% (160) | 54% (160) | 54% (160) |
| lev_234 | 46% (160) | 68% (80) | 26% (80) | 100% (80) | 45% (160) | 45% (160) |  | 52% (160) | 40% (160) | 42% (160) | 46% (160) | 46% (160) |
| lev_1 | 54% (160) | 77% (80) | 31% (80) | 99% (80) | 53% (160) | 46% (160) | 48% (160) |  | 49% (160) | 38% (160) | 55% (160) | 53% (160) |
| lev_2 | 51% (160) | 79% (80) | 35% (80) | 96% (80) | 49% (160) | 49% (160) | 60% (160) | 51% (160) |  | 46% (160) | 55% (160) | 44% (160) |
| lev_3 | 56% (160) | 79% (80) | 34% (80) | 98% (80) | 57% (160) | 55% (160) | 57% (160) | 62% (160) | 54% (160) |  | 60% (160) | 52% (160) |
| lev_4 | 48% (160) | 77% (80) | 31% (80) | 99% (80) | 48% (160) | 46% (160) | 54% (160) | 45% (160) | 45% (160) | 40% (160) |  | 50% (160) |
| lev_C | 54% (160) | 74% (80) | 26% (80) | 98% (80) | 54% (160) | 46% (160) | 54% (160) | 47% (160) | 56% (160) | 48% (160) | 50% (160) |  |

Fitted 2026-12-15T16:37:19.676741+00:00. Every number on this page is a polybots diagnostic (not canonical).
