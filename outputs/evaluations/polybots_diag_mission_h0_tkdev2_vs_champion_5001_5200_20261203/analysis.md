# Phase 4 DEV-2 confirmation: TK kill_only vs f3 (polybots diagnostic, not canonical)

TK = claude/h1-tactical ad11836 (mission-fast2 + H1 + strict fallback), f3 untimed flags + `--tactical-all kill_only`;
f3 = 1b4651d untimed (eval-14). Both traced with tools/mission_health_diag.py; paired by (seed, seat), +- 1 SE.
White-box: both search with the champion's weights (fairness audit C1).

| vs | n | TK | f3 | paired |
|---|---|---|---|---|
| champion_polybots, 5001-5200 both seats | 400 | 22.8% (91/230/79) | 28.0% (112/213/75) | **-5.2 +- 2.5** (blocks of 50 seeds: -7, +1, -8, -7) |
| champion_polybots:sample, 5001-5050 | 100 | 37% (37/14/49) | 32% (32/19/49) | +5.0 +- 4.6 |
| snapshot:B0, 5001-5050 | 100 | 74% (74/11/15) | 75% (75/7/18) | -1.0 +- 4.4 |
| rush, 5001-5050 | 100 | 97% (97/1/2) | 99% (99/1/0) | -2.0 +- 1.4 |

Health (vs champion): kill opportunities taken 99.0% vs 80.8%; our kills +1.12 +- 0.25, theirs +0.92 +- 0.61; losing
trades 37.4% vs 37.3%; HP-weighted army at t8 +0.04 +- 0.34. Fallback: unplanned moves in 104/400 TK games (513 moves)
vs 127/400 f3 (413); kept_plan_at_cap 0 both; real-turn heuristic events in 3 TK games (logged only for shards started
after 20:08 UTC). Timed check (DEV-2 5001-5025 both seats, --turn-deadline 24, 7 procs/VM): 0/50 games with a turn
over 30 s for both (slowest 21.6 s TK, 24.8 s f3).

Pre-registered rule (plan-phase4.md, before any DEV-2 result): TK enters the finals iff the DEV-2 paired difference vs
f3 on the 400 champion games is > 0 and its timed run has no more 30 s violations than f3. **Fails** (-5.2 +- 2.5). With
DEV (+4.5 +- 3.8, 200 games) the gain does not replicate: taking every kill raises both sides' kills and leaves
material and trades unchanged. f3 stays.
