# H4: TK + forced archery from turn 1 (polybots diagnostic, not canonical; KILLED)

Agent: search's TK (claude/h1-tactical ad11836, `--tactical-all kill_only`, search's flag line) + `--force-archers 1`
(branch claude/mission-h4-tk-archers 21c76c6): every candidate, the two-ply follow-up and the real game research
Hunting then Archery as soon as affordable, and train an archer instead of a warrior/rider in the same city when
affordable. DEV seeds 1-100, both seats, vs champion_polybots (argmax), untimed, traced (tools/mission_health_diag.py
d1dc376). PARTLY white-box (champion reply model and value, as f3/TK). Run on polyai-imit (odd seeds) and polyai-x4
(even seeds), 18:58-19:15Z, stopped by the kill rule (<= 0 at 50 games); 119 finished games (chunks/ holds the
58 seeds whose both games finished; health/ every finished game).

Paired with search's TK kill_only traces at acb1632 (177 games; acb1632 vs ad11836 differ only in the strict
fallback, ~24 of 10,680 moves): `paired_vs_tk_acb1632.txt` (mission_health_diag summary --baseline).

| | force1 | force3 | TK |
|---|---|---|---|
| games | 119 | 117 | 177 |
| W/L/T | 0/113/6 | 6/96/15 | 30% wins |
| paired win diff vs TK | -32 +- 4 (SE) | -26 +- 4 | - |
| archers trained / game | 5.96 | 5.07 | 0 |
| Archery researched (mean turn) | 117/119 (4.7) | 88/117 (8.8) | - |

Archer attacks: 10% losing trades and 6% attacker dies (riders 52% / 18%), but 33% take retaliation (B0 fires from
adjacent tiles; the champion's archers: 1.3% losing). Kill ratio unchanged (0.43); the early research costs the
early army and expansion, and we lose sooner. `archer_metrics.txt` (archer_metrics.py) has the per-type breakdown.

Exact pairing (added 19:40Z): with search's TK kill_only rerun at ad11836 (200 games, world-search 6dea1f5,
polybots_diag_h1_tk_kill_only_ad11836_vs_champion_dev_20261203): `paired_vs_tk_ad11836.txt`, same result (win -32 +- 4).
