# H0 baseline: f3 health tactics on DEV 1-100 (polybots diagnostic, not canonical)

f3 = 1b4651d, untimed (f3 flags without --turn-deadline), both seats vs champion_polybots (argmax), 200 games, traced
with tools/mission_health_diag.py (read-only hooks; hooked = unhooked games). PARTLY white-box: the search uses
the champion's weights (fairness audit C1). Wins 50/200 = 25.0% (W/L/T 50/104/46; seat 1 25/56/19, seat 2 25/48/27).

| metric (per game, 95% CI) | f3 |
|---|---|
| kill opportunities (enemy units killable in one of our turns) | 8.19 +- 0.65 |
| ... killed that turn | 6.68 +- 0.55 (81.6%) |
| our turns with a kill available and none taken | 0.84 +- 0.12 (13.4% of such turns) |
| our attacks | 20.9 +- 1.7 |
| ... losing trades (attacker dies, or loses more cost-weighted HP than it removes) | 8.16 +- 0.82 (39.0%) |
| ... attacker dies | 4.04 +- 0.48 (19.3%) |
| their losing-trade rate | 4.8% |
| kills ours / theirs (kill ratio) | 6.68 / 17.75 (0.38) |
| HP-weighted army (cost x hp/maxhp) ours - theirs, t6 / t8 / t12 | -1.6 / -4.6 / -15.0 |
| planned decision with a kill available, chosen candidate takes none: some candidate took one (score) / none did (candidates) | 0.34 / 0.09 per game (16% / 4% of 2.10) |

By outcome: losing-trade rate 39% in wins, losses and timeouts alike; kill ratio 1.00 (wins), 0.28 (losses), 0.41
(timeouts). By unit: our riders 2988 attacks, 40% losing, 16% die; warriors 1185, 37% losing, 27% die. The
champion's attacks are 79% archers (6511, 1.3% losing: ranged, no retaliation), then warriors (1468, 21% losing).

Reading: f3 takes most kills it can (82%); missed kills are rare and mostly a score choice, not a missing
candidate. The trade gap is structural: our melee units take retaliation, their archers don't, and the gap does not
separate our wins from our losses (same 39%). What separates them is how many of our units they kill.
