# H1 tk_kill_soften_only (diagnostic)

**NOT FAIR: unplanned real-game moves used previews that can reveal enemy techs or poison (182 moves in 64 of 200 games for kill_only).** With `--tactical-all` at this commit (acb1632 / 944c6ce), the real game's unplanned moves (past the
replan cap) ran TacticalSeat on the real game's attack previews. Their defence bonus depends on the enemy's techs
and poison status, which our view does not show. From 82c7068 (ad11836) those moves use the plain policy; the fair
kill_only result is the ad11836 rerun. Kept as an explanation only.
