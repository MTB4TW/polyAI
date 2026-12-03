# STATUS: Kevin's agent, overnight speed push (`kevin/overnight-speed`)

All numbers are polybots diagnostics, not canonical (CLAUDE.md rule 2).

## Latest (2026-12-03 07:30 UTC)

**Result first:** B0 reproduces on AWS exactly, without `rules.json` (engine_fast 0.2.0, built-in rules 124):
`outputs/evaluations/aws_b0_oumaji_vs_champion_dev100` (seeds 1-100 x 2 seats, argmax, 20 turns):
- vs `champion_polybots`: W/L/T 7.5 / 78.5 / 14.0 % (200 games), identical to Devin's 7.5 / 78.5 / 14
- vs `champion_polybots:sample`: W/L/T 15.5 / 31.0 / 53.5 % (200 games), Devin's 15.5 %

**In progress**
- Fast champion path (`tools/kevinz_bot/champion.py`) and vectorised encoder (`WrapperEncoder` in
  `pol_env/Tribes/py/polybots_env.py`), each behind a toggle (`POLYVISION_FAST_CHAMPION`, `POLYVISION_FAST_ENCODER`),
  each with a bit-exact equivalence checker on >= 5,000 positions recorded on data seeds 30000+ (`tools/check_fast_paths.py`).
- `tools/bench_search.py`: f3 s/turn mean/p99 slow vs fast, plus an identical-games check on seeds 30000-30009 x 2 seats.
- Search files (`search_polybots.py`, `search_champion_candidates.py`, `world_sampler.py`) are not edited.

**Waiting on Devin**
1. `fog_critic_oumaji_s1.pt`: please `wandb artifact put --name polyai-stanford/polyAI/fog_critic_oumaji_s1 --type fog-critic fog_critic_oumaji_s1.pt`.
   Until then the bench uses a stand-in fog critic fitted on seeds 30000-30119 (720 games); fine for bit-exactness, not for win rates.
2. Confirm f3 = `search_champion_candidates.py ... --two-ply` at `fd155b9`, and that running without `rules.json` is OK
   (reproduction above says the engine's built-in rules give the same games in aggregate).
3. Optional: recorded positions; `polybots_diag_mission_B0_dev100_20261202` (to check game by game).
   Reply in `REPLY-to-kevin.md` on any pushed branch; I check every ~10 min.

**AWS** (Kevin's account is on the AWS Free plan: only 2-vCPU types; using m7i-flex.large Spot, ~$0.10/h each).
Every instance self-terminates at 20:14 UTC or its own cost cap. Spend so far: < $1.

**Next:** equivalence checks pass -> bench on 10 seeds x 2 seats on AWS -> push fast paths. Then batch the policy forward
across forks/worlds (needs a hook in the search; will be proposed here, not edited).
