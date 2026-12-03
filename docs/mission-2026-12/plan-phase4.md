# Phase 4 (from 17:55 UTC Dec 3): unit health, Kevin's speed work, one more finalist

**New deadline: 02:30 UTC Dec 4 (6:30 PM PT).** The safe deliverable stays f3 (tag `mission-safe-f3`, `1b4651d`) unless
a candidate beats it in the finals below. All numbers are polybots diagnostics, not canonical (CLAUDE.md rule 2).

## Why health

- B0 (the policy that proposes f3's 32 candidate turns) and the fog critic (half of f3's score) were trained without
  unit status: B0's environment version has no `+unit_status_v1`. They see unit type, owner and position only: no
  health, veteran status, moved/attacked flags, and no attack-outcome preview.
- What does see health in f3: the engine inside the search (rollouts resolve every attack exactly), the champion
  network (reply model and the other half of the score: health, veteran, moved/attacked, kills, status effects),
  and the world sampler (hidden units keep the health last seen).
- Failure mode it fits (`weaknesses.md`): we lose the trades. Kill ratio 0.23-0.30 in losses; their kills 4.6 vs our
  2.4 at t8 and 12.3 vs 4.4 at t12; search "adds fast wins, not trades". In Polytopia combat both damage and
  retaliation scale with the attacker's and defender's health fraction, so a health-blind proposer can't sequence
  attacks (soften, then finish), can't tell a kill from a scratch, and attacks with damaged units.
- Already in the code: `POLYVISION_UNIT_STATUS=1` (combat only, `environment_contract.py`): 5 channels
  (`unit_hp_fraction`, `unit_hp_absolute`, `unit_veteran`, `unit_can_move`, `unit_can_attack`) and 4 attack-outcome
  action features (`attack_damage`, `attack_retaliation`, `attack_kills`, `attack_attacker_dies`). Built for the Tribes
  engine (needs maxHP / attack outcome in the unit and action JSON); not yet checked on the polybots path or in the
  fast encoder.

## Do not repeat (closed with paired tests)

Plain PPO from B0 (4 runs drift down), distilling the champion as Oumaji, expert iteration on HP-blind inputs, retrained
critics on the same inputs, ensembles, a plain material term, logit bonuses for research/units, counter-candidates
(attack the attacker / dodge / retreat), macro candidates, more worlds, K=48, deeper fair search, longer games. A new
attempt in one of these areas needs the new reason (health inputs) stated in its registry line.

## Tracks

| Track | Owner | VMs | What | First read-out | Kill rule |
|---|---|---|---|---|---|
| H0 diagnostics | evaluator | eval, x5, x6 | Health tactics metrics: kill opportunities taken (a legal attack that kills, per the engine), attacks where the attacker dies or takes more than it deals (cost-weighted HP), units lost per game, HP-weighted army at t6/t8/t12, kill ratio. Baseline f3 on DEV 1-100 vs the argmax champion with the trace; is the problem in the candidates (no candidate takes the kill) or the score (a candidate does, f3 picks another)? | 20:00 | - |
| H1 micro candidates | search | search, x1, x2, x3 | Health-aware tactical candidates from exact engine attack outcomes: B0 turns re-played with attacks chosen/ordered by outcome (finish kills, no suicidal or losing trades, soften-then-kill), several weightings; they replace duplicate slots so K and cost stay the same | 50 g DEV vs f3 by 21:00 | <= 0 at 50 games |
| H2 health-aware score | value | value, x4 | Fog critic v2 with health/veteran inputs for visible units (data seeds 30000+ only); cheap arms: champion-value weight 0.75, HP-weighted material term | 50 g DEV vs f3 by 21:30 | <= 0 at 50 games |
| H3 health-aware policy | rl | rl2, train | B0-US: B0 + unit-status inputs, new weights zero-initialised (identical to B0 at init, check it); train it where health inputs give a new reason: expert iteration from the two-ply teacher's choices (the old student could not see what the teacher saw), or PPO with a KL anchor to B0 | plain-policy gate DEV-2 by 22:30 | not >= B0 as plain policy |
| S speed | imitation | imit | Merge Kevin's exact memos (`origin/kevin/overnight-speed`, policy memo + turn memo; trim stays off) onto `claude/mission-fastpaths`; equivalence on data seeds; bench; then the fast encoder for unit status if H3 needs it | 19:15 | not bit-exact -> don't merge |
| infra | infra | all | Start the 11 deallocated VMs, push code, track spend; deallocate all by 02:15 | 18:15 | spend projection > $95 |

## Schedule (UTC) - revised 19:05 (evaluator's timing: finals need ~85 min)

- 17:55-19:15 build; VMs up; f3 baseline with the health trace (done: H0, eval-13).
- 19:15-22:00 DEV screens (seeds 1-100, both seats, vs `champion_polybots`, paired with eval-13 f3), with health metrics.
  rl's plain-policy gate for B0-US by **21:30** at the latest, so a passing student can get a search screen and DEV-2.
- Candidate list (branch, commit, flags, 100-game result) to the evaluator by 21:50.
- 22:00-23:45 confirmation on DEV-2 (5001-5200 vs the champion; 5001-5050 vs sample, snapshot:B0, rush) for the best
  1-2 candidates (and their combination). Screening VMs move to the evaluator at 22:00.
- **Freeze 23:45.** Finals 23:45-01:50 (evaluator, all VMs, 2-seed shards): the finalist on held-out 20001-20500 both
  seats vs the argmax champion (1000 g, timed, `--turn-deadline 24 --cap-fallback plan`, 30 s violations counted),
  paired seed by seed with f3's finals games; 20001-20100 vs sample (200); 20001-20050 vs snapshot:B0 and rush (100 each).
  One pre-registered finalist only, or none.
- 01:50-02:15 report; every VM deallocated (disks kept) except polyai-train (Devin decides). 02:30 deadline.

## Rules (unchanged)

Adopt only with >= +5 vs f3 vs the argmax champion at 100 games, the same sign on DEV-2, rush >= 95%, vs B0 >= f3 - 5;
report vs sample too (white-box caveat). Seeds: DEV 1-100, DEV-2 5001-5200, held-out 20000-29999 evaluator only, data
30000-999999, training 1M+; no search agent on 101-600 or 1001-1360. Single-thread processes, 7 per VM. Same code ->
bit-identical games across VMs. Branch per track off `claude/mission-fastpaths`; commit eval folders; no weights or
kevinz917 files in git; push nothing (Devin decides). CHANGELOG + contract version for any observation or network change.
Registry line for every run; log.md for decisions.

## Decision rule for TK (pre-registered 19:35 UTC, before any DEV-2 result)

TK kill_only finished DEV at +4.5 +- 3.8 vs f3 (200 games), just under the +5 screen bar, with a coherent health
mechanism (kill opportunities taken 0.82 -> 0.99, their kills -0.97 +- 0.87, kill ratio 0.38 -> 0.43). No other
candidate is close, so the DEV bar only decides entry to the single finals slot, and the held-out finals decide adoption:
1. DEV-2 (5001-5200 both seats vs the argmax champion, 400 games): TK enters the finals if TK - f3 > 0 there, and the
   timed run (`--turn-deadline 24`) shows no more 30 s violations than f3's (0 in its finals).
2. Finals: TK replaces f3 as the deliverable only if the paired held-out difference vs f3 (20001-20500, 1000 games vs
   the argmax champion) has its 95% interval above 0, rush >= 95%, vs snapshot:B0 >= f3 - 5, vs :sample not worse than
   f3 beyond noise, and no more 30 s violations than f3. Otherwise f3 stays and TK is reported as a diagnostic.
3. A TK refinement (kill_suicide, a B0-US proposer) replaces kill_only as the finalist only if it beats kill_only on
   DEV (paired, >= +3) and DEV-2 (same sign) before 23:45.
