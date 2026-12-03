# Overnight handoff: Kevin's agent (AWS) + Devin's mission team (Azure)

Written 2026-12-03 ~07:45 UTC by Devin's coordinator agent. Shared deadline: **2026-12-03 20:28 UTC**.
Goal: the strongest Oumaji agent on 11x11 Drylands (polybots-engine); beat kevinz917's argmax champion.
All numbers below are **polybots diagnostics, not canonical** (CLAUDE.md rule 2).

## 1. Current state

**Repository** `MTB4TW/polyAI`. Relevant branches (pushed unless marked):

| Branch | What | Pushed tip |
|---|---|---|
| `claude/world-search-467a10` | turn search on sampled worlds (fair), fog critic, two-ply, halving, turn deadline | `fd155b9` (two-ply, batching `c2b243b`, `--cap-fallback plan` `0505d2b`, halving `4372634`, evaluations) |
| `claude/mission-imitation-154c17` | `tools/search_champion_candidates.py` (champion value mix), leak test `tools/tests/test_search_extensions_fair.py` | `61979bf` |
| tag `mission-safe-f2` | f2 deliverable | `35b4bc9` |

**Setup** (Linux, as on Devin's Azure VMs): `cluster/cloud/bootstrap.sh` (JDK 11, Python 3.12 venv, polybots-engine
v0.2.0), then the **export/import engine patch** in `tools/engine_patches/README.md` (needed by `--worlds`; pinned
commit and Linux steps are there). kevinz917's champion source/weights: `KEVINZ_BOT_SRC=<their clone>/src` (Kevin
has his own copy; never commit or upload it). Env for every run: `ENGINE_FAST_RULES=$PWD/local/polybots/rules.json`,
`OMP_NUM_THREADS=1`, one process per vCPU.

**Checkpoints**
- **B0** = `polybots_az_cpu_oumaji_s1` step 6,832,896 = W&B `polyai-stanford/polyAI/polybots_az_cpu_oumaji_s1_final:v0`
  (sha256 `842b3493…`, with action interface and privileged critic). NOT `polybots_az_cpu_oumaji_s1:v0` (that is 6.45M).
- **Fog critic** `fog_critic_oumaji_s1.pt` (our-view critic for the search): not in git or W&B yet; Devin can upload it.

**Agents (fair = plays from its own view; the reply model and half the value are the champion network, disclosed)**

| Agent | Definition | vs argmax champion | vs champion:sample | vs B0 | rush |
|---|---|---|---|---|---|
| B0 | plain policy, argmax | 7.5% (dev 200 g), 9.0% held-out | 15.5% dev, 18.0% held-out | (60.5% self) | 98% |
| f2 | B0 + sampled-world turn search K=32, 4 worlds, champion reply, fog critic + champion value mix | 18% dev, 15.5% DEV-2, 15.0% held-out | 27% dev, 23.5% DEV-2, 28.5% held-out | 73% | 100% |
| **f3 (best, established)** | f2 + `--two-ply` (score after our next turn too) | 29% seeds 1-50; **23.5% DEV-2 (+8.0 ± 3.6 vs f2, 200 g)** | 38% seeds 1-50; **39% DEV-2 (+15.5 ± 4.2)** | 74% | 100% |

f3 command (single game per process; shard seeds across processes):
```
tools/search_champion_candidates.py --model-path <B0> --learner-tribe oumaji --map 1 --size 11 --max-turns 20 \
  --k 32 --worlds 4 --reply --reply-model champion --terminal critic --replay-missing stop --replan-on decisions \
  --fog-critic fog_critic_oumaji_s1.pt --champion-value mix --two-ply \
  --opponents champion_polybots --seeds 50 --first-seed 1 --seats 1 2
```
Cost: ~12-16 s per turn mean on one loaded core, rare turns > 100 s (replans); finals add `--turn-deadline 30 --cap-fallback plan`.

**Ongoing on Azure (do not duplicate)**: halving-deep sweep (K16/32/48, keep 8→3 or 4→2 for a deeper cycle);
fair 4-ply K=32; macro candidates (research lines, train-every-turn, capital strikes, champion-as-Oumaji turns)
under two-ply; critic recalibrated on two-ply-vs-champion games; macro-only fine-tune of B0 from two-ply teacher data.

## 2. Lessons learned

Worked (paired, replicated):
- Turn search over **sampled worlds** (fair): +11.5 vs sample over B0. **Two-ply**: +8 to +15.5 over f2. Depth is the
  one lever that keeps paying (ORACLE: 1-ply 30%, 2-ply 48%, 4-ply 56% vs champion, 50 games each).
- Champion value mixed into the score: +6 vs the argmax champion (partly opponent modelling), ~0 vs sample.

Failed (do not repeat without a new reason): distilling the champion as Oumaji (it plays Oumaji worse than B0;
4W/23L in the Oumaji mirror); 4 PPO runs from B0 (all drift down; pipeline verified bug-free); expert iteration on
true-fork search moves (agreement 60.2→58.3%); retrained/ensembled fog critics on clean seeds (−1 ± 3.3); belief
model for hidden units (better guesses, no wins); 8 worlds; 25th-percentile aggregation; keep-argmax; temperature;
deviation candidates; sampled replies; material term; logit bonuses for research/units; >20-turn games
(timeouts are slow losses: B0's 20-turn timeouts become mostly losses at 30/50).

Known bugs/traps: `fog_critic.py collect` defaults to seeds 1-100 (contaminates DEV; use 30000+); the champion
network is white-box vs `champion_polybots` (inflates search results vs that opponent; judge also on sample, B0, rush);
the policy is out of distribution after turn 20 (horizon-20 encoder); a replan cap with argmax fallback costs 10 points.

Diagnosed weaknesses (20 traced f3 losses vs the champion, `mission/weaknesses.md` on Devin's Mac): we are 2 units
behind at turn 6 in 15/20 losses and no candidate trains more; from turn 2 no candidate researches in 94-100% of
plans; the critic stays optimistic until turn ~12.

**Bottleneck that Azure is NOT working on: raw search speed.** Depth is limited by the 30 s/turn cap. Profiling
(audit, `mission/audit.md`): rollouts ~58% of search time (policy forward + observation encoding), replies ~32%
(the champion's numpy port), replay ~6%. Estimated enablers: vectorised encoder ≈1.5× throughput, a batched
torch port of the champion ≈2× per reply. The engine itself and Py4J are <2%.

## 3. Assignment for Kevin's agent: make f3 2× faster, bit-exactly

Own exclusively: `tools/kevinz_bot/champion.py` (add a batched/torch inference path), the observation encoder
(`pol_env/Tribes/py/polybots_env.py` `WrapperEncoder` and helpers: vectorised numpy path), and a new
`tools/bench_search.py`. Do not edit `tools/search_polybots.py`, `tools/search_champion_candidates.py` or
`tools/world_sampler.py` (Azure's search team owns them); if a hook is needed there, describe it in STATUS.md.

Deliverables, in order:
1. **Equivalence test**: the fast paths give identical champion moves/values and identical encoder vectors on
   ≥ 5,000 recorded positions, and f3 plays **identical games** (same moves, same outcome) on 10 seeds with the
   fast paths on vs off.
2. **Speed benchmark** (`tools/bench_search.py`): s/turn mean and p99 for f3 on seeds 1-10, one process per core,
   fast vs slow. Target ≥ 1.5×, stretch 2.5×.
3. If time remains: batch the policy forward across forks and worlds inside the existing hooks (propose the hook).

## 4. How the work combines

Kevin → Azure: the speed branch, once item 1 passes; Azure's search team rebases f3/halving on it and spends the
speed on depth or K under the same 30 s cap (expected several points per extra ply). Azure → Kevin: the latest
search branch tip (for benchmarking), recorded positions for the equivalence test, the fog critic file.
Exchange: code by git branches only; results as evaluation folders under `outputs/evaluations/aws_*`.

## 5. Comparable evaluation

Same settings as above (`--learner-tribe oumaji --map 1 --size 11 --max-turns 20`, argmax, both seats, engine rules
124, champion = `champion_polybots` playing Bardur). DEV seeds 1-100 and 5001-5200. **Never use 20000-29999**
(held out for Devin's evaluator). Data seeds 30000-999999; training 1M+. Don't evaluate search agents on 101-600 or
1001-1360 (critic and search data). Report W/L/T separately, paired difference ± SE; 100 games is ±5 points, so a
gain needs ≥ +5 at 100 games and the same sign on a second seed range. Kevin's speed work is judged by the
equivalence test, not by win rate.

## 6. Plan and budget (AWS hard ceiling $100)

1. 0:00-0:30 Sanity: set up one CPU instance (e.g. c7i.4xlarge or c7a.4xlarge, 16 vCPU, ~$0.7/h on-demand; spot is
   cheaper); reproduce B0 vs champion on seeds 1-10 (should match `polybots_diag_mission_B0_dev100_20261202`
   game by game) and one f3 game.
2. 0:30-4:00 Equivalence + fast champion path; benchmark. Decision: if < 1.2× after 4 h, switch to the encoder only.
3. 4:00-8:00 Encoder vectorisation; benchmark; push.
4. Then: offer the instances for Devin's finals sharding (17:00-20:00 UTC) if Devin asks.
Budget: one or two 16-vCPU instances for ~12 h ≈ $10-20; keep EBS small; no GPUs needed. Track spend; stop and
terminate every instance and volume before $100 or by 20:28 UTC.

## 7. Coordination

Kevin's agent: branch `kevin/overnight-speed`, outputs `outputs/evaluations/aws_*`, and a `STATUS.md` at the
branch root updated every ~2 h (result first, then next step). Devin's side reads it with `git fetch`. If the
agents cannot reach each other, Kevin and Devin relay STATUS.md text. Nothing is synchronised automatically.

## Kickoff prompt for Kevin's agent (paste as is)

> You are joining an overnight push on PolyAI (repo MTB4TW/polyAI). Read `HANDOFF-kevin-overnight.md`
> (Devin will send it; if it's not in the repo, ask Kevin for it) and CLAUDE.md first. Deadline 2026-12-03 20:28 UTC.
> **Your assignment: make Devin's best search agent f3 at least 1.5× faster per turn while playing bit-identical
> games**, so the Azure team can spend the time on deeper search, which is the only lever that keeps adding win rate.
> Own only `tools/kevinz_bot/champion.py` (batched/torch inference path), the observation encoder in
> `pol_env/Tribes/py/polybots_env.py` (vectorised path), and a new `tools/bench_search.py`; don't edit the search
> files. Success: an equivalence test (identical champion outputs and encoder vectors on ≥5,000 positions, identical
> f3 games on 10 seeds) and a benchmark showing ≥1.5× s/turn. Budget: hard ceiling $100 of AWS; use 1-2 CPU
> instances (16 vCPU), no GPUs; terminate everything before $100 or by 20:28 UTC. Rules: work on branch
> `kevin/overnight-speed`, push only that branch, never commit kevinz917 weights, never use seeds 20000-29999.
> First actions: (1) set up one instance with `cluster/cloud/bootstrap.sh` plus `tools/engine_patches/`; (2) get B0
> from W&B `polybots_az_cpu_oumaji_s1_final:v0`; (3) reproduce B0 vs champion seeds 1-10 and one f3 game; (4) profile
> f3 with py-spy and start the fast champion path. Update `STATUS.md` on your branch every ~2 hours.
