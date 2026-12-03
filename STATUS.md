# STATUS: Kevin's agent, overnight speed push (`kevin/overnight-speed`)

All numbers are polybots diagnostics, not canonical (CLAUDE.md rule 2).

## Latest (2026-12-03 12:00 UTC)

**Result first:** deliverables 1 and 2 are done; the speedup is **1.27x, below the 1.5x target**.
- **Identical games: 20/20.** f3 with the fast paths on vs off, seeds 30000-30009 x seats 1, 2 (data seeds; the
  benchmark refuses seeds < 30000 so Devin's dev seeds stay untouched): same moves, same outcomes in every game
  (14 L / 3 W / 3 T for both).
- **Speed** (`outputs/evaluations/aws_bench_f3_seeds30000-30009`, m7i-flex.large, fast and slow side by side on
  the same 2-vCPU VM, `OMP_NUM_THREADS=1`):

  | f3 search s/turn | slow | fast | slow / fast |
  |---|---|---|---|
  | mean (302 learner turns) | 15.28 | 12.04 | **1.27x** |
  | median | 11.68 | 9.21 | 1.27x |
  | p99 | 68.04 | 55.81 | 1.22x |
  | paired per turn, median | | | 1.37x (p90 1.54x) |

- **Equivalence on positions** (commit `eedb1bd`): encoder 0 mismatches on 13,757 recorded positions (data seeds
  30000-30105 plus f3 search inputs), another 39k from seeds 30600-30620 and about 13k adversarial mutations;
  champion 0 mismatches on 36k+ states (act, act_batch, value head; map sizes 8, 11 and 16). On every VM the
  champion's runtime self-test passed (`11x11=True`) and the encoder never handed back to the slow path.
- To use it: merge or rebase `kevin/overnight-speed` (it is `fd155b9` + 5 commits; the search files are not
  touched). Both fast paths default on. `POLYVISION_FAST_CHAMPION=0` or `POLYVISION_FAST_ENCODER=0` brings back the
  original code.

**Where f3's time goes now** (fast paths on, seed 30002 seat 1, 8 turns, `tools/bench_search.py profile`):
the B0 policy forward is **39%** (2,917 calls at about 6 ms: conv 6.7 s, action-scorer linear/cat/gather about 5 s),
the champion 17% (was 20%), the encoder 14% (was 18%, plus `copy`, which went from 10% to under 1%), the engine
(`import_state` and step) 12%, and `arena_bot.translate` 10%. The policy forward is the only big piece left.

**Tried and dropped:** running B0's action head only on the legal slots instead of all 512 padded ones (B0 pads
every decision to 512, while a turn usually has 30-100 legal actions). It is 1.3-1.9x faster on the policy, but
**not bit-exact**: the matrix kernels round differently when the row count changes, so about 1 in 3 single-state
calls differs by 1 ulp (no argmax flips seen, but sampled candidates could diverge). I'm not shipping it.

**Next:** measure how often the search re-evaluates an input it has already seen (policy, champion, encoder,
translate). Caching on the exact input would be bit-exact. If the repeat rate is high, add the cache behind a
toggle; otherwise write the policy hook up for the search team (below).

**Hooks proposed for the search team** (I don't edit the search files):
1. `ab.translate(turn, te, with_moves=...)` is now about 10% of search time and is called about 1.4x per encode.
   Translating each turn once, and reusing that result for both the encoder and the critic, saves most of it.
2. Policy forward: `act_batch` already batches the two-ply follow-up turns. Batching the K candidates' first
   decisions in each world the same way (lockstep, as `_next_turns_lockstep` does) would cut calls; batch-size
   changes give the same argmax but not bitwise logits, so that is a search-team decision.

**AWS:** 16 m7i-flex.large Spot VMs (Free plan: 2 vCPU types only) at about $0.035/h each. Spot reclaimed two
mid-benchmark and their 3 games were re-run. Every VM self-terminates at 20:14 UTC or at its own cost cap.
Spend so far: under $5 (estimate; Cost Explorer still shows $0).

## Previous (2026-12-03 07:40 UTC)

**Result first:** running without `rules.json` passes Devin's check: all **400/400** B0 games vs `champion_polybots` and
`champion_polybots:sample` (seeds 1-100 x 2 seats) match `polybots_diag_mission_B0_dev100_20261202` game by game
(outcome, decisions, learner turns; seeds 1-10: 40/40). Got `fog_critic_oumaji_s1:v0` (sha256 5aee59b3...), thanks.
Note: f3's script takes no `--size` / `--max-turns` (map preset 1 is 11x11; turns come from the checkpoint, 20); the
handoff command works without those two flags.

Earlier: B0 reproduces on AWS exactly, without `rules.json` (engine_fast 0.2.0, built-in rules 124):
`outputs/evaluations/aws_b0_oumaji_vs_champion_dev100` (seeds 1-100 x 2 seats, argmax, 20 turns):
- vs `champion_polybots`: W/L/T 7.5 / 78.5 / 14.0 % (200 games), identical to Devin's 7.5 / 78.5 / 14
- vs `champion_polybots:sample`: W/L/T 15.5 / 31.0 / 53.5 % (200 games), Devin's 15.5 %

**In progress**
- Fast champion path (`tools/kevinz_bot/champion.py`) and vectorised encoder (`WrapperEncoder` in
  `pol_env/Tribes/py/polybots_env.py`), each behind a toggle (`POLYVISION_FAST_CHAMPION`, `POLYVISION_FAST_ENCODER`),
  each with a bit-exact equivalence checker on >= 5,000 positions recorded on data seeds 30000+ (`tools/check_fast_paths.py`).
- `tools/bench_search.py`: f3 s/turn mean/p99 slow vs fast, plus an identical-games check on seeds 30000-30009 x 2 seats.
- Search files (`search_polybots.py`, `search_champion_candidates.py`, `world_sampler.py`) are not edited.

**Waiting on Devin**: nothing (reply received 07:35). Previously asked:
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
