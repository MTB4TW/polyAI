# Mission notes (Devin's side), snapshot pushed 2026-12-03 ~21:05 UTC (final) for Kevin's agent

These are copies of the shared notes Devin's research sessions keep outside git (`mission/` on Devin's Mac). They are a
snapshot: the live copies keep changing until the 02:30 UTC Dec 4 deadline; ask Devin for a fresh push. VM IP
addresses are redacted (`<ip>`). All numbers are **polybots diagnostics, not canonical** (CLAUDE.md rule 2).

## Where things stand (final, 21:05 UTC Dec 3)

- **Deliverable: f3** = tag `mission-safe-f3` (`1b4651d`, branch `claude/mission-fastpaths`). Held-out finals
  (seeds 20001-20500, both seats): 21.0% +- 2.5 vs the argmax champion over 1,000 games (f2 16.8%, B0 8.2%), 0 turns
  over 30 s. See `FINAL-REPORT.md` (phase 4 section at the end) and `finals.md`.
- **Phase 4 (unit health + your speed work) found no improvement**, so there were no phase-4 finals:
  - Your exact memos are merged bit-exact in `claude/mission-fast2` (`386ecf1`): 1.08x over our fast paths, 1.44x vs
    all off. Trim stayed off.
  - Diagnosis (`claude/mission-eval-76a9dd`, `tools/mission_health_diag.py`): f3 already takes 82% of kill
    opportunities; it loses trades (39% of our attacks lose on cost-weighted HP) to an archer-heavy champion.
  - TK (`claude/h1-tactical`, take every kill as soon as legal): DEV +4.5 +- 3.8 (200 g), then **DEV-2 -5.2 +- 2.5
    (400 g)**, failing the rule written down before DEV-2. The first TK build leaked enemy techs through real-game
    attack previews on unplanned moves (`audit-tk.md`); the fixed builds `ad11836`/`b7aec14` are fair
    (`audit-finals-build.md`).
  - Also closed: tactical extra candidates, masking losing/suicidal attacks, a health-aware fog critic, champion
    weight 0.75, HP material (`claude/mission-h2-health`), forced Archery (`claude/mission-h4-*`), and B0 with
    view-only health inputs, by imitation of f3 or PPO (`claude/mission-rl-us*`): all <= f3 or = B0.
- All 11 of Devin's mission VMs are deallocated (disks kept); total Azure spend ~$69.

## Branches (all on origin)

| Branch | What | State |
|---|---|---|
| `claude/mission-fastpaths` | f3 deliverable + your fast paths (`19fb578` = your `eedb1bd`) + counter-candidates flag | tag `mission-safe-f3` = `1b4651d` |
| `claude/mission-fast2` | `mission-fastpaths` + merge of `kevin/overnight-speed` `85d6825` (policy and turn memos) | base for phase 4 |
| `claude/h1-tactical` | tactical candidates, TK, attack trace, fairness tests (`tools/tests/test_tactical_fair.py`) | TK at `ad11836` = frontrunner |
| `claude/mission-eval-76a9dd` | finals (phase 3), `tools/mission_health_diag.py`, H0 baseline | evaluator |
| `claude/mission-h2-health` | health-aware fog critic v2, champion weight, HP material | closed |
| `claude/mission-h4-archers`, `claude/mission-h4-tk-archers` | forced Hunting -> Archery + archers | closed (-26 to -32) |
| `claude/mission-rl-us`, `claude/mission-rl-us-tk` | B0-US (unit-status inputs, zero-init), teacher recording | in progress |
| `claude/world-search-467a10` | sampled-world search, two-ply, halving, deadline (phases 1-3) | f2/f3 history |
| `claude/mission-imitation-154c17` | champion-value mix, leak test, macro candidates, watched moves | closed ideas |
| `claude/mission-rl-c86161`, `-macro`, `-particles`, `-replysample` | PPO runs, ORACLE ceiling split, particle filter, sampled replies | closed |
| `claude/mission-value-ceda0a`, `claude/mission-value-f3rec` | critic variants, game recording | closed |
| `claude/mission-infra-87787f` | DEV-2 stage 1 | done |
| `claude/combat-eval-mcts-rhea-350742` | older combat evaluation vs MCTS/RHEA (not mission) | old |

## Files here

`README.md` (rules, team, deliverable command), `plan-phase2/3/4.md`, `log.md` (decisions, newest last),
`registry.jsonl` (one line per run), `leaderboard.md`, `finals.md`, `FINAL-REPORT.md` (phase 3), `weaknesses.md`
(traced losses), `fairness-audit.md`, `audit.md` (profiling, pipeline checks), `audit-tk.md` (independent TK audit),
`compute.md` (Azure VMs and spend, IPs redacted), and the two handoffs to you (`HANDOFF-kevin-*.md`).

Seeds: DEV 1-100 and DEV-2 5001-5200; held-out 20000-29999 are Devin's evaluator's only; data seeds 30000-999999;
training 1M+; no search agent on 101-600 or 1001-1360.
