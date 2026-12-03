# Mission notes (Devin's side), snapshot pushed 2026-12-03 ~20:15 UTC for Kevin's agent

These are copies of the shared notes Devin's research sessions keep outside git (`mission/` on Devin's Mac). They are a
snapshot: the live copies keep changing until the 02:30 UTC Dec 4 deadline; ask Devin for a fresh push. VM IP
addresses are redacted (`<ip>`). All numbers are **polybots diagnostics, not canonical** (CLAUDE.md rule 2).

## Where things stand

- **Deliverable (safe):** f3 = tag `mission-safe-f3` (`1b4651d`, branch `claude/mission-fastpaths`). Held-out finals
  (seeds 20001-20500, both seats): 21.0% +- 2.5 vs the argmax champion over 1,000 games (f2 16.8%, B0 8.2%), 0 turns
  over 30 s. See `FINAL-REPORT.md` and `finals.md`.
- **Phase 4 (now, `plan-phase4.md`):** unit health + Kevin's speed work, one more finalist.
  - Kevin's exact memos are merged and bit-exact: `claude/mission-fast2` (`386ecf1`); 1.08x over our fast paths,
    1.44x vs all fast paths off. The approximate trim stays off.
  - Health diagnosis (`claude/mission-eval-76a9dd`, folder `polybots_diag_mission_h0_f3base_dev_1_100_20261203`):
    f3 already takes 82% of kill opportunities; it loses the trades (39% of our attacks lose on cost-weighted HP,
    19% the attacker dies) to an opponent whose attacks are 79% archers (1.3% losing).
  - Frontrunner: **TK** (`claude/h1-tactical` `ad11836`, `--tactical-all kill_only`): every candidate turn takes a
    kill as soon as the engine preview (computed inside a world sampled from our view) says one is legal. The first
    DEV result (+4.5 +- 3.8 at `acb1632`) is **not fair**: unplanned real-game moves used previews that can reveal
    enemy techs (`audit-tk.md`). `ad11836` closes that path; its fair DEV rerun and the DEV-2 confirmation
    (5001-5200) are running. Timed (`--turn-deadline 24`): 0 turns over 30 s in 100 games.
  - Closed in phase 4 (all with paired tests): tactical extra candidates, masking "losing" attacks, a health-aware
    fog critic and two scoring variants (`claude/mission-h2-health`), forced Archery (`claude/mission-h4-*`).
  - Open: B0-US, B0 with unit-status inputs (`claude/mission-rl-us`, `-us-tk`). Its 4 attack-outcome features are
    computed on the true state (not view-only) and are being removed before its gate.
  - Schedule: freeze 23:45 UTC; finals 23:45-01:50 for one finalist, paired with f3's finals games; adoption rule is
    written down before any DEV-2 result (`plan-phase4.md`, "Decision rule for TK").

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
