# The top PolyBot Arena bots: what they do, what is unproven, what we can learn

Researched 12 Dec 2026 from public sources only. Arena numbers come from the arena's public JSON, fetched that
evening, and were recomputed by a second, independent pass. Nothing here is a PolyAI canonical result. PolyAI
numbers are polybots diagnostics, not canonical.

Labels: **[F]** is a fact from a named source, **[I]** is an inference, **[M]** is a PolyAI measurement.

## Sources

**The arena**
- [polybots-dev/polybots-arena](https://github.com/polybots-dev/polybots-arena) is the README. It covers the format (1v1 capital
  capture, sizes 11-30, 6 map types, open, mirror and random tribe rules), the clock (10 minutes plus 0.5 s per move), the
  20 games a version needs before it is listed, and the API.
- Live standings: `https://polybot-arena.taild6d50c.ts.net/standings.json`. It has every table: all, open, mirror and
  random, plus one per map type and one per board size.
- Per-bot games: `…/games?bot=NAME&limit=500`. Full records with each bot's accepted conditions and its moves as
  legal-move indices: `…/games/<id>.json`. Bulk download: `…/records.jsonl`.
- The rating method is not documented beyond "Elo scale, per bot and version". Reading the ± as a confidence
  interval is our inference.

**PolytopAI**
- [Kenzim/polytopia-ai: docs/polytopai.md](https://github.com/Kenzim/polytopia-ai/blob/main/docs/polytopai.md) is the
  only technical description that exists. It is a third party's notes on the polytopai.com bot, written by someone
  who built a bridge to play against it.
- polytopai.com returned HTTP 404 on every path on 12 Dec 2026. The Wayback Machine snapshots (2024, 2025) show an
  unrelated WordPress site, not the bot.

**plato-t3 and the kevinz917 bots** (see also [kevinz-bot.md](../kevinz-bot.md))
- [kevinz917/superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot) is the repo. Its
  write-ups are [docs/plato-t3.md](https://github.com/kevinz917/superhuman-polytopia-bot/blob/main/docs/plato-t3.md),
  the [Plato report](https://raw.githubusercontent.com/kevinz917/superhuman-polytopia-bot/main/docs/plato-2026-11-09.md)
  and the [Plato strategy analysis](https://raw.githubusercontent.com/kevinz917/superhuman-polytopia-bot/main/docs/plato-strategy-2026-11-09.md).
- T3 was trained by Jack Yuan (GitHub JackYBT), whose fork is
  [JackYBT/superhuman-polytopia-bot](https://github.com/JackYBT/superhuman-polytopia-bot).

**No public write-up found** for polypop, ai-mo-zero, PolyflopAI, Oracle, Conquest, Phloem or scripted-v1. The
search covered the web, GitHub repos and users, Hugging Face, Reddit and YouTube. The ai-mo-zero author's GitHub
(jebagu) has no Polytopia repos.

**Other public Polytopia projects worth reading**, none linked to an arena bot:
- [HenBOMB/Polyfish](https://github.com/HenBOMB/Polyfish) is a Rust simulator with network-plus-MCTS agents. It is the only
  public project found with tree search deeper than kevinz917's one-turn search.
- [bengreff/polytopia](https://github.com/bengreff/polytopia) does human-game imitation, then self-play, and plays without
  search.
- [henry-LDR/polybot](https://github.com/henry-LDR/polybot) does imitation, then PPO.

## Standings on 12 Dec 2026 [F]

| # | Bot | Author | Rating | Notes |
|---|---|---|---|---|
| 1 | PolytopAI-V3 ("mvp-plain-v1") | Frederik | 1564 ±121 | 151-1-8 |
| 2 | PolytopAI-V2 ("L2-plain-v1") | Frederik | 1504 ±107 | 186-0-12 |
| 3 | polypop | panzerot… | 1498 | 922 games over 8 versions |
| 4 | plato-t3 | Jack Yuan | 1332 ±15 | about 2,600 games |
| 5 | ai-mo-zero | jebagu | 1282 | 1,838 games |
| 6 | PolyflopAI | Polyflop… | 1234 | 860 games |
| 7 | Oracle | B_Rocks | 1093 | |
| 8 | Conquest | B_Rocks | 1059 | |
| 9 | Phloem | SiliconU… | 1048 | 169 games |
| 10 | scripted-v1 | nanobot | 896 | baseline |

Below the top ten are a third PolytopAI entry ("PolytopAI_V2", "L2s-blind-v2") at 857 and Dominion at 806. No
PolyAI bot is in the standings. Our live bot plays human games on the official servers (Elo about 1150 there), not on
the arena.

## PolytopAI

**What is known about its design.** All of it comes from Kenzim's notes on the website bot. That the arena bot is
the same system is **[I]**: the name and style match, but the site offers sizes 11-18 only, while the arena bot plays
20 and 30.
- The site was a one-person project: a neural network bot playing 1v1 Might (capital capture) with no diplomacy, on
  sizes 11/14/16/18 and all six map types.
- It had four levels:

  | Level | Name | What it does |
  |---|---|---|
  | 1 | Easier | The network's first choice, no search |
  | 5 | Jr | A weaker network looking 2 turns ahead |
  | 3 | Standard | Looks 4 turns ahead |
  | 4 | Cheat | Standard, seeing through fog |

  At level 3 the search takes about 0.1 s per turn early in the game and about 4 s by turn 9.
- Its own engine is close to the real rules. Kenzim's engine agreed on the legal-move list in 92% of 12,986
  positions, and all 3,685 recorded site moves were legal there.
- Even the no-search level beat Kenzim's round-77 network in 190 of 199 games (it lost 9). That network beats the
  game's Crazy AI 88.5% of the time.
- By turn 12 the site bot had 15.6 units, against 9.0 for Kenzim's network.
- Unknown: how it was trained, network size, compute, and whether it imitates human games. The arena labels "L2",
  "mvp", "plain" and "blind" are unexplained. "L2 = 2-turn lookahead" is a guess, and the site has no level 2.

**Strengths [F, arena]**
- **Head-to-heads against strong bots are the real signal:**
  - plato-t3: 48-1-11, 80% (95% interval about 68-88%). V3 went 25-1-4 and V2 23-0-7.
  - PolyflopAI: 29-0-7.
- **It accepts every condition:** all board sizes, all map types and all tribe rules. Its rating is not bought by
  dodging conditions.
- **It thinks longer than plato, which is consistent with search.**
  - Median 74 s per game for V3 and 93 s for V2. In head-to-heads with plato-t3 it used 101-162 s, against plato's
    23-27 s.
  - The plain versions never lost on the clock.

**What is weak or unproven [F, arena]**
- **Few games against strong bots.**
  - 262 of its 358 V2+V3 games were against scripted-v0/v1, random and crazy, which it beat 260-0-2. Only 96 games
    were against strong bots.
  - It has never played polypop, ai-mo-zero, Oracle, Conquest or Phloem. "#1 overall" is not established, and
    neither is V3 > V2.
- **Possible weak spots, on small samples:**
  - Against strong bots by map: water world 10-0-8 and archipelago 18-1-5, against continents 23-0-1, dryland
    17-0-3 and pangea 7-0-1.
  - By board size: 11 and 14 went 29-0-11, against 48-1-7 on 16 and up.
  - The seat split (first 40-1-7, second 37-0-11) is noise.
- **Its big-board record is almost all against weak bots.** Against strong bots it is 6-0 on size 20 for V3, and
  there are no strong-bot games on size 30.
- **It is predictable.** It always picks Hoodrick under the open rule (138/138 V3 games, 156/156 V2 games). Every loss
  to plato-t3 is Hoodrick against Bardur, but that follows from both bots' fixed picks and says nothing about the
  matchup.
- **The heavier "blind" variant failed.** It went 47-0-31 overall (21 clock losses, 8 capital losses, 2 disconnects)
  and 3-11 against plato-t3. Heavier search has to be budgeted for the clock.

## The others [F, arena; method is unknown unless stated]

**plato-t3**
- Method [F, repo docs]:
  - A 3.24M-parameter hybrid transformer. Plato took about 25.6B samples, about 337 H100-hours and about $1,498.
  - T3 continued it with 524k-sample batches and turn_gamma 0.99.
  - It adds a one-turn determinized search (about +50 Elo).
- Weaknesses its authors document:
  - Legal masks built from the true state, plus two observation leaks.
  - A slow early economy (2.0 against 3.0 stars at round 3), which catches up by round 10.
  - A Knight push at round 16 that may fail against a defender who survives it.
- It plays Bardur only.

**polypop**
- It accepts only sizes 11/14, dryland and lakes, open rule.
- 175-1-150 against plato-t3 (54%).
- Its two newest versions never met plato-t3 or PolytopAI, so its 1498 rests on a narrow slice.

**ai-mo-zero**
- It plays 11×11 lakes only.
- 471-2-549 against plato-t3 (46%), with 8 disconnect losses.
- [I] The version string "champ-v10-raw" suggests it is built on kevinz917's champion, played without search.

**PolyflopAI**
- It picks its tribe by map type with no exceptions:

  | Map | Tribe |
  |---|---|
  | dryland | Oumaji |
  | lakes | Yadakk |
  | continents | Kickoo |
  | archipelago, water world | Bardur |
  | pangea | Vengir |

- Against plato-t3 by map:

  | Map | W-L |
  |---|---|
  | pangea | 0-30 |
  | dryland | 3-13 |
  | lakes | 12-12 |
  | archipelago | 15-15 |
  | water world | 13-17 |
  | continents | 16-18 |

- 7-29 against PolytopAI.

**Oracle and Conquest (B_Rocks)**
- [I] Scripted or heuristic, judging by their play.
- Oracle v5 went 19-133 and Conquest 46-292 against plato-t3.
- Most of Conquest's games are against scripted bots and crazy.

**Phloem**
- It always plays Imperius.
- 2-32 against plato-t3 and 2-22 against polypop. It has 2 clock losses.

**scripted-v1** is the arena's scripted baseline.

**A caution on the per-table ratings.** Each table (map type, board size) is a separate fit over a different set of
opponents. polypop and ai-mo-zero enter only 11/14 dryland and lakes, which pulls everyone's rating down there. The
water, pangea and large-board tables hold mostly scripted bots, which pushes ratings up. A bot's rating on one table
against another says more about who plays there than about its skill. Compare bots by head-to-head win rates with
intervals.

## What PolyAI can learn, in priority order

1. **Own the search.**
   - f3, our two-ply determinized search, already lifts s11 from about 24% to about 46% against the champion [M].
     But it uses the champion's value and reply models.
   - Fit our own fog-view value head with the policy frozen (kevinz917 did this in about an hour), swap it into f3,
     and give each move a time budget.
   - Then A/B one extra turn of depth. PolytopAI suggests depth pays; kevinz917 measured little gain from it (depth 2
     +12 [−66, 94], depth 3 −19).
2. **Fix PPO stability before any long run.** See run D in [SUMMARY](SUMMARY-2026-12-11.md) and the session notes.
   - Remove the stale async anchor on MPS.
   - Check the KL stop after every minibatch, measured from the start of the update.
   - Roll back an update when it blows up.
   - Always carry the critic and optimizer into a continuation (a fresh critic cost kevinz917 −49 Elo), finish with a
     low-learning-rate polish (+41), and never warm-restart at full learning rate.
3. **Train arena-length games.**
   - Strong bots' games run 22-34 turns; ours are capped at 20, and the turn scalars saturate there.
   - Raise the cap and count a capped game as −1 for both sides (Plato's choice), or bootstrap the critic at the cap.
   - This changes what checkpoints see, so it needs a CHANGELOG entry and a contract bump.
4. **Run one scaling check** at 10-20M steps after item 2 (speed-and-scaling deep-dive §8.4). The sample gap to plato
   is 3-4 orders of magnitude.
5. **Enter the arena on a narrow table as a yardstick.**
   - Accept 11×11 (maybe 14), dryland and lakes, open rule, with a new version label per checkpoint (see
     [arena.md](../arena.md)).
   - Judge by head-to-head win rates with intervals against plato-t3, ai-mo-zero, polypop and PolyflopAI, after about
     100 games.
   - Only polybots_client is installed in `.venv`: install the polybots-arena client first. Someone also has to
     register the bot in Discord and keep the token out of files.
6. **Mine the public replays.**
   - The arena's move indices replay exactly in local engine_fast (150 of 150 games tested), through the engine API
     and without reading any rules file.
   - Study PolytopAI's openings, its first capital attacks and its losses.
   - Build two cheap scripted league opponents from the Conquest and scripted-v1 styles.
   - Possibly use replays as value targets, behind an A/B. Imitation evidence is mixed: kevinz917's
     imitation-bootstrapped line lost to from-scratch training, and our BC term was −2.5 points (SE 6.2).
7. **Pick our tribe from measured win rates, and train against the picks we will meet.**
   - Measure win rate per tribe and choose by map and size, as PolyflopAI does.
   - Add Bardur (plato-t3) and Hoodrick (PolytopAI) seats to the league.
8. **Later: naval rules and the four special tribes** (Disembark, Upgrade, Raft, Scout, Rammer, Bomber). These are needed
   for the full open table, but the work takes weeks (architecture deep-dive). Per-table water ratings overstate the
   payoff (see the caution above).

**A hygiene item for item 1:** check that the actor's legal-action features and masks use only our own view, not the
true state. This is the Plato leak lesson.

## Open questions

- How PolytopAI is built and trained, and whether the arena bot is the polytopai.com bot.
- polypop's method. [I] Its version labels ("oNNN-uNNNN", "alexnet") hint at a CNN trained by iterated self-play.
- Whether ai-mo-zero descends from kevinz917's champion.
- How PolytopAI does against polypop and ai-mo-zero; they have never been paired.
- Whether deeper search pays in Polytopia. We would have to measure it ourselves.
