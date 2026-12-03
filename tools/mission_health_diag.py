"""Health-tactics diagnostics for polybots search agents (mission phase 4, track H0; diagnostic, not canonical).

Two modes.

  run: play a search agent from a frozen checkout (the current directory) unchanged, with read-only hooks that write
  one trace per game to $HEALTH_DIR/health_s<seed>_seat<seat>.jsonl:

      cd <frozen checkout> && HEALTH_DIR=out/health python <this file> run <search_champion_candidates.py flags>

  The hooks never change a move: they read the real game's legal moves and the engine's attack previews before each
  move is played, and count kills in the search's own candidate rollouts. Same games as without them.

  summary: per-game health metrics from one or more trace folders, means with 95% intervals, and paired differences
  (seed by seed, seat by seat) against a baseline folder:

      python tools/mission_health_diag.py summary CANDIDATE_DIR [--baseline F3_DIR] [--json out.json]

Trace events (one JSON object per line):
  dec   every move of the real game: side ("us"/"them"), t (the mover's turns ended), kind; for attacks the attacker's
        and defender's type, hp, max hp and cost, the engine preview (dealt, taken, kills, attacker dies); on our
        decisions `kt` = the enemy tiles a legal attack would kill (per the engine preview) and `skt` = those where
        our attacker survives.
  heur  the arena bot's heuristic move (it reads the real turn's previews) used on our real turn.
  army  at the first decision of each of our turns: both sides' units (count, cost, cost x hp / max hp).
  plan  each candidate set the search scored: our turn, the replan number, the chosen fork and for every unique
        candidate (fork, score, attacks, kills in its own rollout of our turn in its home world).
  end   the game's outcome.

Metrics per game (see `game_metrics`): kill opportunities (distinct enemy units killable during one of our turns)
and how many of them we killed that turn; turns with a kill available and none taken; our attacks where the
attacker dies or takes more cost-weighted HP than it deals (cost x hp / max hp); units lost; kills both sides and
the kill ratio; HP-weighted army value both sides at the start of our turns 6, 8 and 12; and from the plan log,
for turns where a kill was available at the planned decision but the chosen candidate takes none, whether any
candidate took one (a score problem) or none did (a candidate problem).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

PREVIEW_KILLS, PREVIEW_ATTACKER_DIES, PREVIEW_RETALIATION = 1, 2, 4
ARMY_TURNS = (6, 8, 12)


# --- pure helpers (tested in tools/tests/test_mission_health_diag.py) ------------------------------------------

def hp_value(unit: dict) -> float:
    """Cost-weighted health: cost x hp / max hp (0 for a unit without max hp)."""
    m = float(unit.get("maxHp") or 0)
    return float(unit.get("cost", 0)) * float(unit.get("hp", 0)) / m if m > 0 else 0.0


def classify_attack(att: dict, dfn: dict, dealt: int, taken: int, flags: int) -> dict:
    """One attack from the engine preview: kill, attacker dies, and the cost-weighted HP each side loses.
    A losing trade: the attacker dies, or (no kill) the attacker loses more cost-weighted HP than it removes."""
    kill = bool(flags & PREVIEW_KILLS)
    dies = bool(flags & PREVIEW_ATTACKER_DIES)
    taken = taken if flags & PREVIEW_RETALIATION or dies else 0
    am, dm = float(att.get("maxHp") or 0), float(dfn.get("maxHp") or 0)
    lost_by_def = float(dfn.get("cost", 0)) * min(dealt, dfn.get("hp", dealt)) / dm if dm > 0 else 0.0
    lost_by_att = float(att.get("cost", 0)) * min(taken, att.get("hp", taken)) / am if am > 0 else 0.0
    if dies:
        lost_by_att = hp_value(att)
    if kill:
        lost_by_def = hp_value(dfn)
    return {"kill": kill, "dies": dies, "cw_dealt": lost_by_def, "cw_taken": lost_by_att,
            "losing": dies or (not kill and lost_by_att > lost_by_def)}


def army_value(units: list) -> dict:
    return {"n": len(units), "cost": sum(float(u.get("cost", 0)) for u in units),
            "hpv": round(sum(hp_value(u) for u in units), 3)}


def game_metrics(events: list) -> dict:
    """Per-game metrics from one trace (list of event dicts)."""
    m = defaultdict(float)
    end = next((e for e in events if e["e"] == "end"), {})
    m["win"] = float(end.get("outcome") == "win")
    turn_targets = defaultdict(set)   # our turn -> enemy tiles killable at some decision of it
    turn_safe = defaultdict(set)
    turn_killed = defaultdict(set)    # our turn -> enemy tiles we killed
    our_turns = set()
    army = {}
    plans_by_turn = {}
    pending_plan = None
    for e in events:
        if e["e"] == "plan":
            pending_plan = e
            continue
        if e["e"] == "heur":
            m["real_heuristic_moves"] += 1
            continue
        if e["e"] == "army":
            army[e["t"]] = e
            continue
        if e["e"] != "dec":
            continue
        t = e["t"]
        if e["side"] == "us":
            our_turns.add(t)
            kt = set(e.get("kt", ()))
            turn_targets[t] |= kt
            turn_safe[t] |= set(e.get("skt", ()))
            if pending_plan is not None:
                if pending_plan.get("r", 0) == 0 and t not in plans_by_turn:
                    plans_by_turn[t] = (pending_plan, bool(kt))
                pending_plan = None
        if e["kind"] != "Attack" or "pv" not in e:
            continue
        dealt, taken, flags = e["pv"]
        c = classify_attack(e["att"], e["def"], dealt, taken, flags)
        side = "ours" if e["side"] == "us" else "theirs"
        m[f"attacks_{side}"] += 1
        m[f"kills_{side}"] += c["kill"]
        m[f"attacker_dies_{side}"] += c["dies"]
        m[f"losing_trades_{side}"] += c["losing"]
        m[f"cw_dealt_{side}"] += c["cw_dealt"]
        m[f"cw_taken_{side}"] += c["cw_taken"]
        if side == "ours" and c["kill"]:
            turn_killed[t].add(e["dst"])
    m["our_turns"] = len(our_turns)
    m["units_lost"] = m["kills_theirs"]
    for t in our_turns:
        opp = turn_targets[t]
        m["kill_opps"] += len(opp)
        m["kill_opps_taken"] += len(opp & turn_killed[t])
        m["safe_kill_opps"] += len(turn_safe[t])
        m["safe_kill_opps_taken"] += len(turn_safe[t] & turn_killed[t])
        if opp:
            m["turns_kill_avail"] += 1
            m["turns_kill_missed"] += int(not turn_killed[t])
    for t, (plan, avail) in plans_by_turn.items():
        if not avail:
            continue
        cands = plan["cands"]
        chosen = next((c for c in cands if c[0] == plan["chosen_k"]), None)
        m["plan_turns_kill_avail"] += 1
        if chosen is not None and chosen[3] > 0:
            m["plan_chosen_kills"] += 1
        elif any(c[3] > 0 for c in cands):
            m["plan_score_problem"] += 1      # a candidate took a kill; another was chosen
        else:
            m["plan_candidate_problem"] += 1  # no candidate took a kill
    for t in ARMY_TURNS:
        a = army.get(t)
        if a is not None:
            m[f"army_ours_t{t}"] = a["us"]["hpv"]
            m[f"army_theirs_t{t}"] = a["them"]["hpv"]
            m[f"army_diff_t{t}"] = a["us"]["hpv"] - a["them"]["hpv"]
    return dict(m)


def load_traces(folder: Path) -> dict:
    """{(seed, seat): [events]} from every health_s*_seat*.jsonl under `folder` (searched recursively)."""
    out = {}
    for p in sorted(Path(folder).rglob("health_s*_seat*.jsonl")):
        events = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        end = next((e for e in events if e["e"] == "end"), None)
        if end is None:
            continue  # unfinished game
        out[(int(end["seed"]), int(end["seat"]))] = events
    return out


RATES = {  # name: (numerator, denominator), pooled over games
    "kill_opps_taken_rate": ("kill_opps_taken", "kill_opps"),
    "safe_kill_opps_taken_rate": ("safe_kill_opps_taken", "safe_kill_opps"),
    "turns_kill_missed_rate": ("turns_kill_missed", "turns_kill_avail"),
    "losing_trade_rate_ours": ("losing_trades_ours", "attacks_ours"),
    "attacker_dies_rate_ours": ("attacker_dies_ours", "attacks_ours"),
    "losing_trade_rate_theirs": ("losing_trades_theirs", "attacks_theirs"),
    "kill_ratio": ("kills_ours", "kills_theirs"),
    "plan_score_problem_share": ("plan_score_problem", "plan_turns_kill_avail"),
    "plan_candidate_problem_share": ("plan_candidate_problem", "plan_turns_kill_avail"),
}
MEANS = ("win", "kill_opps", "kill_opps_taken", "turns_kill_avail", "turns_kill_missed", "attacks_ours",
         "losing_trades_ours", "attacker_dies_ours", "kills_ours", "kills_theirs", "units_lost",
         "cw_dealt_ours", "cw_taken_ours", "plan_turns_kill_avail", "plan_chosen_kills", "plan_score_problem",
         "plan_candidate_problem", "real_heuristic_moves") + tuple(f"army_{s}_t{t}" for t in ARMY_TURNS for s in ("ours", "theirs", "diff"))


def _mean_ci(xs):
    n = len(xs)
    if not n:
        return None, None, 0
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return mu, 1.96 * sd / math.sqrt(n), n


def summarize(games: dict) -> dict:
    per = {k: game_metrics(v) for k, v in games.items()}
    out = {"games": len(per)}
    for name in MEANS:
        xs = [g.get(name, 0.0) for g in per.values() if name in g or not name.startswith("army")]
        mu, ci, n = _mean_ci(xs)
        out[name] = {"mean": mu, "ci95": ci, "n": n}
    for name, (a, b) in RATES.items():
        num = sum(g.get(a, 0.0) for g in per.values())
        den = sum(g.get(b, 0.0) for g in per.values())
        out[name] = num / den if den else None
    return out


def paired(cand: dict, base: dict) -> dict:
    """Mean per-game difference (candidate - baseline) over (seed, seat) pairs in both, with 1 SE."""
    keys = sorted(set(cand) & set(base))
    pc = {k: game_metrics(cand[k]) for k in keys}
    pb = {k: game_metrics(base[k]) for k in keys}
    out = {"pairs": len(keys)}
    for name in MEANS:
        ds = [pc[k].get(name, 0.0) - pb[k].get(name, 0.0) for k in keys
              if not name.startswith("army") or (name in pc[k] and name in pb[k])]
        mu, ci, n = _mean_ci(ds)
        out[name] = {"diff": mu, "se": ci / 1.96 if ci is not None else None, "n": n}
    return out


def _fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def print_summary(label, s, file=sys.stdout):
    print(f"## {label}: {s['games']} games", file=file)
    for name in MEANS:
        v = s[name]
        print(f"  {name:28s} {_fmt(v['mean'])} +- {_fmt(v['ci95'])} (n={v['n']})", file=file)
    for name in RATES:
        print(f"  {name:28s} {_fmt(s[name], 3)}", file=file)


def summary_main(argv):
    ap = argparse.ArgumentParser(prog="mission_health_diag.py summary")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    cand = load_traces(a.folder)
    res = {"candidate": str(a.folder), "summary": summarize(cand)}
    print_summary(str(a.folder), res["summary"])
    if a.baseline:
        base = load_traces(a.baseline)
        res["baseline"] = str(a.baseline)
        res["baseline_summary"] = summarize(base)
        res["paired"] = paired(cand, base)
        print_summary(str(a.baseline), res["baseline_summary"])
        print(f"## paired (candidate - baseline), {res['paired']['pairs']} games, +- 1 SE")
        for name in MEANS:
            v = res["paired"][name]
            print(f"  {name:28s} {_fmt(v['diff'])} +- {_fmt(v['se'])} (n={v['n']})")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")


# --- run mode: read-only hooks on a frozen checkout -------------------------------------------------------------

def install_hooks(ev, sp, pe, out_dir: Path):
    """Hook ev.play_game (real-game trace), pe.EngineGame.play (kills in candidate rollouts) and sp.max (candidate
    sets). Moves and scores are only read."""
    import builtins
    ab = pe.ab
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = {"log": None, "seat": None, "game": None}
    cand = {"on": False, "sim": None, "n": 1, "me": None, "att": {}, "kill": {}, "ended": set(), "t": None, "r": 0}

    def write(obj):
        if cur["log"] is not None:
            cur["log"].write(json.dumps(obj, separators=(",", ":")) + "\n")

    def unit_at(p, x, y):
        k = int(p["unit_kind"][x, y])
        name = ab.UNIT_TO_OURS.get(k, "WARRIOR")
        cost, hp, _mov, _rng = pe.UNIT_STATS.get(name, pe.UNIT_STATS["WARRIOR"])
        vet = int(p["unit_veteran"][x, y]) == 1
        return {"type": name, "hp": int(p["unit_health"][x, y]), "maxHp": hp + (pe.VETERAN_HEALTH if vet else 0),
                "cost": cost, "owner": int(p["unit_owner"][x, y])}

    def side_units(view):
        return pe._side_records(view, 0, pe.UNIT_STATS)["units"]

    def play_game(game, g, *a, **kw):
        log = open(out_dir / f"health_s{g.seed}_seat{g.seat}.jsonl", "w")
        cur["log"], cur["seat"], cur["game"] = log, g.seat, game
        real = game.play
        state = {"last_turn_logged": None}

        def play(i):
            t_obj = game.turn()
            mover = game.mover()
            t = int(game.turns_ended.get(mover, 0))
            us = mover == g.seat
            if us and state["last_turn_logged"] != t:
                state["last_turn_logged"] = t
                them = game.other_turn()
                write({"e": "army", "t": t, "us": army_value(side_units(t_obj)),
                       "them": army_value(side_units(them))})
            kind = pe.move_kind(t_obj, i)
            row = {"e": "dec", "side": "us" if us else "them", "t": t, "kind": kind}
            moves = t_obj.moves
            pv = t_obj.previews
            size = int(t_obj.size)
            p = ab.planes(t_obj)
            if us:
                kinds = pe.move_kinds(t_obj)
                kt, skt = set(), set()
                if len(pv) == len(kinds):
                    for j, kn in enumerate(kinds):
                        if kn == "Attack" and int(pv[j][3]) & PREVIEW_KILLS:
                            kt.add(int(moves[j][2]))
                            if not int(pv[j][3]) & PREVIEW_ATTACKER_DIES:
                                skt.add(int(moves[j][2]))
                if kt:
                    row["kt"], row["skt"] = sorted(kt), sorted(skt)
            if kind == "Attack" and len(pv) > i:
                src, dst = int(moves[i][1]), int(moves[i][2])
                row["src"], row["dst"] = src, dst
                row["att"] = unit_at(p, src % size, src // size)
                row["def"] = unit_at(p, dst % size, dst // size)
                # the preview hides the numbers on a kill (-1): arena_bot.attack_outcome fills them from the
                # battle formula, with no retaliation after a kill
                o = ab.attack_outcome(t_obj, p, i, (src % size, src // size), (dst % size, dst // size))
                if o:
                    flags = ((PREVIEW_KILLS if o["attack_kills"] else 0)
                             | (PREVIEW_ATTACKER_DIES if o["attack_attacker_dies"] else 0)
                             | (PREVIEW_RETALIATION if o["attack_retaliation"] > 0 else 0))
                    row["pv"] = [int(o["attack_damage"]), int(o["attack_retaliation"]), flags]
                    row["raw"] = [int(x) for x in pv[i]]
            write(row)
            return real(i)

        game.play = play
        try:
            res = _orig_play_game(game, g, *a, **kw)
            write({"e": "end", "seed": g.seed, "seat": g.seat, "outcome": res.get("outcome")})
            return res
        finally:
            del game.play
            log.close()
            cur["log"], cur["game"] = None, None

    _orig_play_game = ev.play_game
    ev.play_game = play_game

    _orig_heuristic = ab.heuristic_move

    def heuristic_move(turn, *a, **kw):
        # the arena bot's fallback reads the turn's previews: log each use on the real game's own turn of ours
        game = cur["game"]
        if game is not None and turn is getattr(game, "_turn", None) and game.mover() == cur["seat"]:
            write({"e": "heur", "t": int(game.turns_ended.get(cur["seat"], 0))})
        return _orig_heuristic(turn, *a, **kw)

    ab.heuristic_move = heuristic_move

    _orig_engine_play = pe.EngineGame.play

    def engine_play(self, index):
        if cand["on"] and self.batch is cand["sim"] and self.slot not in cand["ended"]:
            n = cand["n"]
            k, w = divmod(self.slot, n)
            if w == k % n:  # the candidate's home world: its own turn is generated here
                t = self.turn()
                if int(t.scalars[t.names["scalar_fields"].index("viewer")]) == cand["me"]:
                    kind = pe.move_kind(t, index)
                    if kind == "Attack":
                        cand["att"][k] = cand["att"].get(k, 0) + 1
                        if len(t.previews) > index and int(t.previews[index][3]) & PREVIEW_KILLS:
                            cand["kill"][k] = cand["kill"].get(k, 0) + 1
                    elif kind == "EndTurn":
                        cand["ended"].add(self.slot)
        return _orig_engine_play(self, index)

    pe.EngineGame.play = engine_play

    _orig_plan_worlds = sp.TurnSearchSeat._plan_worlds

    def plan_worlds(self, view):
        me = view.mover()
        cand.update(on=True, me=me, att={}, kill={}, ended=set(), t=int(view.turns_ended[me]),
                    r=int(getattr(self, "replans_this_turn", 0)))
        # the batch (and K, worlds) may change inside (--phase-budget): read them when the first fork plays
        orig_world_forks = self._world_forks

        patched = []

        def world_forks(v, worlds):
            forks = orig_world_forks(v, worlds)
            sim = self.sim
            cand["sim"], cand["n"] = sim, self.worlds
            # a slot re-imported later in the plan (H1's tactical candidates replay a duplicate's slot) starts
            # that candidate's turn again: its earlier kills are superseded
            orig_import = getattr(sim, "import_state")

            def import_state(slot, state):
                n = cand["n"]
                k, w = divmod(int(slot), n)
                if w == k % n:
                    cand["att"].pop(k, None)
                    cand["kill"].pop(k, None)
                    cand["ended"].discard(int(slot))
                return orig_import(slot, state)
            try:
                sim.import_state = import_state
                patched.append(sim)
            except (AttributeError, TypeError):
                pass  # an engine batch without instance attributes: no re-imports to follow
            return forks
        self._world_forks = world_forks
        try:
            return _orig_plan_worlds(self, view)
        finally:
            del self._world_forks
            for sim in patched:
                try:
                    del sim.import_state
                except AttributeError:
                    pass
            cand["on"] = False

    sp.TurnSearchSeat._plan_worlds = plan_worlds

    def logging_max(*a, **kw):
        out = builtins.max(*a, **kw)
        cs = a[0] if len(a) == 1 else None
        if (cand["on"] and isinstance(cs, list) and cs and isinstance(cs[0], tuple) and len(cs[0]) == 6
                and isinstance(cs[0][1], int)):
            write({"e": "plan", "t": cand["t"], "r": cand["r"], "chosen_k": int(out[1]),
                   "cands": [[int(c[1]), round(float(c[0]), 4), cand["att"].get(int(c[1]), 0),
                              cand["kill"].get(int(c[1]), 0)] for c in cs]})
        return out

    sp.max = logging_max  # module global shadows the builtin inside search_polybots only


def run_main(argv):
    if not os.environ.get("HEALTH_DIR"):
        sys.exit("set HEALTH_DIR")
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if str(Path(p).resolve()) != here]
    sys.path.insert(0, os.getcwd())
    from pol_env.Tribes.py import polybots_env as pe
    from tools import evaluate_polybots as ev
    from tools import search_polybots as sp
    from tools import search_champion_candidates as scc
    install_hooks(ev, sp, pe, Path(os.environ["HEALTH_DIR"]))
    sys.argv = ["search_champion_candidates.py"] + list(argv)
    scc.main()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "summary"):
        sys.exit(__doc__)
    (run_main if sys.argv[1] == "run" else summary_main)(sys.argv[2:])
