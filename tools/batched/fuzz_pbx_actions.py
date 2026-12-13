"""Fuzz the pbx.actions vec kernel against the legacy group (batched-pipeline plan, milestone M5e).

Two sources of decisions, both compared bitwise (planes, scalars, legal rows, engine rows of the legal list):

- **real**: games played on one EngineBatch of G slots by random, attack-biased random, rush, champion (needs
  KEVINZ_CHAMPION_WEIGHTS) and a scripted mind-bender player (it reaches CONVERT / HEAL_OTHERS), a policy per seat,
  both seats compared at every decision. At each tick the vec kernel runs once on every playing slot; the legacy
  group (translate + polybots_extra.actions.compute) runs per slot. Map seeds start at 31000 (data seeds >= 30000;
  20000-29999 are never used).
- **synthetic** (`--synthetic K`): K mutated copies of the tick's states per tick: random extra move rows of every
  kind (negative tiles, unknown kinds and options), city progress / levels, improvements around cities, extra
  owned cities (9 and over 9: the fallback), enemy units, fog flips, 1-row and >= 512-row legal lists. The legacy
  group is the oracle on these too (a state it raises on is counted and skipped).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/fuzz_pbx_actions.py \\
        --decisions 100000 --G 32 --workers 2 --synthetic 2 --json /tmp/fuzz.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIRST_SEED = 31000


def stack_states(states, names):
    """A TickArrays look-alike (tiles, scalars, moves_off, moves, previews, players, tech, names) from states
    (tiles, scalars, moves[, players, tech])."""
    tiles = np.stack([np.asarray(s[0], np.int16) for s in states])
    scalars = np.stack([np.asarray(s[1], np.int32) for s in states])
    mv = [np.asarray(s[2], np.int32).reshape(-1, len(names["move_fields"])) for s in states]
    off = np.zeros(len(states) + 1, np.int64)
    np.cumsum([len(m) for m in mv], out=off[1:])
    moves = np.concatenate(mv) if mv else np.zeros((0, len(names["move_fields"])), np.int32)
    players = np.stack([np.asarray(s[3], np.int64) for s in states]) if len(states[0]) > 3 else None
    tech = np.stack([np.asarray(s[4], np.int16) for s in states]) if len(states[0]) > 4 else None
    return SimpleNamespace(tiles=tiles, scalars=scalars, moves_off=off, moves=moves,
                           previews=np.zeros((len(moves), 4), np.int16), players=players, tech=tech, names=names)


def compare_slot(V, res, i, turn):
    """(equal, detail) of the vec result row i against the legacy group on `turn`."""
    pl, sc, lg, ai = V.legacy_turn(turn)
    a, b = int(res.legal_off[i]), int(res.legal_off[i + 1])
    checks = (("planes", np.asarray(pl, np.float32), res.planes[i]), ("scalars", np.asarray(sc, np.float32),
                                                                       res.scalars[i]),
              ("legal", np.asarray(lg, np.float32), res.legal[a:b]))
    for what, x, y in checks:
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            return False, f"{what} differs (shapes {x.shape} {y.shape})"
    if not np.array_equal(ai, res.legal_row[a:b]):
        return False, "legal rows (arena_index) differ"
    return True, ""


class Stats:
    def __init__(self):
        self.states = self.rows = self.not_ok = self.mismatch = self.nonfinite = self.legacy_raised = 0
        self.types = None
        self.first = []
        self.ns = []

    def note(self, where, detail):
        self.mismatch += 1
        if len(self.first) < 10:
            self.first.append(f"{where}: {detail}")

    def as_dict(self):
        ns = np.asarray(self.ns, np.int64) if self.ns else np.zeros(0, np.int64)
        return {"states": self.states, "legal_rows": self.rows, "not_ok_fallback": self.not_ok,
                "fallback_rate": self.not_ok / max(self.states, 1), "mismatches": self.mismatch,
                "nonfinite": self.nonfinite, "legacy_raised": self.legacy_raised, "first_mismatches": self.first,
                "types": self.types, "n_max": int(ns.max(initial=0)), "n_eq_1": int((ns == 1).sum()),
                "n_eq_0": int((ns == 0).sum()), "n_ge_512": int((ns >= 512).sum())}


def check_batch(V, res, turns, st: Stats, where):
    from pol_env.Tribes.py.batched.kernels.pbx.actions import TYPES

    finite = np.isfinite(res.planes).all() and np.isfinite(res.scalars).all() and np.isfinite(res.legal).all()
    if not finite:
        st.nonfinite += 1
    tc = np.bincount(res.legal_type.astype(np.int64), minlength=len(TYPES))
    st.types = {t: int(c) + (st.types or {}).get(t, 0) for t, c in zip(TYPES, tc)}
    for i, turn in enumerate(turns):
        st.states += 1
        st.ns.append(int(res.legal_off[i + 1] - res.legal_off[i]))
        st.rows += int(res.legal_off[i + 1] - res.legal_off[i])
        if not res.ok[i]:
            st.not_ok += 1
            continue
        try:
            eq, detail = compare_slot(V, res, i, turn)
        except Exception as exc:  # the legacy group failed on a (synthetic) state: not comparable
            st.legacy_raised += 1
            if len(st.first) < 10:
                st.first.append(f"{where(i)}: legacy raised {type(exc).__name__}: {exc}")
            continue
        if not eq:
            st.note(where(i), detail)


# --- scripted players ----------------------------------------------------------------------------------------------

def bender_move(turn, rng):
    """Heal / convert / promote / destroy / capture when legal; research toward Philosophy; train mind benders;
    otherwise rush, a random move or the end of the turn (reaches CONVERT and HEAL_OTHERS)."""
    from pol_env.Tribes.py import polybots_env as pe
    from tools import arena_bot as ab

    names = pe.move_kinds(turn)
    moves = np.asarray(turn.moves)
    cols = {n: i for i, n in enumerate(turn.names["move_fields"])}
    p = ab.planes(turn)
    order = list(range(len(names)))
    rng.shuffle(order)
    for i in order:
        if names[i] in ("HealOthers", "Promote", "Destroy", "Capture", "BreakPeace"):
            return i
        if names[i] == "Attack" and int(moves[i][cols["source"]]) >= 0:
            sx, sy = p.xy(int(moves[i][cols["source"]]))
            if int(p["unit_kind"][sx, sy]) == ab.UNIT_MIND_BENDER:
                return i
    tech = {v: k for k, v in ab.TECH_TO_OURS.items()}
    for t in (tech["PHILOSOPHY"], tech["MEDITATION"], tech["CLIMBING"], tech["CONSTRUCTION"], tech["FARMING"]):
        for i in order:
            if names[i] == "Research" and int(moves[i][cols["option"]]) == t:
                return i
    for i in order:
        if names[i] == "Train" and int(moves[i][cols["option"]]) == ab.UNIT_MIND_BENDER:
            return i
    if rng.random() < 0.3:
        return pe.rush_move(turn, rng)
    return pe.end_turn_index(turn) if rng.random() < 0.4 else pe.random_move(turn, rng)


def attack_move(turn, rng):
    from pol_env.Tribes.py import polybots_env as pe

    kinds = pe.move_kinds(turn)
    attacks = [i for i, k in enumerate(kinds) if k in ("Attack", "Capture")]
    if attacks and rng.random() < 0.5:
        return int(rng.choice(attacks))
    if rng.random() < 0.08:
        return pe.end_turn_index(turn)
    return pe.random_move(turn, rng)


# --- synthetic mutations -------------------------------------------------------------------------------------------

def mutate(tiles, scalars, moves, names, rng):
    """A mutated copy of one state (tiles int16[29,121], scalars, moves int32[k,6])."""
    from tools import arena_bot as ab

    P = {n: i for i, n in enumerate(names["tile_planes"])}
    MF = {n: i for i, n in enumerate(names["move_fields"])}
    kinds = sorted(int(v) for v in names["kinds"].values())
    t = np.array(tiles, dtype=np.int16, copy=True)
    sc = np.array(scalars, dtype=np.int32, copy=True)
    mv = np.array(moves, dtype=np.int32, copy=True).reshape(-1, len(MF))
    me = int(sc[list(names["scalar_fields"]).index("viewer")])
    area = t.shape[1]
    explored = t[P["explored"]] == 1
    tiles_ex = np.flatnonzero(explored)

    def pick(n, pool=None):
        pool = np.arange(area) if pool is None or len(pool) == 0 else pool
        return rng.choice(pool, size=n)

    r = rng.random
    if r() < 0.5:   # stars
        sc[list(names["scalar_fields"]).index("stars")] = int(rng.integers(0, 40))
    if r() < 0.4:   # extra owned cities (9 and over 9 hits the hidden-city fallback)
        k = int(rng.choice([3, 6, 8, 9, 10]))
        for e in pick(k, tiles_ex):
            t[P["improvement"], e] = ab.IMPROVEMENT_CITY
            t[P["owner"], e] = me
            t[P["ruling_city"], e] = e if r() < 0.7 else -1
            t[P["improvement_level"], e] = int(rng.integers(0, 6))
            t[P["city_progress"], e] = int(rng.integers(-3, 7))
            t[P["capital_of"], e] = me if r() < 0.1 else 0
            t[P["explored"], e] = 1
    cities = np.flatnonzero((t[P["improvement"]] == ab.IMPROVEMENT_CITY) & (t[P["owner"]] > 0))
    if r() < 0.6 and len(cities):   # improvements around a city, ruled by it
        c = int(rng.choice(cities))
        cy, cx = divmod(c, 11)
        for _ in range(int(rng.integers(1, 9))):
            x, y = cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))
            if 0 <= x < 11 and 0 <= y < 11 and y * 11 + x != c:
                e = y * 11 + x
                t[P["improvement"], e] = int(rng.choice([5, 6, 8, 12, 13, 21, 22, 50, 17, 23, 27, 9, 15, 7, 0, 3]))
                t[P["ruling_city"], e] = c if r() < 0.8 else int(rng.choice(cities))
                t[P["explored"], e] = 1 if r() < 0.9 else 0
        t[P["city_progress"], c] = int(rng.integers(-3, 7))
        t[P["improvement_level"], c] = int(rng.integers(0, 6))
    if r() < 0.4:   # enemy units / own units
        for e in pick(int(rng.integers(1, 6))):
            t[P["unit_kind"], e] = int(rng.choice([2, 3, 4, 5, 8, 9, 10, 11, 12, 37, 38]))
            t[P["unit_owner"], e] = int(rng.choice([me, 3 - me if me in (1, 2) else 1]))
    if r() < 0.3:   # fog flips
        e = pick(int(rng.integers(1, 15)))
        t[P["explored"], e] = 1 - t[P["explored"], e]
    if r() < 0.3:   # roads, ruins, villages, terrain
        e = pick(int(rng.integers(1, 10)))
        t[P["road"], e] = rng.integers(0, 2, size=len(e))
        t[P["terrain"], e] = rng.integers(1, 9, size=len(e))
        if r() < 0.5:
            t[P["improvement"], e[:2]] = int(rng.choice([1, 2]))
    if r() < 0.7:   # random extra move rows of every kind
        k = int(rng.integers(1, 40))
        extra = np.zeros((k, len(MF)), np.int32)
        extra[:, MF["kind"]] = rng.choice(kinds + [99], size=k)
        extra[:, MF["source"]] = np.where(rng.random(k) < 0.1, -1, rng.integers(0, area, size=k))
        extra[:, MF["target"]] = np.where(rng.random(k) < 0.15, -1, rng.integers(0, area, size=k))
        extra[:, MF["option"]] = np.where(rng.random(k) < 0.5, rng.integers(-1, 70, size=k),
                                          rng.choice([3, 11, 5, 6, 8, 12, 13, 21, 22, 9, 15, 7, 2, 10, 22, 38],
                                                     size=k))
        extra[:, MF["price"]] = rng.integers(-3, 25, size=k)
        mv = np.concatenate((mv, extra))
    u = r()
    if u < 0.05:    # only the end of the turn
        et = int(names["kinds"]["EndTurn"])
        mv = mv[mv[:, MF["kind"]] == et][:1]
    elif u < 0.08:  # nothing at all
        mv = mv[:0]
    elif u < 0.13:  # a very long legal list (>= 512 MOVE rows)
        k = int(rng.integers(512, 700))
        extra = np.zeros((k, len(MF)), np.int32)
        extra[:, MF["kind"]] = int(names["kinds"]["Move"])
        extra[:, MF["source"]] = rng.integers(0, area, size=k)
        extra[:, MF["target"]] = rng.integers(0, area, size=k)
        mv = np.concatenate((mv, extra))
    return t, sc, mv


# --- the real-game fuzz --------------------------------------------------------------------------------------------

def run(decisions: int = 100_000, G: int = 32, workers: int = 2, first_seed: int = FIRST_SEED,
        policies=("random", "attack", "rush", "champion", "bender"), max_game_decisions: int = 1500,
        synthetic: int = 0, seed: int = 0, log=None) -> dict:
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch, SlotGame
    from pol_env.Tribes.py.batched.kernels.pbx import actions as V
    from tools.batched.traces import check_seed

    rng = np.random.default_rng(seed)
    policies = list(policies)
    champ_policy = None
    if "champion" in policies:
        if os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
            from tools.kevinz_bot.champion import ChampionPolicy

            champ_policy = ChampionPolicy(sample=False)
        else:
            policies.remove("champion")
    eb = EngineBatch(G, workers)
    names = pe.engine_names(eb.ef)
    games = [SlotGame(eb, i) for i in range(G)]
    plan = [None] * G           # per slot: {seat: policy}, champion seats, rng, decisions
    next_seed = [int(first_seed)]
    tribes_pool = [pe.TRIBE_OUMAJI, pe.TRIBE_IMPERIUS, pe.TRIBE_BARDUR, pe.TRIBE_XIN_XI]

    def start(slots):
        seeds, tribes = [], []
        for i in slots:
            s = check_seed(next_seed[0])
            next_seed[0] += 1
            pol = [policies[int(rng.integers(len(policies)))] for _ in range(2)]
            tr = [pe.TRIBE_BARDUR if p == "champion" else pe.TRIBE_XIN_XI if p == "bender"
                  else int(rng.choice(tribes_pool)) for p in pol]
            if tr[0] == tr[1]:
                tr[1] = pe.TRIBE_IMPERIUS if tr[0] != pe.TRIBE_IMPERIUS else pe.TRIBE_OUMAJI
            champs = {}
            for seat, p in zip((1, 2), pol):
                if p == "champion":
                    from tools.kevinz_bot.champion import ChampionSeat

                    cs = ChampionSeat(policy=champ_policy)
                    cs.reset(s)
                    champs[seat] = cs
            plan[i] = {"pol": {1: pol[0], 2: pol[1]}, "champ": champs, "rng": np.random.default_rng(s),
                       "n": 0, "seed": s}
            seeds.append(s)
            tribes.append(tr)
        eb.reset(np.asarray(slots), np.asarray(seeds), tribes, map=1, mode=pe.MODE_MIGHT, action_limit=3000)
        for i in slots:
            games[i].seats = [1, 2]
            games[i].turns_ended = {1: 0, 2: 0}
            games[i].kills = {1: 0, 2: 0}

    start(list(range(G)))
    real, synth = Stats(), Stats()
    t0 = time.perf_counter()
    t_vec = t_leg = 0.0
    policy_moves = {}
    last = 0
    while real.states < decisions:
        tick = eb.fetch()
        for gm in games:
            gm._turn = gm._other = None
        counts = np.diff(tick.moves_off)
        sel = np.flatnonzero((tick.status == pe.STATUS_PLAYING) & (counts > 0))
        a = time.perf_counter()
        res = V.compute_arrays(tick.tiles, tick.scalars, tick.moves_off, tick.moves, sel, names)
        b = time.perf_counter()
        turns = [games[i].turn() for i in sel]
        check_batch(V, res, turns, real,
                    lambda j: f"seed {plan[sel[j]]['seed']} slot {sel[j]} decision {plan[sel[j]]['n']}")
        t_vec += b - a
        t_leg += time.perf_counter() - b
        if synthetic:
            states = []
            for j in rng.choice(len(sel), size=min(int(synthetic), len(sel)), replace=False) if len(sel) else []:
                tn = turns[j]
                states.append(mutate(tn.tiles, tn.scalars, tn.moves, names, rng) + (tn.players, tn.tech))
            if states:
                st = stack_states(states, names)
                sres = V.compute_arrays(st.tiles, st.scalars, st.moves_off, st.moves, np.arange(len(states)), names)
                ctx = SimpleNamespace(tick=st, games=None, extras={"engine_names": names})
                check_batch(V, sres, [V.slot_turn(ctx, j) for j in range(len(states))], synth,
                            lambda j: f"synthetic state {synth.states}")
        rows = np.full(G, -1, np.int64)
        for i, turn in zip(sel.tolist(), turns):
            pp = plan[i]
            mover = int(turn.scalars[0])
            pol = pp["pol"].get(mover, "random")
            if pol == "champion":
                idx = pp["champ"][mover].move_game(games[i])
            elif pol == "rush":
                idx = pe.rush_move(turn, pp["rng"])
            elif pol == "attack":
                idx = attack_move(turn, pp["rng"])
            elif pol == "bender":
                idx = bender_move(turn, pp["rng"])
            else:
                idx = pe.random_move(turn, pp["rng"])
            policy_moves[pol] = policy_moves.get(pol, 0) + 1
            rows[i] = int(idx)
            pp["n"] += 1
        eb.step(rows)
        st_now = eb.fetch().status
        done = [i for i in range(G) if st_now[i] != pe.STATUS_PLAYING or plan[i]["n"] >= max_game_decisions
                or (rows[i] < 0 and i not in set(sel.tolist()))]
        if done:
            start(done)
        if log and real.states - last >= 5000:
            last = real.states
            log(f"{real.states} decisions, {real.mismatch} mismatches, {real.not_ok} fallbacks, "
                f"{synth.states} synthetic ({synth.mismatch} mismatches), {time.perf_counter() - t0:.0f} s")
    return {"real": real.as_dict(), "synthetic": synth.as_dict(), "seconds": time.perf_counter() - t0,
            "vec_seconds": t_vec, "legacy_seconds": t_leg, "policy_moves": policy_moves,
            "games_started": next_seed[0] - first_seed, "seeds": [first_seed, next_seed[0] - 1], "G": G}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=int, default=100_000)
    ap.add_argument("--G", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--first-seed", type=int, default=FIRST_SEED)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--max-game-decisions", type=int, default=1500)
    ap.add_argument("--policies", default="random,attack,rush,champion,bender")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    out = run(args.decisions, args.G, args.workers, args.first_seed, tuple(args.policies.split(",")),
              max_game_decisions=args.max_game_decisions, synthetic=args.synthetic, log=lambda m: print(m, file=sys.stderr, flush=True))
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)
    return 0 if out["real"]["mismatches"] == 0 and out["synthetic"]["mismatches"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
