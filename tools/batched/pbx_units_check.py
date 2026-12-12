"""Parity checks and benchmark of the `pbx.units` vec kernel (batched-pipeline plan, milestone M5e).

The oracle is `polybots_extra.units.compute` on `arena_bot.translate(turn)` for one turn at a time. The vec kernel
(`pol_env/Tribes/py/batched/kernels/pbx/units.py`) runs on a tick of many slots built from the same turns.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/pbx_units_check.py \\
        fuzz --decisions 100000 [--champion]       # >= 100k decisions of fresh legacy games, both seats
    ... pbx_units_check.py traces                  # every attach point of the committed golden traces
    ... pbx_units_check.py bench                   # us per learner row, legacy vs vec, G in {1, 64, 1024}

Fuzz games: data seeds >= 30000 only (never 20000-29999); opponents random, rush and (with
KEVINZ_CHAMPION_WEIGHTS) the champion, in both seats; every decision of both seats is checked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FUZZ_SEED0 = 31000


def _check_seed(seed: int) -> int:
    seed = int(seed)
    if 20000 <= seed < 30000 or seed < 30000:
        raise ValueError(f"seed {seed}: data seeds are >= 30000")
    return seed


# --- the oracle ---------------------------------------------------------------------------------------------------

def legacy_units(turn, turns_ended: int = 0, tr=None) -> Tuple[dict, object]:
    """(units.compute output, translation) for one turn: what the legacy env computes for the group."""
    from tools import arena_bot as ab
    from pol_env.Tribes.py import polybots_extra as pbx
    from pol_env.Tribes.py.polybots_extra import units as U

    tr = tr if tr is not None else ab.translate(turn, int(turns_ended))
    out = U.compute(pbx.Ctx(turn=turn, tr=tr, turns_ended=int(turns_ended), memory={}))
    return out, tr


def tick_from_turns(turns: Sequence) -> SimpleNamespace:
    """A TickArrays-like object (tiles, scalars, moves_off, moves, previews) with one slot per turn."""
    off = np.zeros(len(turns) + 1, np.int64)
    for i, t in enumerate(turns):
        off[i + 1] = off[i] + len(t.moves)
    width = len(turns[0].names["move_fields"]) if turns else 6
    moves = np.concatenate([np.asarray(t.moves, np.int32).reshape(-1, width) for t in turns]) if turns else \
        np.zeros((0, width), np.int32)
    previews = np.concatenate([np.asarray(t.previews, np.int16).reshape(-1, 4) for t in turns]) if turns else \
        np.zeros((0, 4), np.int16)
    return SimpleNamespace(tiles=np.stack([np.asarray(t.tiles) for t in turns]),
                           scalars=np.stack([np.asarray(t.scalars) for t in turns]),
                           moves_off=off, moves=moves, previews=previews)


def context(turns: Sequence, legal=None):
    from pol_env.Tribes.py.batched.kernels import TickContext

    return TickContext(tick=tick_from_turns(turns), legal=legal, extras={"engine_names": turns[0].names})


def compare_slot(got: Tuple[np.ndarray, np.ndarray, np.ndarray], want: dict, arena_index) -> List[str]:
    """Mismatch descriptions (empty when bitwise equal) between a slot's vec output (planes, scalars, per-move legal)
    and the legacy output (legal in tr.legal order, i.e. rows arena_index of the per-move legal)."""
    from pol_env.Tribes.py.polybots_extra import units as U

    planes, scalars, legal_moves = got
    errs = []
    wp, ws, wl = (np.asarray(want[k], np.float32) for k in ("planes", "scalars", "legal"))
    gl = legal_moves[np.asarray(arena_index, np.int64)] if len(arena_index) else np.zeros((0, len(U.LEGAL)),
                                                                                          np.float32)
    for name, a, b, names in (("planes", planes, wp, U.PLANES), ("scalars", scalars, ws, U.SCALARS),
                              ("legal", gl, wl, U.LEGAL)):
        if a.shape != b.shape:
            errs.append(f"{name}: shape {a.shape} vs legacy {b.shape}")
        elif a.dtype != b.dtype or a.tobytes() != b.tobytes():
            diff = np.argwhere(a.view(np.uint32) != b.view(np.uint32))
            first = tuple(int(v) for v in diff[0])
            ch = first[1] if name != "scalars" else first[0]
            errs.append(f"{name}: {len(diff)} elements differ, first {first} ({names[ch]}): "
                        f"vec {a[first]!r} legacy {b[first]!r}")
    return errs


def check_turns(turns: Sequence, turns_ended: Sequence[int], legacy=None, labels=None) -> Dict[str, object]:
    """Run the vec kernel on all turns at once and compare every slot with the legacy group."""
    from pol_env.Tribes.py.batched.kernels.pbx import units as KU

    ctx = context(turns)
    planes, scalars, legal, ok = KU.compute_batch(ctx, np.arange(len(turns)))
    moff = KU.move_offsets(ctx.tick, np.arange(len(turns)))
    res = {"slots": len(turns), "not_ok": int((~ok).sum()), "mismatch": 0, "errors": [], "legal_rows": 0,
           "finite": bool(np.isfinite(planes).all() and np.isfinite(scalars).all() and np.isfinite(legal).all())}
    for i, turn in enumerate(turns):
        want, tr = legacy[i] if legacy is not None else legacy_units(turn, turns_ended[i])
        res["legal_rows"] += len(tr.legal)
        if not ok[i]:
            continue
        errs = compare_slot((planes[i], scalars[i], legal[moff[i]:moff[i + 1]]), want, tr.arena_index)
        if errs:
            res["mismatch"] += 1
            if len(res["errors"]) < 10:
                res["errors"].append(f"{labels[i] if labels else i}: " + "; ".join(errs))
    return res


# --- golden traces ------------------------------------------------------------------------------------------------

def trace_points(trace_set) -> Iterator[Tuple[object, int, object, int]]:
    """(trace, attach index, turn, turns_ended) for every attach point of the trace set (both roles)."""
    from tools.batched import traces as T

    for tr in T.iter_traces(trace_set):
        cache = {}
        for a in range(len(tr["a_state"])):
            s = int(tr["a_state"][a])
            if s not in cache:
                cache[s] = tr.turn(s)
            yield tr, a, cache[s], int(tr["a_turns"][a])


def check_traces(trace_set=None) -> Dict[str, object]:
    """Vec vs the recorded attach outputs and vs the legacy recompute, at every attach point, one batch per trace."""
    from tools.batched import traces as T
    from pol_env.Tribes.py.polybots_extra import units as U
    from pol_env.Tribes.py.batched.kernels.pbx import units as KU

    trace_set = trace_set or T.FIXTURE_ROOT / "smoke"
    tot = {"traces": 0, "points": 0, "legal_rows": 0, "mismatch": 0, "recorded_mismatch": 0, "not_ok": 0,
           "errors": []}
    by_trace: Dict[str, list] = {}
    for tr, a, turn, te in trace_points(trace_set):
        by_trace.setdefault(str(tr.path), [tr, []])[1].append((a, turn, te))
    for path, (tr, pts) in by_trace.items():
        tot["traces"] += 1
        turns = [p[1] for p in pts]
        legacy = [legacy_units(t, te) for _, t, te in pts]
        r = check_turns(turns, [p[2] for p in pts], legacy=legacy,
                        labels=[tr.where(attach=a) for a, _, _ in pts])
        tot["points"] += r["slots"]
        tot["legal_rows"] += r["legal_rows"]
        tot["mismatch"] += r["mismatch"]
        tot["not_ok"] += r["not_ok"]
        tot["errors"] += r["errors"]
        # the recorded attach outputs (the units slices of the whole pbx block)
        ctx = context(turns)
        planes, scalars, legal, ok = KU.compute_batch(ctx, np.arange(len(turns)))
        moff = KU.move_offsets(ctx.tick, np.arange(len(turns)))
        for j, (a, turn, te) in enumerate(pts):
            want_p = tr.sparse_vec("a_planes", a, 123 * 121).reshape(123, 11, 11)[:len(U.PLANES)]
            want_s = tr["a_scalars"][a][:len(U.SCALARS)]
            want_l = tr.csr("a_legal", a)[:, :len(U.LEGAL)]
            got_l = legal[moff[j]:moff[j + 1]][np.asarray(legacy[j][1].arena_index, np.int64)] \
                if len(legacy[j][1].arena_index) else np.zeros((0, len(U.LEGAL)), np.float32)
            if not (planes[j].tobytes() == want_p.tobytes() and scalars[j].tobytes() == want_s.tobytes()
                    and got_l.shape == want_l.shape and got_l.tobytes() == want_l.tobytes()):
                tot["recorded_mismatch"] += 1
                if len(tot["errors"]) < 10:
                    tot["errors"].append(f"recorded: {tr.where(attach=a)}")
    return tot


# --- fuzz: fresh legacy games -------------------------------------------------------------------------------------

def _policy(kind: str, seed: int, champion=None):
    from pol_env.Tribes.py import polybots_env as pe

    rng = np.random.default_rng(seed)
    if kind == "random":
        return lambda game, turn: pe.random_move(turn, rng)
    if kind == "rush":
        return lambda game, turn: pe.rush_move(turn, rng)
    if kind == "champion":
        return lambda game, turn: champion.move_game(game)
    if kind == "developer":
        # random, but biased to research, train (mind benders first), build and attack, so games reach boats,
        # mind benders (convert / heal), promotions and status effects that pure random play rarely reaches
        def dev(game, turn):
            names = pe.move_kinds(turn)
            moves = np.asarray(turn.moves)
            u = rng.random()
            for kinds, prob in ((("Research",), 0.5), (("Train",), 0.6), (("Attack", "Capture", "Promote",
                                                                           "HealOthers", "Boost"), 0.7),
                                (("Build", "Upgrade"), 0.4)):
                rows = [i for i, n in enumerate(names) if n in kinds]
                if rows and u < prob:
                    mb = [i for i in rows if names[i] == "Train" and int(moves[i][3]) == 10]
                    return int(rng.choice(mb if mb and rng.random() < 0.7 else rows))
                u = rng.random()
            return pe.random_move(turn, rng)
        return dev
    raise ValueError(kind)


def iter_fuzz_turns(n_decisions: int, seed0: int = FUZZ_SEED0, champion: bool = False,
                    max_plays_per_game: int = 800) -> Iterator[Tuple[object, int, str]]:
    """(turn, turns_ended, label) at every decision of both seats of fresh games until n_decisions are yielded.
    Pairings cycle through random/rush/champion in both seats; seeds from seed0 (>= 30000) upward."""
    from pol_env.Tribes.py import polybots_env as pe

    ef = pe.import_engine()
    batch = pe.make_batch(ef, 11)
    champ = None
    if champion:
        from tools.kevinz_bot.champion import ChampionSeat

        champ = ChampionSeat(sample=False)
    pairings = [("random", "random"), ("rush", "random"), ("random", "rush"), ("developer", "rush"),
                ("developer", "developer"), ("rush", "developer")]
    if champ is not None:
        pairings += [("champion", "random"), ("rush", "champion"), ("champion", "rush"), ("random", "champion"),
                     ("developer", "champion"), ("champion", "developer")]
    tribes_cycle = [(pe.TRIBE_IMPERIUS, pe.TRIBE_OUMAJI), (pe.TRIBE_XIN_XI, pe.TRIBE_IMPERIUS),
                    (pe.TRIBE_OUMAJI, pe.TRIBE_XIN_XI), (pe.TRIBE_IMPERIUS, pe.TRIBE_IMPERIUS)]
    done, k = 0, 0
    while done < n_decisions:
        seed = _check_seed(seed0 + k)
        pa = pairings[k % len(pairings)]
        tribes = list(tribes_cycle[(k // len(pairings)) % len(tribes_cycle)])
        for s, kind in enumerate(pa):
            if kind == "champion":
                tribes[s] = pe.TRIBE_BARDUR
        k += 1
        game = pe.EngineGame(batch, ef)
        game.reset(seed, tribes, 1, pe.MODE_MIGHT, 3000)
        if champ is not None:
            champ.reset(seed)
        pols = {1: _policy(pa[0], seed * 7 + 1, champ), 2: _policy(pa[1], seed * 7 + 2, champ)}
        for _ in range(max_plays_per_game):
            if not game.playing() or done >= n_decisions:
                break
            live = game.turn()
            seat = game.mover()
            turn = SimpleNamespace(**{k: (np.array(v) if isinstance(v, np.ndarray) else v)
                                      for k, v in vars(live).items() if k != "_planes"})
            yield turn, int(game.turns_ended[seat]), f"seed {seed} {pa[0]}-{pa[1]} seat {seat} decision {game.decisions}"
            done += 1
            game.play(int(pols[seat](game, live)))


def perturb(turn, rng) -> SimpleNamespace:
    """A copy of `turn` with random unit health / veteran / kills / effects / passenger values on unit tiles (and a
    few explored flips). The oracle reads the same arrays, so this is a valid parity input that reaches code paths
    plain games rarely reach (own boats with a passenger, status effects, many kills, odd health fractions)."""
    names = list(turn.names["tile_planes"])
    tiles = np.array(turn.tiles, copy=True)
    unit = np.flatnonzero(tiles[names.index("unit_kind")] > 0)
    if len(unit):
        def put(name, values, prob):
            m = rng.random(len(unit)) < prob
            tiles[names.index(name), unit[m]] = values[m]

        put("unit_health", rng.integers(0, 46, len(unit)), 0.5)
        put("unit_veteran", rng.integers(0, 2, len(unit)), 0.3)
        put("unit_kills", rng.integers(0, 7, len(unit)), 0.4)
        put("unit_effects", rng.integers(0, 4, len(unit)), 0.3)
        put("unit_passenger", rng.choice(np.array([0, 2, 3, 4, 5, 8, 9, 10, 11, 12, 40]), len(unit)), 0.3)
    flip = rng.random(tiles.shape[1]) < 0.03
    ex = names.index("explored")
    tiles[ex, flip] = 1 - np.clip(tiles[ex, flip], 0, 1)
    return SimpleNamespace(**{k: v for k, v in vars(turn).items() if k not in ("_planes", "tiles")}, tiles=tiles)


def run_fuzz(n_decisions: int, batch: int = 512, seed0: int = FUZZ_SEED0, champion: bool = False,
             progress: bool = False, perturb_every: int = 4) -> Dict[str, object]:
    """Every decision is checked as is; every `perturb_every`-th one is also checked perturbed (perturb())."""
    tot = {"decisions": 0, "slots_checked": 0, "legal_rows": 0, "mismatch": 0, "not_ok": 0, "finite": True, "errors": [],
           "perturbed": 0, "max_moves": 0, "zero_enemy_states": 0, "max_cities": 0, "seconds": 0.0,
           "coverage": {"passenger_states": 0, "kill_preview_rows": 0, "convert_rows": 0, "promote_ready_states": 0,
                        "damaged_neighbour_rows": 0, "only_actionable_rows": 0, "status_effect_states": 0,
                        "acted_fraction_states": 0}}
    from pol_env.Tribes.py.batched.kernels.pbx import units as KU
    from pol_env.Tribes.py.polybots_extra import units as U
    KU.DOT_STATS.update(vectorized=0, blas=0)
    cov = tot["coverage"]
    t0 = time.perf_counter()
    buf: List = []

    def flush():
        turns = [b[0] for b in buf]
        r = check_turns(turns, [b[1] for b in buf], legacy=[b[3] for b in buf], labels=[b[2] for b in buf])
        tot["slots_checked"] += r["slots"]
        tot["legal_rows"] += r["legal_rows"]
        tot["mismatch"] += r["mismatch"]
        tot["not_ok"] += r["not_ok"]
        tot["finite"] &= r["finite"]
        tot["errors"] += r["errors"][: max(0, 10 - len(tot["errors"]))]
        buf.clear()
        if progress:
            print(json.dumps({k: tot[k] for k in ("slots_checked", "mismatch", "not_ok")}), flush=True)

    from tools import arena_bot as ab

    prng = np.random.default_rng(seed0)
    for k, (turn, te, label) in enumerate(iter_fuzz_turns(n_decisions, seed0, champion)):
        if perturb_every and k % perturb_every == 0:
            pt = perturb(turn, prng)
            buf.append((pt, te, label + " (perturbed)", legacy_units(pt, te)))
            tot["perturbed"] += 1
        tot["decisions"] += 1
        tot["max_moves"] = max(tot["max_moves"], len(turn.moves))
        p = ab.planes(turn)
        me = int(turn.scalars[0])
        if not ((p["unit_kind"] > 0) & (p["unit_owner"] > 0) & (p["unit_owner"] != me) & (p["explored"] == 1)).any():
            tot["zero_enemy_states"] += 1
        tot["max_cities"] = max(tot["max_cities"], int(ab.city_grid_mask(p).sum()))
        want, tr = legacy_units(turn, te)
        lg = want["legal"]
        cov["passenger_states"] += int(p["unit_passenger"].max() > 0)
        cov["kill_preview_rows"] += int(np.count_nonzero(lg[:, U._LIDX["tgt_killable"]]))
        cov["convert_rows"] += sum(1 for a in tr.legal if a["type"] == "CONVERT")
        cov["promote_ready_states"] += int(want["planes"][U._P["own_promote_ready"]].any()
                                           or want["planes"][U._P["enemy_promote_ready"]].any())
        cov["damaged_neighbour_rows"] += int(np.count_nonzero(lg[:, U._LIDX["src_damaged_neighbours"]]))
        cov["only_actionable_rows"] += int(np.count_nonzero(lg[:, U._LIDX["src_only_actionable"]]))
        cov["status_effect_states"] += int(want["planes"][U._P["own_status_effect"]].any())
        cov["acted_fraction_states"] += int(want["scalars"][U._SIDX["own_acted_fraction"]] != 0)
        buf.append((turn, te, label, (want, tr)))
        if len(buf) >= batch:
            flush()
    if buf:
        flush()
    tot["seconds"] = time.perf_counter() - t0
    tot["masked_sums"] = dict(KU.DOT_STATS)
    return tot


# --- benchmark ----------------------------------------------------------------------------------------------------

def bench(turns: Sequence, turns_ended: Sequence[int], Gs=(1, 64, 1024), repeats: int = 3) -> Dict[str, object]:
    """us per learner row (one slot = one learner row): legacy (translate + units.compute, per slot) and the legacy
    group alone (units.compute on a ready translation), vs vec compute_batch on G slots."""
    from tools import arena_bot as ab
    from pol_env.Tribes.py import polybots_extra as pbx
    from pol_env.Tribes.py.polybots_extra import units as U
    from pol_env.Tribes.py.batched.kernels.pbx import units as KU

    n = len(turns)
    out = {"states": n, "G": {}}
    trs = [ab.translate(t, te) for t, te in zip(turns, turns_ended)]
    for G in Gs:
        idx = np.arange(max(G, 1)) % n
        best = {"legacy_translate_plus_group": 1e9, "legacy_group_only": 1e9, "vec": 1e9}
        for _ in range(repeats):
            sub = [turns[i] for i in idx]
            # fresh turn objects: the legacy Planes cache must not carry over between repeats
            sub = [SimpleNamespace(**{k: v for k, v in vars(t).items() if k != "_planes"}) for t in sub]
            a = time.perf_counter()
            for t, i in zip(sub, idx):
                tr = ab.translate(t, turns_ended[i])
                U.compute(pbx.Ctx(turn=t, tr=tr, turns_ended=turns_ended[i], memory={}))
            b = time.perf_counter()
            sub = [SimpleNamespace(**{k: v for k, v in vars(t).items() if k != "_planes"}) for t in sub]
            c = time.perf_counter()
            for t, i in zip(sub, idx):
                U.compute(pbx.Ctx(turn=t, tr=trs[i], turns_ended=turns_ended[i], memory={}))
            d = time.perf_counter()
            ctx = context([turns[i] for i in idx])
            e = time.perf_counter()
            KU.compute_batch(ctx, np.arange(len(idx)))
            f = time.perf_counter()
            best["legacy_translate_plus_group"] = min(best["legacy_translate_plus_group"], (b - a) / len(idx) * 1e6)
            best["legacy_group_only"] = min(best["legacy_group_only"], (d - c) / len(idx) * 1e6)
            best["vec"] = min(best["vec"], (f - e) / len(idx) * 1e6)
        out["G"][int(G)] = {k: round(v, 2) for k, v in best.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("fuzz", "traces", "bench"))
    ap.add_argument("--decisions", type=int, default=100_000)
    ap.add_argument("--seed0", type=int, default=FUZZ_SEED0)
    ap.add_argument("--champion", action="store_true")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--bench-states", type=int, default=2048)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.command == "fuzz":
        res = run_fuzz(args.decisions, args.batch, args.seed0, args.champion, progress=True)
    elif args.command == "traces":
        res = check_traces()
    else:
        pts = list(iter_fuzz_turns(args.bench_states, seed0=args.seed0, champion=args.champion))
        # mid-game states only for the timing (turn >= 3), like the learner's rows in a real game
        pts = [p for p in pts if int(p[0].scalars[1]) >= 3] or pts
        res = bench([p[0] for p in pts], [p[1] for p in pts])
    text = json.dumps(res, indent=1, default=str)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
