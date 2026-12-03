#!/usr/bin/env python
"""Record real positions and check the fast paths against the slow ones (bit-exact).

Subcommands (more may be added by other fast paths; each keeps its own):

  record-encoder   play B0 against champion_polybots / rush on DATA seeds (30000+) and store, at every decision of
                   both seats, the engine's raw turn arrays (the encoder's input before tools/arena_bot.translate)
                   and the other seat's view (for the merged, privileged observation)
  check-encoder    replay every recorded position through the slow encoder (POLYVISION_FAST_ENCODER=0 code) and the
                   fast one, and compare every output with np.array_equal / ==
  bench-encoder    time encode() / array() per call with the fast path off and on, on the recorded positions
  profile-encoder  cProfile of the slow encoder on the recorded positions

  KEVINZ_BOT_SRC=... PYTHONPATH=<patched engine_fast> OMP_NUM_THREADS=1 .venv/bin/python tools/check_fast_paths.py \
      record-encoder --model-path B0.cleanrl_model --first-seed 30000 --seeds 8 --out runs/positions/encoder

Positions live under runs/positions/ (never committed). Diagnostic only; nothing here is a result.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = Path("/Users/kevinlai/repos/polyAI/runs/init/b0/model_checkpoint_6832896.cleanrl_model")
POSITIONS_ROOT = Path("/Users/kevinlai/repos/polyAI/runs/positions")
DATA_SEED_MIN = 30000
TURN_FIELDS = ("seat", "size", "tiles", "scalars", "players", "tech", "moves", "previews")


# --- shared setup ---------------------------------------------------------------------------------------------

def start_encoder(model: Path):
    """(pe module, encoder, snapshot, meta) as tools/search_polybots.py main builds them."""
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    meta = read_checkpoint_metadata(str(model))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    pe.use_rule_ids(os.environ.get(pe.RULES_ENV_VAR) or None)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=max_turns,
                                                        max_legal_actions=max_legal, meta=meta))
    return pe, encoder, meta, max_turns


def pack_turn(turn) -> dict:
    return {k: (np.array(getattr(turn, k)) if isinstance(getattr(turn, k), np.ndarray) else getattr(turn, k))
            for k in TURN_FIELDS}


def unpack_turn(d: dict, names: dict) -> SimpleNamespace:
    return SimpleNamespace(game="rec", names=names, **{k: d[k] for k in TURN_FIELDS})


def load_positions(root: Path, limit: int = 0):
    """Yield (names, record) over every recorded game file under `root`."""
    n = 0
    for path in sorted(Path(root).glob("game_*.pkl")):
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        for rec in data["positions"]:
            yield data["names"], rec
            n += 1
            if limit and n >= limit:
                return


# --- record-encoder -------------------------------------------------------------------------------------------

class RecordingSeat:
    """Wraps a seat: records the raw turn (and the other seat's view) before every decision it makes."""

    def __init__(self, seat, sink, who):
        self.seat, self.sink, self.who = seat, sink, who
        self.counts = getattr(seat, "counts", {})

    def reset(self, *a, **k):
        if hasattr(self.seat, "reset"):
            self.seat.reset(*a, **k)

    def record(self, game):
        mover = game.mover()
        self.sink.append({"who": self.who, "turns_ended": int(game.turns_ended.get(mover, 0)),
                          "turn": pack_turn(game.turn()), "other": pack_turn(game.other_turn())})


def cmd_record_encoder(args):
    from tools import evaluate_polybots as ev

    if args.first_seed < DATA_SEED_MIN:
        raise SystemExit(f"positions come from data seeds {DATA_SEED_MIN}+ only")
    pe, encoder, meta, horizon = start_encoder(args.model_path)
    ef = pe.import_engine()
    snap = pe.load_snapshot(str(args.model_path), encoder)
    snap.deterministic = not args.sample
    game = pe.EngineGame(pe.make_batch(ef, 11, rules=os.environ.get(pe.RULES_ENV_VAR) or None), ef)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    learner_tribe = ev.LEARNER_TRIBES[args.learner_tribe]
    total = 0
    for opp_spec in args.opponents:
        games = ev.schedule([opp_spec], range(args.first_seed, args.first_seed + args.seeds), (1, 2), args.map,
                            learner_tribe=learner_tribe)
        for g in games:
            sink = []
            if args.sample:
                snap.reseed(g.seed * 31 + g.seat)
            learner = pe.PolicySeat(encoder.copy(), snap.act)
            if pe.is_champion_spec(opp_spec):
                opp_seat = pe.make_kevinz_seat(opp_spec, ef, 11)
            else:
                opp_seat = ev.make_opponent(opp_spec, encoder, g.seed)
            rec_l = RecordingSeat(learner, sink, "learner")
            rec_o = RecordingSeat(opp_seat, sink, "opponent")

            class L:  # PolicySeat interface, recording first
                counts = learner.counts

                @staticmethod
                def reset():
                    learner.reset()

                @staticmethod
                def move(turn, turns_ended):
                    rec_l.record(game)
                    return learner.move(turn, turns_ended)

            if hasattr(opp_seat, "move_game"):
                class O:
                    counts = opp_seat.counts

                    @staticmethod
                    def reset(seed=0):
                        opp_seat.reset(seed)

                    @staticmethod
                    def move_game(gm):
                        rec_o.record(gm)
                        return opp_seat.move_game(gm)

                opponent = O
            else:
                def opponent(turn, _f=opp_seat):
                    rec_o.record(game)
                    return _f(turn)
            t0 = time.perf_counter()
            row = ev.play_game(game, g, L, opponent, args.max_turns)
            tag = "_sampled" if args.sample else ""
            path = out / f"game_{opp_spec.replace(':', '_')}{tag}_{g.seed}_s{g.seat}.pkl"
            with open(path, "wb") as fh:
                pickle.dump({"names": pe.engine_names(ef), "seed": g.seed, "seat": g.seat, "opponent": opp_spec,
                             "outcome": row["outcome"], "positions": sink}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            total += len(sink)
            print(f"{path.name}: {len(sink)} positions, {row['outcome']}, {time.perf_counter() - t0:.1f}s "
                  f"(total {total})", flush=True)
    print(f"recorded {total} positions under {out}")


# --- encoder replay --------------------------------------------------------------------------------------------

def encoder_inputs(pe, names, rec):
    """What the search feeds the encoder at this position: (obs, legal, turns_ended) for encode, and the
    observations for array() (own view without moves, the merged privileged view)."""
    from tools import arena_bot as ab

    turn = unpack_turn(rec["turn"], names)
    other = unpack_turn(rec["other"], names)
    te = int(rec["turns_ended"])
    tr = ab.translate(turn, te)
    own = ab.translate(turn, te, with_moves=False).obs
    merged = ab.translate(pe.merge_views(turn, other), te, with_moves=False).obs
    return tr, own, merged, te


def _set_fast(pe, on: bool):
    os.environ["POLYVISION_FAST_ENCODER"] = "1" if on else "0"
    if hasattr(pe, "reload_fast_encoder_setting"):
        pe.reload_fast_encoder_setting()


def compare_encoded(a, b) -> list:
    bad = []
    for name in ("vec", "ids", "valid", "feats"):
        x, y = getattr(a, name), getattr(b, name)
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            bad.append(name)
    if a.id_to_raw != b.id_to_raw or list(a.id_to_raw.items()) != list(b.id_to_raw.items()):
        bad.append("id_to_raw")
    if a.queued != b.queued:
        bad.append("queued")
    return bad


def load_inputs(root: Path, limit: int = 0):
    """Yield the encoder inputs tools/bench_search.py --record-inputs pickled (search rollouts)."""
    n = 0
    for path in sorted(Path(root).glob("inputs_*.pkl")):
        with open(path, "rb") as fh:
            rows = pickle.load(fh)
        for row in rows:
            yield row
            n += 1
            if limit and n >= limit:
                return


def check_inputs(pe, slow, fast, root: Path, limit: int = 0):
    """Replay recorded search inputs through both paths; returns (n, mismatches, by_field)."""
    n = mismatches = 0
    by_field = {}
    for row in load_inputs(root, limit):
        obs, legal, te = row["obs"], row["legal"], int(row["turns_ended"])
        problems = []
        if row["kind"] == "encode":
            _set_fast(pe, False)
            a = slow.encode(obs, legal, te)
            _set_fast(pe, True)
            b = fast.encode(obs, legal, te)
            problems += compare_encoded(a, b)
        else:
            _set_fast(pe, False)
            x = slow.array(obs, te)
            _set_fast(pe, True)
            y = fast.array(obs, te)
            if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
                problems.append("array")
        n += 1
        if problems:
            mismatches += 1
            for p in problems:
                by_field[p] = by_field.get(p, 0) + 1
            if mismatches <= 5:
                print(f"MISMATCH at search input {n}: {problems}", flush=True)
    return n, mismatches, by_field


def cmd_check_encoder(args):
    pe, encoder, meta, horizon = start_encoder(args.model_path)
    _set_fast(pe, False)
    slow = encoder.copy()  # the slow copy (its own deep-copied caches)
    _set_fast(pe, True)
    fast = encoder.copy()  # the fast copy (memo caches shared with `encoder`)
    n = mismatches = 0
    by_field = {}
    t0 = time.perf_counter()
    for names, rec in load_positions(args.positions, args.limit):
        tr, own, merged, te = encoder_inputs(pe, names, rec)
        problems = []
        if tr.legal:
            _set_fast(pe, False)
            a = slow.encode(tr.obs, tr.legal, te)
            _set_fast(pe, True)
            b = fast.encode(tr.obs, tr.legal, te)
            problems += compare_encoded(a, b)
        for label, obs in (("array_own", own), ("array_merged", merged)):
            _set_fast(pe, False)
            x = slow.array(obs, te)
            _set_fast(pe, True)
            y = fast.array(obs, te)
            if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
                problems.append(label)
        n += 1
        if problems:
            mismatches += 1
            for p in problems:
                by_field[p] = by_field.get(p, 0) + 1
            if mismatches <= 5:
                print(f"MISMATCH at position {n}: {problems}", flush=True)
        if n % 1000 == 0:
            print(f"{n} positions, {mismatches} mismatching ({time.perf_counter() - t0:.0f}s)", flush=True)
    from pol_env.Tribes.py import polybots_fast_encoder as fe

    print(f"check-encoder: {n} positions, {mismatches} mismatching positions {by_field or ''}")
    if args.inputs:
        k, bad, fields = check_inputs(pe, slow, fast, args.inputs, args.limit)
        print(f"check-encoder: {k} recorded search inputs, {bad} mismatching {fields or ''}")
        mismatches += bad
    print("fast path [ran, handed back to the slow path]: " + ", ".join(f"{k} {v}" for k, v in fe.STATS.items()))
    if any(v[1] for v in fe.STATS.values()):
        print("NOTE: some positions ran the slow path inside the fast one (compared trivially)")
    return 1 if mismatches else 0


def cmd_bench_encoder(args):
    pe, encoder, meta, horizon = start_encoder(args.model_path)
    enc = encoder.copy()
    inputs = []
    for names, rec in load_positions(args.positions, args.limit):
        inputs.append(encoder_inputs(pe, names, rec))
    from tools import arena_bot as ab

    turns = [(unpack_turn(rec["turn"], names), int(rec["turns_ended"]))
             for names, rec in load_positions(args.positions, args.limit)]
    t0 = time.perf_counter()
    for turn, te in turns:
        ab.translate(turn, te)
    t_translate = (time.perf_counter() - t0) / len(turns)
    print(f"{len(inputs)} positions; translate (with moves) {t_translate * 1e3:.3f} ms/call")
    results = {}
    for on in (False, True):
        _set_fast(pe, on)
        for rep in range(args.repeats):
            t0 = time.perf_counter()
            k = 0
            for tr, own, merged, te in inputs:
                if tr.legal:
                    enc.encode(tr.obs, tr.legal, te)
                    k += 1
            t_enc = (time.perf_counter() - t0) / max(1, k)
            t0 = time.perf_counter()
            for tr, own, merged, te in inputs:
                enc.array(own, te)
            t_arr = (time.perf_counter() - t0) / len(inputs)
            results.setdefault(on, []).append((t_enc, t_arr))
        best = min(results[on])
        print(f"fast={int(on)}: encode {best[0] * 1e3:.3f} ms/call, array {best[1] * 1e3:.3f} ms/call", flush=True)
    s, f = min(results[False]), min(results[True])
    print(f"speedup: encode x{s[0] / f[0]:.2f}, array x{s[1] / f[1]:.2f}")


def cmd_profile_encoder(args):
    import cProfile
    import pstats

    pe, encoder, meta, horizon = start_encoder(args.model_path)
    _set_fast(pe, bool(args.fast))
    enc = encoder.copy()
    inputs = [encoder_inputs(pe, names, rec) for names, rec in load_positions(args.positions, args.limit)]
    prof = cProfile.Profile()
    prof.enable()
    for tr, own, merged, te in inputs:
        if tr.legal:
            enc.encode(tr.obs, tr.legal, te)
        enc.array(own, te)
    prof.disable()
    pstats.Stats(prof).sort_stats(args.sort).print_stats(args.top)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record-encoder")
    r.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    r.add_argument("--opponents", nargs="+", default=["champion_polybots", "rush"])
    r.add_argument("--first-seed", type=int, default=30000)
    r.add_argument("--seeds", type=int, default=6)
    r.add_argument("--map", type=int, default=1)
    r.add_argument("--learner-tribe", default="oumaji")
    r.add_argument("--max-turns", type=int, default=20)
    r.add_argument("--sample", action="store_true", help="B0 samples its moves (more varied positions)")
    r.add_argument("--out", type=Path, default=POSITIONS_ROOT / "encoder")
    for name, fn in (("check-encoder", cmd_check_encoder), ("bench-encoder", cmd_bench_encoder),
                     ("profile-encoder", cmd_profile_encoder)):
        c = sub.add_parser(name)
        c.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
        c.add_argument("--positions", type=Path, default=POSITIONS_ROOT / "encoder")
        c.add_argument("--limit", type=int, default=0)
        c.set_defaults(fn=fn)
        if name == "check-encoder":
            c.add_argument("--inputs", type=Path, default=None,
                           help="also replay search inputs recorded by tools/bench_search.py --record-inputs")
        if name == "bench-encoder":
            c.add_argument("--repeats", type=int, default=3)
        if name == "profile-encoder":
            c.add_argument("--fast", type=int, default=0)
            c.add_argument("--sort", default="tottime")
            c.add_argument("--top", type=int, default=50)
    r.set_defaults(fn=cmd_record_encoder)
    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
