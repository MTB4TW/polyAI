"""Live fuzz of the M5c kernels (base_obs, privileged) against the legacy env (batched-pipeline plan, M5c).

The legacy PolybotsCombatEnv (the coach-v1 interface, the recorder's setup_env) plays games in this process with a
random learner against random, rush and champion opponents, on both learner seats. Data seeds are >= 30000 only.
Two kinds of point are compared:

- every engine decision of either seat (a tap on this env's EngineGame.play): the mover's own view against
  translate + WrapperEncoder.array, and the merged view against merge_views + translate + array;
- every observation the env returns to the learner: its own obs vector (base columns) and info["privileged_obs"].
  The learner's state at such a point is also a decision point (the tap sees its next play), so env points are
  re-checks of decisions against the env's real vectors, not extra decisions. The distinct-decision count is
  "decision_points"; "decision_checked" / "env_checked" count the points compared (both kernels ok) per kind.

The kernels run in batches of --batch points, in the order collected, as rows of one tick. Comparisons use
np.array_equal and equal bytes. Every slot the kernel reports not ok counts as a fallback and is not compared.
The script prints a JSON summary; it exits 1 on any mismatch or when the fallback rate is above 0.1%.

    PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots \\
        KEVINZ_CHAMPION_WEIGHTS=... .venv/bin/python tools/batched/fuzz_base_obs.py --decisions 50000 --seed 31000

Champion games need KEVINZ_CHAMPION_WEIGHTS (hash-checked; never stored). Without it they are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402


class Fuzzer:
    def __init__(self, batch: int = 256, max_report: int = 10):
        from tools.batched.record_traces import setup_env

        self.pe, self.env, self.league, self.have_champion = setup_env()
        from pol_env.Tribes.py.batched.kernels import base_obs as B
        from pol_env.Tribes.py.batched.kernels import privileged as PV

        self.B, self.PV = B, PV
        self.enc = self.env.encoder.copy()          # its own wrapper view: the env's encoder state is not touched
        self.cfg = B.BaseObsConfig.from_wrapper(self.enc.wrapper)
        if self.cfg != B.default_config():
            raise SystemExit(f"base_obs default config {B.default_config()} differs from the wrapper's {self.cfg}")
        B.check_names(self.pe.engine_names(self.env.ef))
        self.mask = B.base_columns()
        self.batch = int(batch)
        self.buf = []
        self.max_report = max_report
        self.stats = dict(points=0, base_checked=0, base_mismatch=0, priv_checked=0, priv_mismatch=0, fallback=0,
                          env_points=0, decision_points=0, decision_checked=0, env_checked=0, games=0, by_opponent={}, by_seat={1: 0, 2: 0},
                          max_viewer_city_tiles=0, max_units=0)
        self.reports = []
        self._install_tap()

    # -- collecting -----------------------------------------------------------------------------------------------
    def _install_tap(self):
        fuzzer = self

        def tap_factory(game):
            orig = game.play

            def play(index):
                if game.playing():
                    fuzzer.decision_point(game)
                return orig(index)
            return play
        self._tap_factory = tap_factory

    def _point(self, turn, other, turns_ended: int, ref_base, ref_priv, source: str):
        self.buf.append((np.array(turn.tiles, np.int16), np.array(turn.scalars, np.int32),
                         np.array(turn.players, np.int64), np.array(turn.tech, np.int16),
                         np.array(other.tiles, np.int16), np.array(other.scalars, np.int32),
                         np.array(other.players, np.int64), np.array(other.tech, np.int16),
                         int(turns_ended), ref_base, ref_priv, source))
        if len(self.buf) >= self.batch:
            self.flush()

    def decision_point(self, game):
        turn, other = game.turn(), game.other_turn()
        seat = int(turn.scalars[0])
        te = int(game.turns_ended[seat])
        ref = self.B.legacy_vector(self.enc, turn, te)[self.mask]
        priv = self.PV.legacy_privileged_vector(self.enc, turn, other, te)
        self.stats["decision_points"] += 1
        self.stats["by_seat"][seat] = self.stats["by_seat"].get(seat, 0) + 1
        self._point(turn, other, te, ref, priv, f"decision seat {seat}")

    def env_point(self, obs, info):
        env = self.env
        if not (env.game.playing() and env.game.mover() == env.learner_seat):
            return
        from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY

        turn, other = env.game.turn(), env.game.other_turn()
        te = int(env.game.turns_ended[env.learner_seat])
        self.stats["env_points"] += 1
        self._point(turn, other, te, np.asarray(obs, np.float32)[self.mask],
                    np.asarray(info[PRIVILEGED_OBS_INFO_KEY], np.float32), "env")

    # -- checking ---------------------------------------------------------------------------------------------------
    def flush(self):
        if not self.buf:
            return
        n = len(self.buf)
        cols = list(zip(*self.buf))
        ta = SimpleNamespace(tiles=np.stack(cols[0]), scalars=np.stack(cols[1]), players=np.stack(cols[2]),
                             tech=np.stack(cols[3]))
        oth = SimpleNamespace(tiles=np.stack(cols[4]), scalars=np.stack(cols[5]), players=np.stack(cols[6]),
                              tech=np.stack(cols[7]))
        turns = np.asarray(cols[8], np.int64)
        sel = np.arange(n, dtype=np.int64)
        out = np.zeros((n, 22423), np.float32)
        pout = np.zeros((n, 22423), np.float32)
        ok = self.B.base_obs(ta, sel, out, turns, cfg=self.cfg)
        pok = self.PV.privileged(ta, oth, sel, pout, turns, cfg=self.cfg)
        for i in range(n):
            self.stats["points"] += 1
            st = self.stats
            own = int(((ta.tiles[i, 4] == 1) & (ta.tiles[i, 6] == ta.scalars[i, 0]) & (ta.tiles[i, 0] == 1)).sum())
            st["max_viewer_city_tiles"] = max(st["max_viewer_city_tiles"], own)
            st["max_units"] = max(st["max_units"], int(((ta.tiles[i, 13] > 0) & (ta.tiles[i, 0] == 1)).sum()))
            if ok[i] and pok[i]:
                st["decision_checked" if cols[11][i].startswith("decision") else "env_checked"] += 1
            if not ok[i]:
                st["fallback"] += 1
            else:
                st["base_checked"] += 1
                got = out[i, self.mask]
                if got.tobytes() != cols[9][i].tobytes():
                    st["base_mismatch"] += 1
                    self._report("base", i, cols, got, cols[9][i], np.flatnonzero(self.mask))
            if not pok[i]:
                st["fallback"] += 1
            else:
                st["priv_checked"] += 1
                if pout[i].tobytes() != cols[10][i].tobytes():
                    st["priv_mismatch"] += 1
                    self._report("priv", i, cols, pout[i], cols[10][i], np.arange(22423))
        self.buf = []

    def _report(self, what, i, cols, got, ref, index):
        if len(self.reports) >= self.max_report:
            return
        from pol_env.Tribes.py.batched import spec

        bad = np.flatnonzero(got.view(np.uint32) != ref.view(np.uint32))
        self.reports.append(dict(what=what, source=cols[11][i], game=self.stats["games"], n=int(len(bad)),
                                 first=[(spec.decode_obs_index(int(index[b])), float(ref[b]), float(got[b]))
                                        for b in bad[:5]]))

    # -- playing ----------------------------------------------------------------------------------------------------
    def play_game(self, seed: int, seat: int, opponent: str, rng):
        env, pe = self.env, self.pe
        T.check_seed(seed)
        self.league.next_seat = seat
        self.league.next_snapshot = None
        env.league_scripted_prob = 0.0
        if opponent == "champion":
            if env._kevinz is None or env.kevinz_spec != "champion_polybots":
                env.kevinz_spec = "champion_polybots"
                env._kevinz = pe.make_kevinz_seat("champion_polybots", env.ef, env.config.size)
            env.league_scripted_prob = 1.0
        else:
            env.config.opponent = opponent
        if not getattr(env.game, "_fuzz_tap", False):
            env.game.play = self._tap_factory(env.game)
            env.game._fuzz_tap = True
        obs, info = env.reset(options=dict(map_seed=seed, learner_seat=seat))
        self.env_point(obs, info)
        done = False
        steps = 0
        while not done:
            valid = np.flatnonzero(info["legal_action_valid_mask"])
            ids = info["legal_global_ids_padded"]
            # a random learner that ends its turn less often (longer games, more units and cities)
            gid = int(ids[rng.choice(valid)])
            if gid == 0 and len(valid) > 1 and rng.random() < 0.7:
                gid = int(ids[rng.choice(valid[1:])])
            obs, r, term, trunc, info = env.step(gid)
            steps += 1
            done = term or trunc
            if not done:
                self.env_point(obs, info)
        self.stats["games"] += 1
        self.stats["by_opponent"][opponent] = self.stats["by_opponent"].get(opponent, 0) + 1
        return steps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", type=int, default=50000,
                    help="stop after this many compared points (decision points plus env re-checks)")
    ap.add_argument("--decision-points", type=int, default=0,
                    help="if > 0, stop instead after this many distinct engine decisions (env re-checks of the "
                         "learner's own decisions are not counted)")
    ap.add_argument("--seed", type=int, default=31000, help="first data seed (>= 30000)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--opponents", default="random,rush,champion")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    T.check_seed(args.seed)
    warnings.simplefilter("ignore", RuntimeWarning)   # polybots_extra's known matmul warnings
    fz = Fuzzer(batch=args.batch)
    opps = [o for o in args.opponents.split(",") if o and (o != "champion" or fz.have_champion)]
    rng = np.random.default_rng([args.seed, 5])
    t0 = time.time()
    seed = args.seed
    k = 0
    def more():
        if args.decision_points > 0:
            return fz.stats["decision_points"] < args.decision_points
        return fz.stats["points"] + len(fz.buf) < args.decisions

    while more():
        fz.play_game(seed, 1 + (k // len(opps)) % 2, opps[k % len(opps)], rng)
        seed += 1
        k += 1
    fz.flush()
    st = dict(fz.stats, seconds=round(time.time() - t0, 1), first_seed=args.seed, last_seed=seed - 1,
              opponents=opps, champion=fz.have_champion, reports=fz.reports)
    checks = st["base_checked"] + st["priv_checked"] + st["fallback"]
    st["fallback_rate"] = st["fallback"] / max(1, checks)
    text = json.dumps(st, indent=1, default=str)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    fz.env.close()
    failed = st["base_mismatch"] or st["priv_mismatch"] or st["fallback_rate"] > 0.001
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
