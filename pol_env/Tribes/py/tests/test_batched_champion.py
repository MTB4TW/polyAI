"""E1 (batched-pipeline plan M2): batched champion decisions vs the champion's own move_game.

Champion decisions are captured while the slot machine replays the recorded champion games in exact mode
(`move_game` per slot; the replay itself must match the traces). Every captured state (board, glob, catalog, the
seat's rng state for :sample, and the exact triple) is then decided again in batches of N in {1, 8, 32, 128}:

- `batched` (champion_slots mode "batched", ChampionPolicy.act_batch's arithmetic: one trunk + pooled/global/critic
  pass over the batch): test_act_batch_equals_move_game. Production may use this mode only while it passes on at
  least 10k states (plan E1). It is the gate, so it fails loudly when any triple differs;
- `pairsafe` (trunk batched, pooled/global/critic per state): triples AND the network outputs (tiles, g) must be
  bitwise equal to the single-state encode.

Finally the slot machine replays the champion traces with the batched and pairsafe deciders and must match them.

Needs KEVINZ_CHAMPION_WEIGHTS (hash-checked; skipped without), engine_fast, JDK 11 on PATH and
POLYVISION_RUN_JAVA_TESTS=1. The 10k-state floor applies when runs/positions/batched/full is recorded.
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
WEIGHTS = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
FIXTURE_SMOKE = Path(__file__).resolve().parent / "data/batched/smoke"
NS = (1, 8, 32, 128)


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class _Checker:
    """Streams captured states through the batched modes in buffers of max(NS) states (bounded memory)."""

    def __init__(self):
        self.buf = []
        self.counts = {(m, n): [0, 0] for m in ("batched", "pairsafe") for n in NS}  # [states, equal]
        self.net_bitwise = {"pairsafe": [0, 0], "batched": [0, 0]}  # [states, tiles&g bitwise equal to single]
        self.states = 0

    def add(self, item):
        self.buf.append(item)
        self.states += 1
        if len(self.buf) >= max(NS):
            self.flush()

    def _policy(self, item):
        from tools.kevinz_bot.champion import ChampionPolicy
        net, sample, rng_state = item["net"], item["sample"], item["rng"]
        p = ChampionPolicy.__new__(ChampionPolicy)
        p.net, p.sample = net, sample
        p.rng = np.random.default_rng()
        p.rng.bit_generator.state = rng_state
        return p

    def flush(self):
        from pol_env.Tribes.py.batched.opponents import champion_slots as CS

        buf, self.buf = self.buf, []
        if not buf:
            return
        net = buf[0]["net"]
        singles = [net.encode(b["board"][None], b["glob"][None]) for b in buf]
        for mode in ("batched", "pairsafe"):
            for n in NS:
                for a in range(0, len(buf), n):
                    chunk = buf[a:a + n]
                    pols = [self._policy(b) for b in chunk]
                    tri = CS.act_prepared(pols, [b["board"] for b in chunk], [b["glob"] for b in chunk],
                                          [b["cat"] for b in chunk], chunk[0]["size"], mode)
                    c = self.counts[(mode, n)]
                    c[0] += len(chunk)
                    c[1] += sum(int(t == b["triple"]) for t, b in zip(tri, chunk))
                    if n == max(NS):
                        enc = CS.encode_pairsafe if mode == "pairsafe" else CS.encode_batched
                        tiles, g, _ = enc(net, np.stack([b["board"] for b in chunk]),
                                          np.stack([b["glob"] for b in chunk]))
                        for k in range(len(chunk)):
                            st, sg, _ = singles[a + k]
                            ok = (tiles[k].tobytes() == st[0].tobytes()) and (g[k].tobytes() == sg[0].tobytes())
                            self.net_bitwise[mode][0] += 1
                            self.net_bitwise[mode][1] += int(ok)


@unittest.skipUnless(RUN_JAVA and _engine_ok() and WEIGHTS,
                     "needs engine_fast, the JVM, POLYVISION_RUN_JAVA_TESTS=1 and KEVINZ_CHAMPION_WEIGHTS")
class BatchedChampionE1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._environ = dict(os.environ)
        cls._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
        from tools.batched import slot_replay as S
        from tools.batched import traces as T

        cls.S = S
        S.setup_coach_process()
        traces = list(T.iter_traces(FIXTURE_SMOKE))
        cls.full = (T.TRACE_ROOT / "full").exists()
        for s in ("edge", "full"):
            if (T.TRACE_ROOT / s).exists():
                traces += list(T.iter_traces(s))
        cls.traces = [t for t in traces if str(t.meta["opponent"]).startswith("champion")]
        checker = _Checker()
        sr = S.SlotReplay(min(32, len(cls.traces)))
        orig_seat = sr.champion.seat

        def seat(spec):
            s = orig_seat(spec)
            pol = s.policy
            orig_act = pol.act

            def act(board, glob, cat, size, pol=pol, orig_act=orig_act):
                rng = pol.rng.bit_generator.state
                out = orig_act(board, glob, cat, size)
                checker.add(dict(board=np.array(board), glob=np.array(glob), cat=cat, size=int(size), net=pol.net,
                                 sample=pol.sample, rng=rng, triple=tuple(int(x) for x in out[0])))
                return out

            pol.act = act
            return s

        sr.champion.seat = seat
        cls.rep = S.replay_traces(cls.traces, have_champion=True, sr=sr)
        checker.flush()
        cls.checker = checker

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)
        os.chdir(cls._cwd)

    def _report(self):
        c = self.checker
        return {"states": c.states, "triples_equal": {f"{m}@{n}": f"{v[1]}/{v[0]}" for (m, n), v in c.counts.items()},
                "net_bitwise_at_128": {m: f"{v[1]}/{v[0]}" for m, v in c.net_bitwise.items()}}

    def test_exact_replay_of_champion_traces(self):
        self.assertTrue(self.rep.ok, str(self.rep))
        self.assertGreater(self.checker.states, 100)
        if self.full:
            self.assertGreaterEqual(self.checker.states, 10000, self._report())

    def test_act_batch_equals_move_game(self):
        rep = self._report()
        print("[E1]", rep)
        for n in NS:
            s, eq = self.checker.counts[("batched", n)]
            self.assertEqual(eq, s, rep)

    def test_pairsafe_equals_move_game(self):
        rep = self._report()
        for n in NS:
            s, eq = self.checker.counts[("pairsafe", n)]
            self.assertEqual(eq, s, rep)
        s, eq = self.checker.net_bitwise["pairsafe"]
        self.assertEqual(eq, s, rep)

    def test_slot_machine_replays_with_batched_deciders(self):
        from pol_env.Tribes.py.batched import opponents as O

        for mode in ("pairsafe", "batched"):
            modes = {"champion": mode}
            sr = self.S.SlotReplay(min(32, len(self.traces)), modes=modes, deciders=O.deciders(modes))
            rep = self.S.replay_traces(self.traces, have_champion=True, sr=sr)
            self.assertTrue(rep.ok, f"{mode}: {rep}")
            self.assertGreater(sr.machine.stats["decides"], 0)


if __name__ == "__main__":
    unittest.main()
