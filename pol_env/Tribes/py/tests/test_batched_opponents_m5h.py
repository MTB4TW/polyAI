"""M5h (batched-pipeline plan): exact batched opponents (docs/batched-pipeline/m5h-opponents.md).

- champion (opponents/champion_fast.py, used by champion_slots `pairsafe`): the trunk as one GEMM per conv over
  blocks of states (`trunk_gemm`) and pooled / global / critic / heads as stacked matmuls must equal the champion's
  own per-state code bit for bit (random states, every block size, duplicates). Needs KEVINZ_CHAMPION_WEIGHTS.
- snapshot (opponents/snapshot_exact.py, snapshot_pool `stacked`): the batched forward must give the batch-1
  probability rows bit for bit (random-init and allfeat 1M weights; 1..512 legal rows, holes in the valid mask,
  repeated states, k across the conv chunk); ineligible agents and a failed live verification fall back to batch 1.
  No JVM: the agent is built directly under the coach observation layout.
- replay (JVM, POLYVISION_RUN_JAVA_TESTS=1): the slot machine replays the recorded snapshot games with `stacked`
  (snapshot pool) exactly, every decision also checked against batch 1.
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
ALLFEAT = REPO_ROOT / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"
FIXTURE_SMOKE = Path(__file__).resolve().parent / "data/batched/smoke"


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


def _combat_env():
    os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
    os.environ.setdefault("POLYVISION_ENGINE", "polybots")


@unittest.skipUnless(WEIGHTS, "champion weights not set (KEVINZ_CHAMPION_WEIGHTS)")
class ChampionFastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _combat_env()
        from pol_env.Tribes.py.batched.opponents import champion_fast as CF
        from tools.kevinz_bot import champion as C
        cls.C, cls.CF = C, CF
        cls.net = C.Network(C.load_params())
        cls.c = int(cls.net.p["stem"].shape[2])
        cls.gdim = int(cls.net.p["global.w"].shape[0]) - 2 * int(cls.net.width)
        rng = np.random.default_rng(31337)
        n = 41
        b = (rng.random((n, 11, 11, cls.c)) < 0.07).astype(np.float32)
        b[::4] = rng.standard_normal((len(b[::4]), 11, 11, cls.c)).astype(np.float32)
        b[9] = b[2]
        g = rng.standard_normal((n, cls.gdim)).astype(np.float32)
        cls.boards, cls.globs = b, g

    def test_gemm_trunk_equals_per_state_trunk(self):
        C, CF = self.C, self.CF
        ok = CF.gemm_ok(self.net, 11, 11, self.c)
        if not ok:
            self.skipTest("trunk_gemm's selftest fails on this BLAS (the per-state trunk is used); nothing to check")
        with np.errstate(all="ignore"):
            ref = [C._trunk_fast(self.net, self.boards[i:i + 1])[0] for i in range(len(self.boards))]
            for k in (1, 2, 3, 7, 8, 15, 16, 17, 33, 41):
                got = CF.trunk_gemm(self.net, self.boards[:k])
                for i in range(k):
                    self.assertEqual(got[i].tobytes(), ref[i].tobytes(), (k, i))

    def test_encode_stacked_equals_network_encode(self):
        C, CF = self.C, self.CF
        self.assertTrue(CF.selftest(self.net, 11, 11, self.c, self.gdim))
        for gemm in (True, False):
            saved = CF.GEMM[0]
            CF.GEMM[0] = gemm
            try:
                with np.errstate(all="ignore"):
                    for k in (1, 5, 16, 41):
                        tiles, g, v = CF.encode_stacked(self.net, self.boards[:k], self.globs[:k])
                        for i in range(k):
                            t1, g1, v1 = self.net.encode(self.boards[i:i + 1], self.globs[i:i + 1])
                            self.assertEqual(t1[0].tobytes(), tiles[i].tobytes(), (gemm, k, i))
                            self.assertEqual(g1[0].tobytes(), g[i].tobytes(), (gemm, k, i))
                            self.assertEqual(v1.tobytes(), v[i:i + 1].tobytes(), (gemm, k, i))
            finally:
                CF.GEMM[0] = saved

    def test_heads_equal_per_state_heads(self):
        C, CF = self.C, self.CF
        net = self.net
        n = 121
        with np.errstate(all="ignore"):
            tiles, g, _ = CF.encode_stacked(net, self.boards[:13], self.globs[:13])
            fam = np.arange(13) % C.FAMILIES
            src = np.array([0, n - 1] + list(range(5, 5 + 11)))
            fl, sl = CF.family_logits(net, g), CF.source_logits(net, tiles, fam)
            tl = CF.target_logits(net, tiles, g, fam, src)
            for j in range(13):
                self.assertEqual(net.family_logits(g[j]).tobytes(), fl[j].tobytes())
                self.assertEqual(net.source_logits(tiles[j], int(fam[j])).tobytes(), sl[j].tobytes())
                self.assertEqual(net.target_logits(tiles[j], g[j], int(fam[j]), int(src[j])).tobytes(), tl[j].tobytes())


class SnapshotExactTest(unittest.TestCase):
    """snapshot_exact.ExactForward vs the agent's own batch-1 forward (no JVM)."""

    @classmethod
    def setUpClass(cls):
        cls._environ = dict(os.environ)
        _combat_env()
        from tools.batched.record_traces import COACH_ENV
        os.environ.update(COACH_ENV)
        import torch
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        cls.torch = torch
        torch.manual_seed(5)
        cls.agents = {"random": SpatialResNetAgent(action_space_n=108821, composed_actions=True,
                                                   legal_action_feature_dim=161, max_legal_actions=512).eval()}
        if ALLFEAT.exists():
            a = SpatialResNetAgent(action_space_n=108821, composed_actions=True, legal_action_feature_dim=161,
                                   max_legal_actions=512)
            a.load_state_dict(torch.load(str(ALLFEAT), map_location="cpu", weights_only=False))
            cls.agents["allfeat_1m"] = a.eval()

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)

    def _states(self, n, W=512, seed=0):
        rng = np.random.default_rng(seed)
        vecs = (rng.random((n, 22423)) < 0.04).astype(np.float32) * rng.random((n, 22423)).astype(np.float32)
        idss, valids, featss = [], [], []
        for j in range(n):
            cnt = [1, 20, W, 3, 64, W - 1, 33][j % 7]
            ids = np.zeros(W, np.int64)
            ids[:cnt] = np.sort(rng.choice(108821, size=cnt, replace=False))
            valid = np.zeros(W, bool)
            valid[:cnt] = True
            if j % 5 == 4 and cnt > 2:
                valid[cnt // 2] = False
            feats = np.zeros((W, 161), np.float32)
            feats[:cnt] = rng.random((cnt, 161)).astype(np.float32)
            feats[:cnt, 43:47] = rng.integers(0, 11, (cnt, 4)) / 10.0
            idss.append(ids)
            valids.append(valid)
            featss.append(feats)
        vecs[11 % n] = vecs[0]
        return vecs, idss, valids, featss

    def test_probabilities_are_batch1_bitwise(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        vecs, idss, valids, featss = self._states(40)
        for name, agent in self.agents.items():
            fw = SE.ExactForward(agent)
            fw._rec = {"ok": None, "verified": 0}   # fresh checks for this test
            self.assertTrue(fw.selftest(22423, 512, 161), name)
            print(f"[snapshot conv modes] {name}: {fw.conv_modes}")
            if sys.platform == "darwin" and SE.CONV_MODES == SE.CONV_MODES_ALL:
                # Accelerate: every conv keeps M5h's wide GEMM. Anything else is still exact but slower (state_module
                # is the batch-1 cost), and only this assertion would notice.
                self.assertEqual(fw.conv_modes, ["wide"] * len(fw.convs()), name)
            ref = [fw.batch1(vecs[j], idss[j], valids[j], featss[j]) for j in range(40)]
            for a, b in ((0, 1), (0, 3), (3, 19), (2, 18), (0, 40)):
                p = fw.probs(vecs[a:b], idss[a:b], valids[a:b], featss[a:b])
                for r in range(b - a):
                    self.assertTrue(self.torch.equal(p[r], ref[a + r]), (name, a, b, r))

    def test_every_conv_mode_is_exact_when_its_layer_check_passes(self):
        """CHANGELOG 145: each conv batching mode forced alone. state_module (the module on each [1, C, H, W] state)
        is the reference's own call and must pass everywhere; wide / state_gemm pass where their BLAS allows (all
        of them on the Mac) and must then give batch-1 rows bit for bit. The default candidate list always passes."""
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        vecs, idss, valids, featss = self._states(20, seed=11)
        saved = SE.CONV_MODES
        try:
            for name, agent in self.agents.items():
                ref = None
                for modes in [(m,) for m in SE.CONV_MODES_ALL] + [SE.CONV_MODES_ALL]:
                    SE.CONV_MODES = modes
                    fw = SE.ExactForward(agent)
                    fw._rec = {"ok": None, "verified": 0}
                    ok = fw.selftest(22423, 512, 161)
                    if modes in (("state_module",), SE.CONV_MODES_ALL):
                        self.assertTrue(ok, (name, modes))
                    if not ok:
                        continue
                    self.assertEqual(len(fw.conv_modes), len(fw.convs()))
                    self.assertTrue(set(fw.conv_modes) <= set(modes), (name, modes, fw.conv_modes))
                    if ref is None:
                        ref = [fw.batch1(vecs[j], idss[j], valids[j], featss[j]) for j in range(20)]
                    for a, b in ((0, 1), (0, 20), (3, 7)):
                        p = fw.probs(vecs[a:b], idss[a:b], valids[a:b], featss[a:b])
                        for r in range(b - a):
                            self.assertTrue(self.torch.equal(p[r], ref[a + r]), (name, modes, a, b, r))
        finally:
            SE.CONV_MODES = saved

    def test_layer_check_covers_every_chunk_size(self):
        """A mode whose bits change at a chunk size outside {1, 2, 3, 5, 16} (here: `wide` at k = 7, one ulp) must be
        rejected by the layer check; the whole-forward selftest alone would not see k = 7. The next exact mode is
        used instead and the forward stays batch-1 exact."""
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        agent = self.agents["random"]
        vecs, idss, valids, featss = self._states(16, seed=13)
        for bad_k in (7, SE.CONV_CHUNK - 1):
            fw = SE.ExactForward(agent)
            fw._rec = {"ok": None, "verified": 0}
            orig = fw._apply_conv

            def perturbed(conv, mode, x, layout, orig=orig, bad_k=bad_k):
                out, lay = orig(conv, mode, x, layout)
                k = x.shape[1] if layout == "ck" else x.shape[0]
                if mode == "wide" and k == bad_k:
                    out = out.clone()
                    flat = out.view(-1)
                    flat[0] = self.torch.nextafter(flat[0], self.torch.tensor(float("inf")))
                return out, lay

            fw._apply_conv = perturbed
            saved = SE.CONV_MODES
            try:
                SE.CONV_MODES = SE.CONV_MODES_ALL
                self.assertTrue(fw.selftest(22423, 512, 161), bad_k)
            finally:
                SE.CONV_MODES = saved
            self.assertNotIn("wide", fw.conv_modes, (bad_k, fw.conv_modes))
            ref = [fw.batch1(vecs[j], idss[j], valids[j], featss[j]) for j in range(16)]
            p = fw.probs(vecs, idss, valids, featss)     # one chunk of 16; then 7 / 15 states
            q = fw.probs(vecs[:bad_k], idss[:bad_k], valids[:bad_k], featss[:bad_k])
            for r in range(16):
                self.assertTrue(self.torch.equal(p[r], ref[r]), (bad_k, r))
            for r in range(bad_k):
                self.assertTrue(self.torch.equal(q[r], ref[r]), (bad_k, r))

    def test_conv_modes_stat_lists_only_passing_models(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        fw = SE.ExactForward(self.agents["random"])
        fw._rec = {"ok": None, "verified": 0}
        self.assertTrue(fw.selftest(22423, 512, 161))
        self.assertIn(f"{fw.fp[:8]}:{','.join(fw.conv_modes)}", SE.STATS["conv_modes"])
        self.torch.manual_seed(8)
        other = type(self.agents["random"])(action_space_n=108821, composed_actions=True,
                                            legal_action_feature_dim=161, max_legal_actions=512).eval()
        failing = SE.ExactForward(other)
        failing._rec = {"ok": None, "verified": 0}
        orig = failing.probs
        failing.probs = lambda *a: orig(*a) * 1.0000001 + 1e-9   # the whole-forward check fails after the layer check
        before = SE.STATS["conv_modes"]
        self.assertFalse(failing.selftest(22423, 512, 161))
        self.assertEqual(SE.STATS["conv_modes"], before)
        self.assertNotIn(failing.fp[:8], SE.STATS["conv_modes"])

    def test_ineligible_agent_keeps_batch1(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent

        class Other(SpatialResNetAgent):
            def _distribution(self, *a, **k):
                return super()._distribution(*a, **k)

        self.torch.manual_seed(6)
        other = Other(action_space_n=108821, composed_actions=True, legal_action_feature_dim=161,
                      max_legal_actions=512).eval()
        self.assertFalse(SE.eligible(other))

        class Model:
            agent = other
            _torch = self.torch

        self.assertIsNone(SE.forward_for(Model()))

    def test_failed_verification_turns_the_path_off(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        self.torch.manual_seed(7)
        agent = type(self.agents["random"])(action_space_n=108821, composed_actions=True,
                                            legal_action_feature_dim=161, max_legal_actions=512).eval()

        class Model:
            pass

        m = Model()
        m.agent, m._torch = agent, self.torch
        vecs, idss, valids, featss = self._states(4, seed=3)
        p = SE.exact_probs(m, vecs, idss, valids, featss)
        self.assertIsNotNone(p)
        fw = m._m5h_exact
        fw.verified = 0
        orig = fw.probs
        fw.probs = lambda *a: orig(*a) * 1.0000001 + 1e-9      # a wrong row: the live check must catch it
        self.assertIsNone(SE.exact_probs(m, vecs, idss, valids, featss))
        self.assertIs(fw.ok, False)
        self.assertIsNone(SE.forward_for(m))
        fw.ok = None   # do not leak the failure into other tests that share these weights (none do)


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
@unittest.skipUnless(sys.platform == "darwin",
                     "fixture recorded on macOS: Linux's batch-1 snapshot bits differ, so the replay leaves the recording "
                     "on any path (linux-exact-opponents.md); the live stacked gates of test_batched_combined.py cover Linux")
class StackedReplayTest(unittest.TestCase):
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
        for s in ["edge"] + os.environ.get("POLYVISION_BATCHED_L1_SETS", "full").split():
            if (T.TRACE_ROOT / s).exists():
                traces += list(T.iter_traces(s))
        cls.traces = [t for t in traces if t.meta["opponent"] == "snapshot"]

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)
        os.chdir(cls._cwd)

    def test_stacked_replays_exactly(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP

        for k in SP.STACKED_STATS:
            SP.STACKED_STATS[k] = 0
        modes = {"snapshot": "stacked"}
        sr = self.S.SlotReplay(min(16, len(self.traces)), modes=modes, snapshot_pool=True,
                               deciders={"snapshot": SP.decider("stacked", check=True)})
        rep = self.S.replay_traces(self.traces, sr=sr)
        st = dict(SP.STACKED_STATS)
        print("[stacked snapshot]", st, "games exact:", rep.ok, "games:", len(self.traces))
        self.assertTrue(rep.ok, rep)
        self.assertGreater(st["decisions"], 0)
        self.assertEqual(st["ineligible"], 0, st)
        self.assertEqual(st["bitwise"], st["checked"], st)
        self.assertEqual(st["checked"], st["decisions"], st)
        self.assertLess(st["groups"], st["decisions"])  # requests really were batched


if __name__ == "__main__":
    unittest.main()
