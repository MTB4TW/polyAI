"""The fast polybots encoder (pol_env/Tribes/py/polybots_fast_encoder.py, POLYVISION_FAST_ENCODER) gives exactly
the slow path's arrays.

- Always: the pieces that replace numpy / regex calls agree with them (the short-list mean, the move pattern).
- engine_fast installed and POLYVISION_RUN_JAVA_TESTS=1: games on data seeds (30000+) between scripted players,
  every decision encoded by both paths (legal ids and their order, slots, valid mask, legal-action features,
  observation vector, held-back village captures, array() of the own and the merged view), plus malformed
  observations (the fast path must hand them to the slow path, errors included) and encoder copies (the fast copy
  shares memo caches). Positions recorded by tools/check_fast_paths.py record-encoder are replayed too when they
  exist (encoder built with the interface of POLYVISION_FAST_ENCODER_MODEL, default B0, when present;
  POLYVISION_FAST_ENCODER_POSITIONS, default runs/positions/encoder in this checkout, at most
  POLYVISION_FAST_ENCODER_TEST_LIMIT of them, default 600).

    POLYVISION_RUN_JAVA_TESTS=1 .venv/bin/python -m unittest -v tools.tests.test_fast_encoder
"""

import copy
import os
import random
import unittest
from pathlib import Path

import numpy as np

from pol_env.Tribes.py import polybots_env as pe
from pol_env.Tribes.py import polybots_fast_encoder as fe

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
REPO_ROOT = Path(__file__).resolve().parents[2]
POSITIONS = Path(os.environ.get("POLYVISION_FAST_ENCODER_POSITIONS", REPO_ROOT / "runs/positions/encoder"))
MODEL = Path(os.environ.get("POLYVISION_FAST_ENCODER_MODEL",
                            REPO_ROOT / "runs/init/b0/model_checkpoint_6832896.cleanrl_model"))
LIMIT = int(os.environ.get("POLYVISION_FAST_ENCODER_TEST_LIMIT", "600"))


def _real_engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == pe.ENGINE_RULES_VERSION else None


class PieceTest(unittest.TestCase):
    def test_wrapper_supported_needs_plain_legal_list(self):
        """An empty (or non-dict) _current_legal_actions: the slow path (its village validation would ask Py4J)."""
        from types import SimpleNamespace

        ok = SimpleNamespace(_current_legal_actions=[{"type": "END_TURN"}])
        self.assertTrue(fe.wrapper_supported(ok))
        for legal in ([], None, [object()], [{"type": "END_TURN"}, "x"]):
            self.assertFalse(fe.wrapper_supported(SimpleNamespace(_current_legal_actions=legal)), legal)

    def test_extras_interface_is_opt_in(self):
        """A coach-v1 wrapper (extra polybots inputs / extra action families) takes the fast path only with
        POLYVISION_FAST_ENCODER_EXTRA=1 (parity: tools/tests/test_fast_encoder_coach.py); a plain wrapper is
        unaffected by that setting."""
        from types import SimpleNamespace

        legal = [{"type": "END_TURN"}]
        plain = SimpleNamespace(_current_legal_actions=legal)
        coach = SimpleNamespace(_current_legal_actions=legal, POLYBOTS_EXTRA=True, EXTRA_ACTIONS=("BUILD_ROAD",))
        for value, on in ((None, False), ("0", False), ("off", False), ("1", True), ("true", True)):
            env = {} if value is None else {fe.FAST_ENCODER_EXTRA_ENV_VAR: value}
            self.assertEqual(fe.fast_encoder_extra_enabled(env), on, value)
        saved = os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
        try:
            self.assertFalse(fe.wrapper_supported(coach))
            self.assertTrue(fe.wrapper_supported(plain))
            os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = "1"
            self.assertTrue(fe.wrapper_supported(coach))
            self.assertTrue(fe.wrapper_supported(plain))
        finally:
            os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
            if saved is not None:
                os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = saved

    def test_layout_follows_the_wrapper_not_the_environment(self):
        """The layout is the one the wrapper's own _dict_to_array builds: POLYBOTS_EXTRA comes from the wrapper, so a
        wrapper without the extra inputs gets the layout without the extra block even when POLYVISION_POLYBOTS_EXTRA=1
        is set in the process (M5a: before, the variable decided, the length check failed and the slow path ran;
        both give the same arrays), and an extras wrapper gets the extra block with the variable unset."""
        from types import SimpleNamespace

        from pol_env.Tribes.py.environment_contract import observation_layout

        saved = os.environ.get("POLYVISION_POLYBOTS_EXTRA")
        try:
            for value in ("1", "0", None):
                if value is None:
                    os.environ.pop("POLYVISION_POLYBOTS_EXTRA", None)
                else:
                    os.environ["POLYVISION_POLYBOTS_EXTRA"] = value
                for extra in (False, True):
                    w = SimpleNamespace(RULES_VERSION=None, FOG_MEMORY=False, UNIT_STATUS=True, POLYBOTS_EXTRA=extra)
                    got = fe._layout(w, 11, 11)
                    want = observation_layout(11, 11, None, False, True, extra)  # what _dict_to_array passes
                    self.assertEqual(got, want, (value, extra))
                    self.assertEqual(got.polybots_extra_end > got.polybots_extra_start, extra, (value, extra))
        finally:
            if saved is None:
                os.environ.pop("POLYVISION_POLYBOTS_EXTRA", None)
            else:
                os.environ["POLYVISION_POLYBOTS_EXTRA"] = saved

    def test_short_mean_is_numpy_mean(self):
        rng = random.Random(0)
        for _ in range(20000):
            n = rng.randint(1, 10)
            vals = [rng.choice([rng.random(), rng.randint(0, 6) / rng.randint(1, 6), 1.0, 0.0]) for _ in range(n)]
            self.assertEqual(fe._np_mean(vals), float(np.mean(vals)), vals)
            ints = [rng.randint(1, 9) for _ in range(n)]
            self.assertEqual(fe._np_mean(ints), float(np.mean(ints)), ints)

    def test_move_pattern_is_the_wrappers(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        class Host:
            _parse_move_unit_and_dest_from_action_repr = TribesGymWrapper._parse_move_unit_and_dest_from_action_repr

        host = Host()
        for r in ("MOVE by unit 1071 to 4 : 5", "move BY UNIT -3 to 10:0", "MOVE by unit 5 to x", "ATTACK by unit 9 to unit 3",
                  "CAPTURE by unit 1050 of target VILLAGE: -1", "", "by unit 1 2 3", "MOVE by unit 12 then to 3 : 4 to 5 : 6"):
            self.assertEqual(fe._parse_move(host, r), host._parse_move_unit_and_dest_from_action_repr(r), r)


def _encode_both(test, slow, fast, obs, legal, te):
    os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
    a = slow.encode(copy.deepcopy(obs), copy.deepcopy(legal), te)
    os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
    b = fast.encode(obs, legal, te)
    for name in ("vec", "ids", "valid", "feats"):
        x, y = getattr(a, name), getattr(b, name)
        test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), name)
        test.assertTrue(np.array_equal(x, y), name)
    test.assertEqual(list(a.id_to_raw.items()), list(b.id_to_raw.items()))
    test.assertEqual(a.queued, b.queued)


def _array_both(test, slow, fast, obs, te):
    os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
    x = slow.array(copy.deepcopy(obs), te)
    os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
    y = fast.array(obs, te)
    test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape))
    test.assertTrue(np.array_equal(x, y))


@unittest.skipUnless(_real_engine() is not None and RUN_JAVA,
                     "needs engine_fast 0.2.0 (rules 124) and POLYVISION_RUN_JAVA_TESTS=1")
class FastEncoderEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = dict(os.environ)
        if MODEL.exists():  # the interface the recorded positions were played with (B0's)
            from tools import check_fast_paths as cfp

            _pe, cls.encoder, _meta, _turns = cfp.start_encoder(MODEL)
        else:
            os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
            pe.use_rule_ids(os.environ.get(pe.RULES_ENV_VAR) or None)
            cls.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20))
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
        cls.slow = cls.encoder.copy()
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
        cls.fast = cls.encoder.copy()
        cls.ef = _real_engine()

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.saved)

    def _games(self, seeds, max_decisions=900):
        """Yield (turn, other view, turns ended) at every decision of rush-vs-random games on data seeds."""
        game = pe.EngineGame(pe.make_batch(self.ef, 11), self.ef)
        for seed in seeds:
            self.assertGreaterEqual(seed, 30000)
            rng = np.random.default_rng(seed)
            game.reset(seed, [pe.TRIBE_OUMAJI, pe.TRIBE_BARDUR] if seed % 2 else [pe.TRIBE_BARDUR, pe.TRIBE_IMPERIUS])
            for _ in range(max_decisions):
                if not game.playing():
                    break
                mover = game.mover()
                if game.turns_ended[mover] >= 20:
                    break
                turn = game.turn()
                yield turn, game.other_turn(), game.turns_ended[mover]
                index = pe.rush_move(turn, rng) if mover == 1 else pe.random_move(turn, rng)
                game.play(index)

    def test_games_on_data_seeds(self):
        from tools import arena_bot as ab

        start = [list(v) for v in fe.STATS.values()]
        n = 0
        for turn, other, te in self._games(range(30500, 30504)):
            tr = ab.translate(turn, te)
            if tr.legal:
                _encode_both(self, self.slow, self.fast, tr.obs, tr.legal, te)
            _array_both(self, self.slow, self.fast, ab.translate(turn, te, with_moves=False).obs, te)
            _array_both(self, self.slow, self.fast, ab.translate(pe.merge_views(turn, other), te, with_moves=False).obs, te)
            n += 1
        self.assertGreater(n, 200)
        ran = {k: v[0] - s[0] for (k, v), s in zip(fe.STATS.items(), start)}
        back = {k: v[1] - s[1] for (k, v), s in zip(fe.STATS.items(), start)}
        self.assertEqual(back, {k: 0 for k in back}, "the fast path handed translated positions to the slow path")
        self.assertGreater(ran["features"], 100)

    def test_turn_memo_gives_the_fresh_translation_and_encoding(self):
        from tools import arena_bot as ab
        from tools.check_fast_paths import compare_encoded

        os.environ[pe.TURN_MEMO_ENV_VAR] = "1"
        family = self.encoder.copy()
        sibling = family.copy()  # shares family's memo
        start = dict(pe.TURN_MEMO_STATS)
        n = 0
        for turn, _other, te in self._games(range(30510, 30512)):
            tr0 = ab.translate(turn, te)
            enc0 = self.fast.encode(tr0.obs, tr0.legal, te) if tr0.legal else None
            for enc_ in (family, sibling):  # the first call fills the memo, the sibling's is a hit
                tr, enc = enc_.translate_encode(turn, te)
                self.assertEqual((tr.legal, tr.arena_index), (tr0.legal, tr0.arena_index))
                self.assertEqual(enc is None, enc0 is None)
                if enc is not None:
                    self.assertEqual(compare_encoded(enc, enc0), [])
                    self.assertEqual(enc_.wrapper._queued_village_capture_unit_ids, set(enc0.queued))
                    self.assertEqual(enc_.wrapper._turn_count, te)
            n += 1
        self.assertGreater(n, 100)
        self.assertGreaterEqual(pe.TURN_MEMO_STATS["hits"] - start["hits"], n)
        os.environ[pe.TURN_MEMO_ENV_VAR] = "0"
        calls = pe.TURN_MEMO_STATS["calls"]
        turn, _other, te = next(self._games([30512]))
        family.translate_encode(turn, te)
        self.assertEqual(pe.TURN_MEMO_STATS["calls"], calls)  # off: the original code, no memo
        os.environ.pop(pe.TURN_MEMO_ENV_VAR)
        nomemo = self.encoder.copy()
        nomemo._turn_memo = None  # as PolybotsCombatEnv's opponent encoder (training)
        tr, enc = nomemo.translate_encode(turn, te)
        self.assertEqual(pe.TURN_MEMO_STATS["calls"], calls)
        tr0 = ab.translate(turn, te)
        self.assertEqual((tr.legal, tr.arena_index), (tr0.legal, tr0.arena_index))

    def test_recorded_positions(self):
        if not any(POSITIONS.glob("game_*.pkl")):
            self.skipTest(f"no recorded positions under {POSITIONS} (tools/check_fast_paths.py record-encoder)")
        from tools import check_fast_paths as cfp

        n = 0
        for names, rec in cfp.load_positions(POSITIONS, LIMIT):
            tr, own, merged, te = cfp.encoder_inputs(pe, names, rec)
            if tr.legal:
                _encode_both(self, self.slow, self.fast, tr.obs, tr.legal, te)
            _array_both(self, self.slow, self.fast, own, te)
            _array_both(self, self.slow, self.fast, merged, te)
            n += 1
        self.assertGreater(n, 0)

    def test_unusual_inputs_go_to_the_slow_path(self):
        from tools import arena_bot as ab

        turn, other, te = next(self._games([30600]))
        tr = ab.translate(turn, te)
        w = self.fast.wrapper

        # a unit field of another type, an extra action field, a move without coordinates (repr only)
        obs, legal = copy.deepcopy(tr.obs), copy.deepcopy(tr.legal)
        uid = next(iter(obs["unit"]))
        obs["unit"][uid]["x"] = float(obs["unit"][uid]["x"])
        self.assertFalse(fe.Board(w, obs).ok)
        _encode_both(self, self.slow, self.fast, obs, legal, te)
        obs, legal = copy.deepcopy(tr.obs), copy.deepcopy(tr.legal)
        for a in legal:
            if a["type"] == "MOVE":
                for k in ("src_x", "src_y", "dst_x", "dst_y"):
                    a.pop(k)
                break
        _encode_both(self, self.slow, self.fast, obs, legal, te)
        for a in legal:
            if a["type"] != "END_TURN":
                a["city_id"] = str(a.get("city_id", 1234))
        _encode_both(self, self.slow, self.fast, obs, legal, te)

        # a malformed board: both paths agree, or both raise the same error
        obs = copy.deepcopy(tr.obs)
        obs["board"]["terrain"] = obs["board"]["terrain"][:-1]
        self.assertIsNone(fe.obs_vector(w, obs))
        errors = []
        for flag, enc in (("0", self.slow), ("1", self.fast)):
            os.environ[fe.FAST_ENCODER_ENV_VAR] = flag
            try:
                errors.append(("ok", enc.array(copy.deepcopy(obs), te).tobytes()))
            except Exception as exc:  # noqa: BLE001 - the same error both ways is the contract
                errors.append((type(exc).__name__, str(exc)))
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
        self.assertEqual(errors[0], errors[1])

        # an owned unit whose home city is not one of our cities: the slow path's ObservationContractError
        obs = copy.deepcopy(tr.obs)
        mine = [k for k, u in obs["unit"].items() if u["tribeId"] == 0]
        if mine:
            obs["unit"][mine[0]]["cityID"] = 999_999
            self.assertIsNone(fe.obs_vector(w, obs))
            with self.assertRaises(Exception) as slow_err:
                os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
                self.slow.array(copy.deepcopy(obs), te)
            with self.assertRaises(Exception) as fast_err:
                os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
                self.fast.array(copy.deepcopy(obs), te)
            self.assertEqual(str(slow_err.exception), str(fast_err.exception))
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"

    def test_switch_off_runs_the_slow_path_only(self):
        from tools import arena_bot as ab

        turn, other, te = next(self._games([30700]))
        tr = ab.translate(turn, te)
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
        try:
            before = [list(v) for v in fe.STATS.values()]
            self.slow.encode(tr.obs, tr.legal, te)
            self.slow.array(tr.obs, te)
            self.assertEqual([list(v) for v in fe.STATS.values()], before)
        finally:
            os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"

    def test_copies_share_memo_caches_only(self):
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
        c = self.encoder.copy()
        w, v = self.encoder.wrapper, c.wrapper
        for name in fe.SHARED_MEMO_ATTRS:
            self.assertIs(getattr(v, name), getattr(w, name))
        self.assertIsNot(v._unit_previous_tiles, w._unit_previous_tiles)
        self.assertIsNot(v._current_legal_actions, w._current_legal_actions)
        self.assertIs(v._catalog, w._catalog)
        os.environ[fe.FAST_ENCODER_ENV_VAR] = "0"
        try:
            s = self.encoder.copy()
            for name in fe.SHARED_MEMO_ATTRS:
                self.assertIsNot(getattr(s.wrapper, name), getattr(w, name))
        finally:
            os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"


if __name__ == "__main__":
    unittest.main()
