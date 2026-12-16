"""The fast polybots encoder on the coach-v1 interface (POLYVISION_FAST_ENCODER_EXTRA=1, opt-in) gives exactly the
slow path's arrays: observation float32[22423] with the extra polybots block, legal ids (order, slots, valid mask),
legal-action features float32[512, 161] (47 base + 4 attack outcome + 110 extra columns), held-back captures, and
array() of the own view and of the merged view (the privileged critic's input, extra block zero).

- engine_fast installed and POLYVISION_RUN_JAVA_TESTS=1 (starts the Tribes wrapper, JVM):
  * games between random, rush and (KEVINZ_CHAMPION_WEIGHTS set) champion players on data seeds 30000+, every
    decision of both seats encoded both ways, each seat with its own extra-input memory (polybots_extra.attach);
  * games of a scripted mind-bender player (Xin-xi; researches Climbing -> Meditation -> Philosophy, trains mind
    benders, takes HEAL_OTHERS / CONVERT / MAKE_VETERAN / DESTROY whenever legal) against rush, so that HEAL_OTHERS
    and CONVERT, which the plain games never reach, get slots and are compared too (all seven extra families);
  * PolybotsCombatEnv end to end: two envs (fast extra path on / off) stepped in lockstep with the same seeds and
    learner actions against random, rush, champion (KEVINZ_CHAMPION_WEIGHTS) and a league snapshot (the 1M
    allfeat checkpoint when present: its own encode goes through the same path), both learner seats; every obs,
    reward, termination and info array (privileged obs included) must be identical.
  Every comparison is bytewise (np.array_equal plus equal bytes, so NaN would count as different only if the bits
  differ), and the fast parts must not have handed any position back to the slow path (STATS). The slow-path
  encoders and envs get their own empty static-row memo caches (fast_encoder.SHARED_MEMO_ATTRS), so no memoized
  feature row computed by one path is served to the other.

    export PATH=<JDK 11>/bin:$PATH
    POLYVISION_RUN_JAVA_TESTS=1 .venv/bin/python -m unittest -v tools.tests.test_fast_encoder_coach

POLYVISION_FAST_ENCODER_COACH_GAMES (default 6) sets the number of games per opponent kind.
"""

import copy
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from pol_env.Tribes.py import polybots_env as pe
from pol_env.Tribes.py import polybots_fast_encoder as fe

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(os.environ.get("POLYVISION_FAST_ENCODER_COACH_SNAPSHOT",
                               REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"))
GAMES = int(os.environ.get("POLYVISION_FAST_ENCODER_COACH_GAMES", "6"))
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))

# The coach-v1 interface (cluster coach recipe; the 1M allfeat checkpoint's sidecar).
COACH_INTERFACE = {
    "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots",
    "POLYVISION_RULES": "polytopia_2_15", "POLYVISION_MAX_TURNS": "20", "POLYVISION_MAX_LEGAL_ACTIONS": "512",
    "POLYVISION_FOG_MEMORY": "0", "POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "1",
    "POLYVISION_COMBAT_EXTRA_ACTIONS": "BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT",
    "POLYVISION_COMBAT_RULES_OFF": "city_wall_mask,unit2_backtrack,village_capture_freeze,village_forced_moves,"
                                   "village_progress_moves",
    "POLYVISION_INFO_MODE": "fast",
}


def _real_engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == pe.ENGINE_RULES_VERSION else None


EXTRA_FAMILIES = tuple(COACH_INTERFACE["POLYVISION_COMBAT_EXTRA_ACTIONS"].split(","))


def independent_copy(encoder):
    """encoder.copy() with its own empty static-row memo caches: WrapperEncoder.copy shares them on the fast path,
    which would let one path serve the other a memoized feature row."""
    c = encoder.copy()
    for name in fe.SHARED_MEMO_ATTRS:
        if hasattr(c.wrapper, name):
            setattr(c.wrapper, name, type(getattr(c.wrapper, name))())
    return c


def bender_move(turn, rng):
    """A scripted mind-bender player (to reach HEAL_OTHERS and CONVERT): heal / convert / promote / destroy /
    capture when legal; research Philosophy, Meditation, Climbing; train mind benders; otherwise sometimes rush,
    sometimes a random move or the end of the turn."""
    from tools import arena_bot as ab

    names = pe.move_kinds(turn)
    moves = np.asarray(turn.moves)
    cols = {n: i for i, n in enumerate(turn.names["move_fields"])}
    p = ab.planes(turn)
    order = list(range(len(names)))
    rng.shuffle(order)

    def field(i, name):
        return int(moves[i][cols[name]])

    for i in order:
        if names[i] in ("HealOthers", "Promote", "Destroy", "Capture"):
            return i
        if names[i] == "Attack" and field(i, "source") >= 0:
            sx, sy = p.xy(field(i, "source"))
            if int(p["unit_kind"][sx, sy]) == ab.UNIT_MIND_BENDER:
                return i
    tech = {v: k for k, v in ab.TECH_TO_OURS.items()}
    for t in (tech["PHILOSOPHY"], tech["MEDITATION"], tech["CLIMBING"]):
        for i in order:
            if names[i] == "Research" and field(i, "option") == t:
                return i
    for i in order:
        if names[i] == "Train" and field(i, "option") == ab.UNIT_MIND_BENDER:
            return i
    if rng.random() < 0.3:
        return pe.rush_move(turn, rng)
    return pe.end_turn_index(turn) if rng.random() < 0.5 else pe.random_move(turn, rng)


def same(test, x, y, what):
    x, y = np.asarray(x), np.asarray(y)
    test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), what)
    test.assertTrue(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), what)
    test.assertEqual(x.tobytes(), y.tobytes(), what)


def set_fast(on: bool):
    os.environ[fe.FAST_ENCODER_ENV_VAR] = "1"
    os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = "1" if on else "0"


def encode_both(test, slow, fast, obs, legal, te):
    set_fast(False)
    a = slow.encode(copy.deepcopy(obs), copy.deepcopy(legal), te)
    set_fast(True)
    b = fast.encode(obs, legal, te)
    for name in ("vec", "ids", "valid", "feats"):
        same(test, getattr(a, name), getattr(b, name), name)
    test.assertEqual(list(a.id_to_raw.items()), list(b.id_to_raw.items()))
    test.assertEqual(a.queued, b.queued)
    return b


def array_both(test, slow, fast, obs, te):
    set_fast(False)
    x = slow.array(copy.deepcopy(obs), te)
    set_fast(True)
    y = fast.array(obs, te)
    same(test, x, y, "array")
    return y


class GatingTest(unittest.TestCase):
    def test_extras_wrapper_needs_the_opt_in(self):
        from types import SimpleNamespace

        legal = [{"type": "END_TURN"}]
        saved = os.environ.get(fe.FAST_ENCODER_EXTRA_ENV_VAR)
        try:
            for attrs in ({"POLYBOTS_EXTRA": True}, {"EXTRA_ACTIONS": ("BUILD_ROAD",)}):
                w = SimpleNamespace(_current_legal_actions=legal, **attrs)
                os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
                self.assertFalse(fe.wrapper_supported(w), attrs)  # default off
                os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = "0"
                self.assertFalse(fe.wrapper_supported(w), attrs)
                os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = "1"
                self.assertTrue(fe.wrapper_supported(w), attrs)
            self.assertTrue(fe.wrapper_supported(SimpleNamespace(_current_legal_actions=legal)))
            os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
            self.assertTrue(fe.wrapper_supported(SimpleNamespace(_current_legal_actions=legal)))  # unchanged
        finally:
            if saved is None:
                os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
            else:
                os.environ[fe.FAST_ENCODER_EXTRA_ENV_VAR] = saved


class FakeLeague:
    """The league of a coach run reduced to one snapshot opponent (what PolybotsCombatEnv reads of it)."""

    scripted = None

    def __init__(self, snapshot, seed):
        self.snapshot, self.pool, self.rng = snapshot, [snapshot.path], np.random.default_rng(seed)

    def choose(self, _wrapper):
        return self.snapshot

    def choose_seat(self):
        return int(self.rng.integers(0, 2))

    def record(self, *_a, **_k):
        pass

    def label(self, path):
        return str(path)


@unittest.skipUnless(_real_engine() is not None and RUN_JAVA,
                     "needs engine_fast (rules 124) and POLYVISION_RUN_JAVA_TESTS=1")
class CoachFastEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = dict(os.environ)
        for k in ("POLYVISION_COMBAT_LEAGUE", "POLYVISION_COMBAT_LEAGUE_SCRIPTED", "POLYVISION_PRIVILEGED_OBS"):
            os.environ.pop(k, None)
        os.environ.update(COACH_INTERFACE)
        pe.use_rule_ids(os.environ.get(pe.RULES_ENV_VAR) or None)
        cls.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20, max_legal_actions=512))
        w = cls.encoder.wrapper
        assert int(w.observation_space.shape[0]) == 22423 and int(w.ACTION_FEATURE_DIM) == 161
        assert w.POLYBOTS_EXTRA and w.EXTRA_ACTIONS and w.UNIT_STATUS
        sidecar = Path(str(SNAPSHOT) + ".action_interface.json")
        if sidecar.exists():  # the encoder is the coach checkpoints' interface
            import json

            meta = json.loads(sidecar.read_text())
            info = cls.encoder.info_metadata()
            for k in ("phase1_environment_version", "legal_action_feature_version", "action_catalog_fingerprint"):
                assert str(info[k]) == str(meta[k]), (k, info[k], meta[k])
        set_fast(True)
        cls.slow = independent_copy(cls.encoder)  # its own memo caches: nothing served across the paths
        cls.fast = cls.encoder.copy()
        cls.ef = _real_engine()
        cls.champion_seat = None
        if CHAMPION:
            from tools.kevinz_bot.champion import ChampionSeat

            cls.champion_seat = ChampionSeat()

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.saved)

    def setUp(self):
        self.start = [list(v) for v in fe.STATS.values()]

    def assert_no_fallback(self, min_features):
        ran = {k: v[0] - s[0] for (k, v), s in zip(fe.STATS.items(), self.start)}
        back = {k: v[1] - s[1] for (k, v), s in zip(fe.STATS.items(), self.start)}
        self.assertEqual(back, {k: 0 for k in back}, f"the fast path handed positions to the slow path ({ran})")
        self.assertGreaterEqual(ran["features"], min_features, ran)
        print(f"\n[coach parity] {self.id().rsplit('.', 1)[-1]}: fast parts ran {ran}, fell back {back}",
              file=sys.stderr)
        return ran

    # -- games between scripted players, both seats encoded -------------------------------------------------------

    def _play(self, seed, kinds, max_decisions=1500):
        """Yield (seat, turn, other view, turns ended) at every decision of one game; kinds[seat-1] plays a seat."""
        self.assertGreaterEqual(seed, 30000)
        game = pe.EngineGame(pe.make_batch(self.ef, 11), self.ef)
        rng = np.random.default_rng(seed)
        if "bender" in kinds:  # Xin-xi starts with Climbing, the first step to mind benders
            tribes = [pe.TRIBE_XIN_XI if k == "bender" else pe.TRIBE_BARDUR for k in kinds]
        else:
            tribes = [pe.TRIBE_BARDUR if k == "champion" else t
                      for k, t in zip(kinds, [pe.TRIBE_OUMAJI, pe.TRIBE_IMPERIUS] if seed % 2 else
                                      [pe.TRIBE_BARDUR, pe.TRIBE_XIN_XI])]
        game.reset(seed, tribes)
        if self.champion_seat is not None:
            self.champion_seat.reset(seed)
        for _ in range(max_decisions):
            if not game.playing():
                break
            mover = game.mover()
            if game.turns_ended[mover] >= 20:
                break
            turn = game.turn()
            yield mover, turn, game.other_turn(), game.turns_ended[mover]
            kind = kinds[mover - 1]
            if kind == "champion":
                index = self.champion_seat.move_game(game)
            elif kind == "rush":
                index = pe.rush_move(turn, rng)
            elif kind == "bender":
                index = bender_move(turn, rng)
            else:
                index = pe.random_move(turn, rng)
            game.play(index)

    def _games(self, seeds, kinds_of, slotted=None):
        """slotted (a Counter): legal action types that got a slot (so their feature rows were compared)."""
        from tools import arena_bot as ab

        n = 0
        for seed in seeds:
            memory = {1: {}, 2: {}}  # each seat's extra-input memory for this game
            for seat, turn, other, te in self._play(seed, kinds_of(seed)):
                tr = ab.translate(turn, te)
                pe.attach_extra(self.encoder, tr, turn, te, memory[seat])
                if tr.legal:
                    enc = encode_both(self, self.slow, self.fast, tr.obs, tr.legal, te)
                    if slotted is not None:
                        slotted.update(tr.legal[raw].get("type") for raw in enc.id_to_raw.values())
                    self.assertEqual(enc.vec.shape, (22423,))
                    self.assertEqual(enc.feats.shape, (512, 161))
                array_both(self, self.slow, self.fast, tr.obs, te)  # the own view with its extra block
                merged = ab.translate(pe.merge_views(turn, other), te, with_moves=False).obs
                priv = array_both(self, self.slow, self.fast, merged, te)  # privileged: extra block zero
                self.assertFalse(priv[7139:22022].any() or priv[22183:22423].any())
                n += 1
        return n

    def test_random_vs_random_both_seats(self):
        n = self._games(range(30800, 30800 + GAMES), lambda s: ("random", "random"))
        self.assertGreater(n, 40 * GAMES)
        self.assert_no_fallback(40 * GAMES)

    def test_random_vs_rush_both_seats(self):
        n = self._games(range(30820, 30820 + GAMES), lambda s: ("rush", "random") if s % 2 else ("random", "rush"))
        self.assertGreater(n, 40 * GAMES)
        self.assert_no_fallback(40 * GAMES)

    @unittest.skipUnless(CHAMPION, "champion games need KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_vs_random_and_rush_both_seats(self):
        n = self._games(range(30840, 30840 + GAMES),
                        lambda s: ("champion", "random") if s % 2 else ("rush", "champion"))
        self.assertGreater(n, 20 * GAMES)
        self.assert_no_fallback(20 * GAMES)

    def test_every_extra_action_family_both_seats(self):
        """Every extra action family gets slots whose feature rows are compared: mind-bender games reach HEAL_OTHERS
        and CONVERT (which the plain games never do), a few chosen plain seeds the rarer BURN_FOREST and DESTROY."""
        import collections

        slotted = collections.Counter()
        games = max(8, GAMES)
        n = self._games(range(30700, 30700 + games),
                        lambda s: ("bender", "rush") if s % 2 else ("rush", "bender"), slotted=slotted)
        # plain games whose seeds reach the rarer families: BURN_FOREST (30803, 30804), DESTROY (30805), MAKE_VETERAN
        # (30828, besides the mind-bender games)
        n += self._games((30803, 30804, 30805), lambda s: ("random", "random"), slotted=slotted)
        n += self._games((30828,), lambda s: ("random", "rush"), slotted=slotted)
        print(f"\n[coach parity] extra families with compared slots: { {f: slotted[f] for f in EXTRA_FAMILIES} }",
              file=sys.stderr)
        for family in EXTRA_FAMILIES:  # all seven, HEAL_OTHERS and CONVERT included
            self.assertGreater(slotted[family], 0, f"{family} never got a slot: {dict(slotted)}")
        self.assertGreater(n, 40 * games)
        self.assert_no_fallback(40 * games)

    def test_extra_block_is_placed(self):
        """The extra planes/scalars/legal columns are really written (not zeros everywhere)."""
        from tools import arena_bot as ab

        nz_planes = nz_scalars = nz_legal = 0
        for seat, turn, _other, te in self._play(30860, ("random", "rush"), max_decisions=300):
            tr = ab.translate(turn, te)
            pe.attach_extra(self.encoder, tr, turn, te, {})
            if not tr.legal:
                continue
            set_fast(True)
            enc = self.fast.encode(tr.obs, tr.legal, te)
            nz_planes += int(np.count_nonzero(enc.vec[7139:22022]))
            nz_scalars += int(np.count_nonzero(enc.vec[22183:22423]))
            nz_legal += int(np.count_nonzero(enc.feats[:, 51:]))
        self.assertGreater(nz_planes, 0)
        self.assertGreater(nz_scalars, 0)
        self.assertGreater(nz_legal, 0)
        self.assert_no_fallback(50)

    def test_malformed_extra_block_goes_to_the_slow_path(self):
        from pol_env.Tribes.py.polybots_extra import PBX_OBS_KEY
        from tools import arena_bot as ab

        seat, turn, _other, te = next(self._play(30870, ("random", "random")))
        tr = ab.translate(turn, te)
        pe.attach_extra(self.encoder, tr, turn, te, {})
        w = self.fast.wrapper
        set_fast(True)
        for key, cut in (("planes", 1), ("scalars", 1)):
            obs = copy.deepcopy(tr.obs)
            obs[PBX_OBS_KEY][key] = np.asarray(obs[PBX_OBS_KEY][key]).reshape(-1)[:-cut]
            self.assertIsNone(fe.obs_vector(w, obs, fe.Board(w, obs)))
            errors = []
            for on, enc in ((False, self.slow), (True, self.fast)):
                set_fast(on)
                try:
                    errors.append(("ok", enc.array(copy.deepcopy(obs), te).tobytes()))
                except Exception as exc:  # noqa: BLE001 - the same error both ways is the contract
                    errors.append((type(exc).__name__, str(exc)))
            self.assertEqual(errors[0], errors[1])
            self.assertNotEqual(errors[0][0], "ok")
        obs = copy.deepcopy(tr.obs)
        obs[PBX_OBS_KEY]["legal"] = np.asarray(obs[PBX_OBS_KEY]["legal"])[:, :-1]
        mapping = fe.legal_mapping(w, tr.legal, obs, fe.Board(w, obs))
        ids, valid = pe.legal_slot_tensors(mapping[0], int(w.action_space.n), int(w._max_legal_actions))
        self.assertIsNone(fe.legal_features(w, ids, valid, mapping[0], tr.legal, obs, fe.Board(w, obs)))
        # no extra block at all: zeros, as the slow path
        obs = copy.deepcopy(tr.obs)
        obs.pop(PBX_OBS_KEY)
        if tr.legal:
            encode_both(self, self.slow, self.fast, obs, tr.legal, te)
        set_fast(True)

    def test_off_by_default_runs_the_slow_path_only(self):
        from tools import arena_bot as ab

        seat, turn, _other, te = next(self._play(30880, ("random", "random")))
        tr = ab.translate(turn, te)
        pe.attach_extra(self.encoder, tr, turn, te, {})
        os.environ.pop(fe.FAST_ENCODER_EXTRA_ENV_VAR, None)
        try:
            before = [list(v) for v in fe.STATS.values()]
            self.slow.encode(tr.obs, tr.legal, te)
            self.slow.array(tr.obs, te)
            self.assertEqual([list(v) for v in fe.STATS.values()], before)
        finally:
            set_fast(True)

    # -- PolybotsCombatEnv end to end ----------------------------------------------------------------------------

    def _env(self, opponent, league_seed=None):
        cfg = pe.PolybotsConfig(opponent=opponent, swap_prob=0.5, learner_tribes=(pe.TRIBE_BARDUR,), max_turns=20)
        league = None
        if league_seed is not None:
            enc = independent_copy(self.encoder)
            league = FakeLeague(pe.load_snapshot(str(SNAPSHOT), enc, memo=False), league_seed)
            env = pe.PolybotsCombatEnv(encoder=enc, config=cfg, league=league, privileged_obs=True)
        else:
            env = pe.PolybotsCombatEnv(encoder=independent_copy(self.encoder), config=cfg, privileged_obs=True)
        return env

    def _lockstep(self, opponent, seeds, league=False):
        """Step a fast-path env and a slow-path env with the same seeds and actions; compare everything."""
        import torch

        n = 0
        for seed in seeds:
            self.assertGreaterEqual(seed, 30000)
            envs = {on: self._env(opponent, league_seed=seed if league else None) for on in (False, True)}
            out = {}
            for on, env in envs.items():
                set_fast(on)
                if league:
                    torch.manual_seed(seed)
                out[on] = env.reset(seed=seed, options={"map_seed": seed, "learner_seat": 1 + seed % 2})
            rng = np.random.default_rng(seed)
            while True:
                (o0, i0), (o1, i1) = ((out[on][0], out[on][-1]) for on in (False, True))
                same(self, o0, o1, "obs")
                self.assertEqual(sorted(i0), sorted(i1))
                for k in i0:
                    if isinstance(i0[k], np.ndarray):
                        same(self, i0[k], i1[k], k)
                    else:
                        self.assertEqual(i0[k], i1[k], k)
                if len(out[False]) == 5:
                    self.assertEqual(out[False][1:4], out[True][1:4])
                    if out[False][2] or out[False][3]:
                        break
                valid = np.flatnonzero(i0["legal_action_valid_mask"])
                gid = int(i0["legal_global_ids_padded"][int(rng.choice(valid))])
                for on, env in envs.items():
                    set_fast(on)
                    out[on] = env.step(gid)
                n += 1
        return n

    def test_env_lockstep_random_and_rush(self):
        n = self._lockstep("random", range(30900, 30900 + GAMES))
        n += self._lockstep("rush", range(30920, 30920 + GAMES))
        self.assertGreater(n, 20 * GAMES)
        self.assert_no_fallback(20 * GAMES)

    @unittest.skipUnless(CHAMPION, "champion games need KEVINZ_CHAMPION_WEIGHTS")
    def test_env_lockstep_champion(self):
        n = self._lockstep("champion_polybots", range(30940, 30940 + GAMES))
        self.assertGreater(n, 10 * GAMES)
        self.assert_no_fallback(10 * GAMES)

    @unittest.skipUnless(SNAPSHOT.exists(), f"no league snapshot at {SNAPSHOT}")
    def test_env_lockstep_league_snapshot(self):
        """The snapshot opponent encodes its own turns with the same (fast or slow) path."""
        n = self._lockstep("rush", range(30960, 30960 + max(2, GAMES // 2)), league=True)
        self.assertGreater(n, 50)
        self.assert_no_fallback(50)


if __name__ == "__main__":
    unittest.main()
