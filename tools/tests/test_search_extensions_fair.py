"""f2's search (tools/search_champion_candidates.py ChampionCandidateSearch with --worlds, lockstep champion replies,
--champion-value mix, --terminal critic) never reads the real game's hidden state: the opponent's view, the other
seat's views in the batch, or an export of the true state. The fairness audit's gap (mission/fairness-audit.md).

The policy and the fog critic are stubs (random); the champion (reply model and value head) is the real port, so the
test needs kevinz917's weights (KEVINZ_BOT_SRC or KEVINZ_CHAMPION_WEIGHTS) and the patched engine; skipped without.
"""

import math
import unittest

import numpy as np

from tools.tests.test_world_search import HAVE_PATCHED_ENGINE, _RandomSeat, _Snap, random_index

if HAVE_PATCHED_ENGINE:
    from pol_env.Tribes.py import polybots_env as pe
    from tools import search_champion_candidates as scc
    from tools import search_polybots as sp

try:
    from tools.kevinz_bot import champion as _ch

    HAVE_WEIGHTS = _ch.weights_path().exists()
except Exception:  # pragma: no cover
    HAVE_WEIGHTS = False


class _Reads:
    """Counts (and refuses) every read of the real game's hidden state."""

    def __init__(self):
        self.n = 0

    def refuse(self, what):
        def f(*_a, **_k):
            self.n += 1
            raise AssertionError(f"the search read {what} of the real game")
        return f


class _GuardedBatch:
    """The real game's batch with every hidden-state output refused: the other seat's views and the state export."""

    def __init__(self, batch, reads):
        self._batch = batch
        self.other_views = reads.refuse("the other seat's views")
        self.export_state = reads.refuse("an export of the true state")

    def __getattr__(self, name):
        return getattr(self._batch, name)

    def __len__(self):
        return len(self._batch)


class _StubPolicyBase(sp.TurnSearchSeat if HAVE_PATCHED_ENGINE else object):
    """TurnSearchSeat with a random candidate policy and a random stand-in for the fog critic's scores."""

    def _candidate_seat(self, k):
        return _RandomSeat(self.world_rng)

    def _score_many(self, forks):
        return [float(self.world_rng.normal(50.0, 10.0)) for _ in forks]

    def _score(self, fork):
        return self._score_many([fork])[0]


@unittest.skipUnless(HAVE_PATCHED_ENGINE and HAVE_WEIGHTS,
                     "needs engine_fast with Batch.import_state and kevinz917's champion weights")
class ChampionCandidateSearchFairness(unittest.TestCase):
    def _search(self, ef, macro=0):
        orig_base, orig_reward = sp.TurnSearchSeat, pe.CombatReward
        sp.TurnSearchSeat = _StubPolicyBase  # make_class subclasses whatever TurnSearchSeat is now
        pe.CombatReward = lambda *a, **k: None  # the stub scores do not use the reward host
        try:
            made = scc.make_class(champion_k=0, value_mode="mix", macro=macro)

            class cls(made):  # our policy's macro seats as random seats too (the stub has no encoder)
                def _argmax_seat(self):
                    return _RandomSeat(self.world_rng)

                def _hot_seat(self):
                    return _RandomSeat(self.world_rng)

            seat = cls(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4 + macro, reply=True,
                       max_turns=5, fog_critic=object(), reply_model="champion", worlds=2, terminal="critic",
                       terminal_values=(100.0, -30.0), replay_missing="stop", replan_on="decisions")
        finally:
            sp.TurnSearchSeat, pe.CombatReward = orig_base, orig_reward
        return seat

    def test_f2_search_never_reads_the_true_game(self):
        self._check(macro=0)

    def test_macro_candidates_never_read_the_true_game(self):
        # research/spend openings, capital strikes, champion turns and a hotter policy (here random), as phase 3 #2
        seat = self._check(macro=6)
        self.assertGreater(seat.counts["macro_candidates"], 0)

    def _check(self, macro):
        ef = pe.import_engine()
        seat = self._search(ef, macro)
        self.assertTrue(seat.lockstep, "f2 finishes the forks in lockstep with the batched champion reply")
        reads = _Reads()
        seat._fork = reads.refuse("a fork of the true state")
        game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
        game.other_turn = reads.refuse("the opponent's view")
        game.batch = _GuardedBatch(game.batch, reads)
        opponent = np.random.default_rng(1)
        champion_scores = []
        orig_values = seat._champion_values
        seat._champion_values = lambda forks: champion_scores.extend(orig_values(forks)) or champion_scores[-len(forks):]
        for g_seed, learner in ((2, 1), (4, 2)):
            game.reset(g_seed, [10, 4] if learner == 1 else [4, 10])
            seat.reset(g_seed)
            while game.playing() and game.turns_ended[game.mover()] < 5:
                if game.mover() == learner:
                    index = seat.move_game(game)
                else:
                    index = random_index(game.turn(), opponent)
                game.play(index)
        self.assertEqual(reads.n, 0, "reads of the real game's hidden state")
        c = seat.counts
        self.assertGreater(c["plans"], 4)
        self.assertGreater(c["replied"], 0, "the champion replied in the worlds")
        self.assertEqual(c["world_view_mismatch"], 0)
        self.assertEqual(c["world_refused"], 0)
        self.assertTrue(champion_scores, "the champion's value scored worlds")
        self.assertTrue(all(-30.0 <= v <= 100.0 for v in champion_scores), "mapped onto [loss, win]")
        self.assertTrue(math.isfinite(sum(c.values())))
        return seat


if __name__ == "__main__":
    unittest.main()
