#!/usr/bin/env python
"""Health-aware scores for f3 (mission phase 4, track H2), around tools/search_champion_candidates.py.

f3 scores each sampled world after the reply with (fog critic + champion value) / 2. The fog critic sees B0's
observation, which has no unit health. Three arms, each alone or combined:

    --champion-weight W   score = (1 - W) x fog + W x champion (f3: 0.5; at 0.5 the exact f3 arithmetic is kept)
    --hp-material L       + L x (sum over visible units of cost x HP fraction, ours minus theirs), in stars,
                          from our own view of the world (tools/health_critic.hp_material)
    --health-critic PATH  the fog half from fog critic v2 (tools/health_critic.py: v1 + health branch) instead

Every other flag is search_champion_candidates' / search_polybots' (needs --worlds, --fog-critic,
--champion-value mix). With none of the three flags the games are f3's, bit for bit.

polybots diagnostic (not canonical). All three read only our own view of the sampled world: as fair as f3.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from tools import search_champion_candidates as scc  # noqa: E402
from tools import search_polybots as sp  # noqa: E402


def make_wrapper(champion_weight: float, hp_lambda: float, health_critic):
    original = scc.make_class
    base_search = sp.TurnSearchSeat  # the unpatched search: its _score_many is the v1 fog critic

    def make_class(*a, **kw):
        cls = original(*a, **kw)

        class HealthScore(cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self.value_mode != "mix":
                    raise SystemExit("search_health needs --champion-value mix")
                self.health_critic = None
                if health_critic:
                    from tools.health_critic import load_health_critic

                    self.health_critic = load_health_critic(health_critic,
                                                            int(np.prod(self.encoder.observation_space.shape)))
                self.counts.update({"hp_material_x10_sum": 0, "hp_material_n": 0})

            def _our_view(self, f):
                return f.turn() if self._me is None or f.mover() == self._me else f.other_turn()

            def _fog_values(self, forks):
                if self.health_critic is None:
                    return base_search._score_many(self, forks)
                from tools.health_critic import health_features

                t0 = time.perf_counter()
                torch = self._torch
                ab = sp.pe.ab
                vecs = []
                for f in forks:
                    me = f.mover()
                    turn = f.turn()
                    obs = self.encoder.array(ab.translate(turn, f.turns_ended[me], with_moves=False).obs,
                                             f.turns_ended[me])
                    vecs.append(np.concatenate([np.asarray(obs, np.float32), health_features(turn)]))
                with torch.inference_mode():
                    v = self.health_critic(torch.as_tensor(np.stack(vecs), dtype=torch.float32))[:, 0]
                self.timing["score"] += time.perf_counter() - t0
                return [float(x) for x in v]

            def _score_many(self, forks):
                if not forks:
                    return super()._score_many(forks)
                t0 = time.perf_counter()
                champ = self._champion_values(forks)
                self.timing["score"] += time.perf_counter() - t0
                fog = self._fog_values(forks)
                if champion_weight == 0.5:
                    out = [(a + b) / 2 for a, b in zip(fog, champ)]  # f3's arithmetic, bit for bit
                else:
                    out = [(1.0 - champion_weight) * a + champion_weight * b for a, b in zip(fog, champ)]
                if hp_lambda:
                    mats = [hp_material_of(self._our_view(f)) for f in forks]
                    self.counts["hp_material_x10_sum"] += int(round(10 * sum(mats)))
                    self.counts["hp_material_n"] += len(mats)
                    out = [x + hp_lambda * m for x, m in zip(out, mats)]
                return out

        return HealthScore

    return make_class


def hp_material_of(turn):
    from tools.health_critic import hp_material

    return hp_material(turn)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def pop(flag, default, cast=str):
        if flag not in argv:
            return default
        i = argv.index(flag)
        value = cast(argv[i + 1])
        del argv[i:i + 2]
        return value

    w = pop("--champion-weight", 0.5, float)
    lam = pop("--hp-material", 0.0, float)
    hc = pop("--health-critic", None)
    if w != 0.5 or lam or hc:
        scc.make_class = make_wrapper(w, lam, hc)
        label = sp.search_label
        extra = ([f"champion-value weight {w}"] if w != 0.5 else []) + (
            [f"+ {lam} x HP-weighted material (cost x HP fraction, ours - theirs, visible units)"] if lam else []) + (
            [f"fog half from health critic v2 {hc}"] if hc else [])

        def search_label(args):
            return "; ".join([label(args)] + extra)

        sp.search_label = search_label
    scc.main(argv)


if __name__ == "__main__":
    main()
