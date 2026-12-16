"""Fakes for polybots-engine tests that need no rule data, no engine build and no JVM.

`FakeEngine` has engine_fast's constants (copied from polybots-engine: src/view.rs TILE_PLANES, batch/src/lib.rs
KINDS and MOVE_FIELDS, batch/src/outputs.rs) and `FakeBatch` the call shapes of `engine_fast.Batch` for one tiny,
scripted two-seat game on an 11x11 board:
- seat 1's capital at (2, 2), seat 2's at (8, 8), a village nobody owns at (5, 2), a warrior beside each capital;
- each player sees the columns x <= 6 (seat 1) or x >= 4 (seat 2), so the middle is seen by both;
- legal moves: EndTurn; the warrior's Move one tile toward the enemy (once per turn); a Train of a warrior in the
  capital (2 stars, once per turn); a Capture of the village when the warrior stands on it; and for seat
  `capture_seat` from turn `capture_turn` on, its warrior starts its turn on the enemy capital and may capture it
  (the game then ends, the capturer wins). Each seat also sees the tiles around its own units.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

TILE_PLANES = ["explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
               "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
               "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
               "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
               "city_parks", "city_super_units"]
KINDS = {"Build": 1, "Attack": 2, "Recover": 3, "HealOthers": 4, "Train": 5, "Move": 6, "Capture": 7,
         "Research": 8, "Destroy": 9, "Disband": 10, "CityReward": 11, "Promote": 13, "ExamineRuins": 14,
         "EndTurn": 15, "Upgrade": 16, "EndMatch": 22, "Decompose": 26, "PeaceTreaty": 27,
         "PeaceRequestResponse": 28, "BreakPeace": 29, "EstablishEmbassy": 30, "Resign": 35, "Disembark": 36,
         "FreezeArea": 17, "BreakIce": 18, "Explode": 24, "Boost": 25, "Swarm": 38, "ClearTileEffect": 39}

FakeEngine = SimpleNamespace(
    TILE_PLANES=TILE_PLANES, SCALAR_FIELDS=["viewer", "turn", "stars"], PLAYER_FIELDS=["seat", "tribe", "relation", "score"],
    MOVE_FIELDS=["kind", "source", "target", "option", "opponent", "price"],
    PREVIEW_FIELDS=["present", "damage_dealt", "damage_taken", "flags"], KINDS=KINDS, SKIP=-1, RULES=124)

N = 11
CAPITALS = {1: (2, 2), 2: (8, 8)}
VILLAGE = (5, 2)
WARRIOR = 2


def tile(x, y):
    return y * N + x


class FakeBatch:
    def __init__(self, games=1, size=N, capture_seat=1, capture_turn=2, refuse=False, village_capture=False):
        assert size == N
        self.size, self.games = size, games
        self.capture_seat, self.capture_turn, self.refuse = capture_seat, capture_turn, refuse
        self.village_capture = village_capture
        self._status = np.zeros(games, dtype=np.uint8)
        self._winner = np.zeros(games, dtype=np.int32)
        self.resets = []

    def __len__(self):
        return self.games

    # -- engine_fast.Batch calls --------------------------------------------------------------------------

    def reset(self, slots, seeds, tribes, map=2, mode=4, action_limit=1000):
        self.resets.append({"seeds": list(seeds), "tribes": list(tribes), "map": map, "mode": mode})
        self.tribes = list(tribes)
        self.mover, self.turn_no, self.stars = 1, 0, {1: 5, 2: 5}
        self.units = {1: {"xy": (3, 3), "moved": False}, 2: {"xy": (7, 7), "moved": False}}
        self.extra_units = []  # trained warriors: (seat, (x, y))
        self.trained = False
        self.village_owner = 0
        self.scores = {1: 1000, 2: 900}
        self.played = []
        self._status[:] = 4 if self.refuse else 1
        self._winner[:] = 0
        self._maybe_storm(1)

    def _maybe_storm(self, seat):
        if seat == self.capture_seat and self.turn_no >= self.capture_turn:
            self.units[seat]["xy"] = CAPITALS[3 - seat]

    def status(self):
        return self._status.copy()

    def winner(self):
        return self._winner.copy()

    def reason(self, slot):
        return "tribe outside scope" if self.refuse else ""

    def _moves_for(self, seat):
        if self._status[0] != 1:
            return np.zeros((0, 6), dtype=np.int32)
        rows = [[KINDS["EndTurn"], -1, -1, -1, -1, -1]]
        u = self.units[seat]
        ex, ey = CAPITALS[3 - seat]
        x, y = u["xy"]
        if not u["moved"] and (x, y) != (ex, ey):
            nx, ny = x + (1 if ex > x else -1 if ex < x else 0), y + (1 if ey > y else -1 if ey < y else 0)
            if seat == 1 and self.village_capture and self.village_owner == 0:
                nx, ny = VILLAGE  # walk onto the village
            rows.append([KINDS["Move"], tile(x, y), tile(nx, ny), -1, -1, -1])
        if self.village_capture and (x, y) == VILLAGE and self.village_owner == 0:
            rows.append([KINDS["Capture"], tile(x, y), tile(x, y), -1, -1, -1])
        cx, cy = CAPITALS[seat]
        if not self.trained and self.stars[seat] >= 2:
            rows.append([KINDS["Train"], tile(cx, cy), -1, WARRIOR, -1, 2])
        if seat == self.capture_seat and (x, y) == (ex, ey):
            rows.append([KINDS["Capture"], tile(x, y), tile(ex, ey), -1, -1, -1])
        return np.asarray(sorted(rows), dtype=np.int32)

    def moves(self):
        m = self._moves_for(self.mover)
        return np.array([0, len(m)] + [len(m)] * (self.games - 1), dtype=np.int64), m

    def previews(self):
        return np.zeros((len(self._moves_for(self.mover)), 4), dtype=np.int16)

    def _view(self, viewer):
        planes = {name: np.full((N, N), -1, dtype=np.int16) for name in TILE_PLANES}  # [y][x]
        seen = np.zeros((N, N), dtype=bool)
        if viewer == 1:
            seen[:, :7] = True
        else:
            seen[:, 4:] = True
        for ux, uy in [self.units[viewer]["xy"]] + [xy for s, xy in self.extra_units if s == viewer]:
            seen[max(0, uy - 1):uy + 2, max(0, ux - 1):ux + 2] = True
        for name in ("explored", "improvement", "improvement_level", "owner", "capital_of", "road", "unit_kind",
                     "unit_owner", "resource", "unit_veteran", "unit_kills", "unit_health"):
            planes[name][seen] = 0
        planes["explored"][seen] = 1
        planes["terrain"][seen] = 3

        def put(name, x, y, v):
            if seen[y, x]:
                planes[name][y, x] = v

        for seat, (cx, cy) in CAPITALS.items():
            put("improvement", cx, cy, 1)
            put("improvement_level", cx, cy, 1)
            put("capital_of", cx, cy, seat)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    put("owner", cx + dx, cy + dy, seat)
                    put("ruling_city", cx + dx, cy + dy, tile(cx, cy))
            if seat == viewer:
                planes["city_population"][cy, cx] = 0
                planes["city_wall"][cy, cx] = 0
        put("improvement", VILLAGE[0], VILLAGE[1], 1)
        if self.village_owner:
            put("owner", VILLAGE[0], VILLAGE[1], self.village_owner)
            put("ruling_city", VILLAGE[0], VILLAGE[1], tile(*VILLAGE))
            put("improvement_level", VILLAGE[0], VILLAGE[1], 1)
        units = [(s, self.units[s]["xy"], self.units[s]["moved"]) for s in (1, 2)] + [
            (s, xy, True) for s, xy in self.extra_units]
        for seat, (x, y), moved in units:
            put("unit_kind", x, y, WARRIOR)
            put("unit_owner", x, y, seat)
            put("unit_health", x, y, 10)
            if seat == viewer:
                planes["unit_home"][y, x] = tile(*CAPITALS[seat])
                planes["unit_moved"][y, x] = int(moved)
                planes["unit_attacked"][y, x] = 0
        tiles = np.stack([planes[name].reshape(-1) for name in TILE_PLANES])
        scalars = np.array([viewer, self.turn_no, self.stars[viewer]], dtype=np.int32)
        players = np.full((4, 4), -1, dtype=np.int64)
        players[0] = [viewer, self.tribes[viewer - 1], 0, self.scores[viewer]]
        other = 3 - viewer
        players[1] = [other, self.tribes[other - 1], 0, self.scores[other]]
        tech = np.full(64, -1, dtype=np.int16)
        return tiles, scalars, players, tech

    def _stack(self, viewer):
        t, s, p, h = self._view(viewer)
        return t[None], s[None], p[None], h[None]

    def views(self):
        return self._stack(self.mover)

    def other_views(self):
        return self._stack(3 - self.mover)

    def step(self, choice):
        idx = int(choice[0])
        applied = np.zeros(self.games, dtype=np.uint8)
        if idx < 0:
            return applied
        moves = self._moves_for(self.mover)
        if self._status[0] != 1 or idx >= len(moves):
            applied[0] = 2
            return applied
        kind, src, dst = int(moves[idx][0]), int(moves[idx][1]), int(moves[idx][2])
        self.played.append((self.mover, kind, src, dst))
        u = self.units[self.mover]
        if kind == KINDS["EndTurn"]:
            self.mover = 3 - self.mover
            if self.mover == 1:
                self.turn_no += 1
            self.units[self.mover]["moved"] = False
            self.trained = False
            self.stars[self.mover] += 2
            self._maybe_storm(self.mover)
        elif kind == KINDS["Move"]:
            u["xy"], u["moved"] = (dst % N, dst // N), True
        elif kind == KINDS["Train"]:
            self.stars[self.mover] -= 2
            self.trained = True
            cx, cy = CAPITALS[self.mover]
            self.extra_units.append((self.mover, (cx, cy)))
        elif kind == KINDS["Capture"] and (dst % N, dst // N) == VILLAGE:
            self.village_owner = self.mover
            self.scores[self.mover] += 100
        elif kind == KINDS["Capture"]:
            self._status[0] = 2
            self._winner[0] = self.mover
        applied[0] = 1
        return applied


class FakeEncoder:
    """Stands in for WrapperEncoder: gid = raw index + 1; a small vector of counts; `queue_villages` makes it hold
    back village captures as the wrapper does with fewer than 2 cities."""

    def __init__(self, max_legal=16, queue_villages=False):
        import gymnasium as gym

        self.max_legal, self.queue_villages = max_legal, queue_villages
        self.observation_space = gym.spaces.Box(-1e9, 1e9, shape=(6,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(1000)
        self.calls = []

    def _vec(self, obs, turns):
        mine = [u for u in obs["unit"].values() if u["tribeId"] == 0]
        cities = [c for c in obs["city"].values() if c["tribeID"] == 0]
        theirs = [u for u in obs["unit"].values() if u["tribeId"] == 1]
        return np.array([turns, len(mine), len(cities), obs["tribes"]["0"]["star"], len(theirs), len(obs["city"])],
                        dtype=np.float32)

    def encode(self, obs, legal, turns_ended):
        from pol_env.Tribes.py.polybots_env import Encoded

        self.calls.append((len(legal), turns_ended))
        queued = set()
        rows = list(range(len(legal)))
        if self.queue_villages:
            villages = [i for i, a in enumerate(legal) if a["type"] == "CAPTURE" and a.get("capture_type") == "VILLAGE"]
            queued = {int(legal[i]["unit_id"]) for i in villages}
            rows = [i for i in rows if i not in villages]
        ids = np.zeros(self.max_legal, dtype=np.int64)
        valid = np.zeros(self.max_legal, dtype=bool)
        for slot, raw in enumerate(rows[: self.max_legal]):
            ids[slot], valid[slot] = raw + 1, True
        feats = np.zeros((self.max_legal, 4), dtype=np.float32)
        return Encoded(self._vec(obs, turns_ended), ids, valid, feats, {raw + 1: raw for raw in rows}, queued)

    def array(self, obs, turns_ended):
        return self._vec(obs, turns_ended)

    def copy(self):
        return FakeEncoder(self.max_legal, self.queue_villages)

    def info_metadata(self):
        return {"catalog_version": "fake", "canonicalizer_version": "fake", "phase1_opening_version": "fake",
                "phase1_environment_version": "combat_v5_scaled_scalars_horizon_20+polybots_r124_v1",
                "map_width": N, "map_height": N, "observation_dim": 6, "global_action_space_n": 1000,
                "action_space_n": 1000, "max_legal_actions": self.max_legal, "legal_action_feature_dim": 4}


def legal_slots(info):
    ids = np.asarray(info["legal_global_ids_padded"])
    valid = np.asarray(info["legal_action_valid_mask"], dtype=bool)
    return [int(g) for g in ids[valid]]


# Module-level engine_fast interface, so POLYVISION_POLYBOTS_ENGINE_MODULE=tools.tests.polybots_fakes runs the trainer
# on the fake game (a smoke test of ppo.py's polybots path without rule data). Never a result.
FAKE_ENGINE = True
SCALAR_FIELDS = FakeEngine.SCALAR_FIELDS
PLAYER_FIELDS = FakeEngine.PLAYER_FIELDS
MOVE_FIELDS = FakeEngine.MOVE_FIELDS
PREVIEW_FIELDS = FakeEngine.PREVIEW_FIELDS
SKIP = -1
RULES = 124


def Batch(games=1, size=N, workers=1, backend="cpu", outputs=(), rules=None):  # noqa: N802 (engine_fast's name)
    return FakeBatch(games=games, size=size)
