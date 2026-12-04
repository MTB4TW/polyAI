#!/usr/bin/env python
"""A learned belief over the hidden enemy for the sampled-world search (tools/world_sampler.py): from our own view
and our memory of earlier views (world_sampler.ViewMemory), the chance that each unexplored tile holds an enemy unit,
an enemy city, the enemy capital.

The true state is only a training label (the enemy's own view of its units and cities), recorded in games on data
seeds; the model reads our own view and memory only, so a search that samples from it stays fair.

    # record positions (start of each of our turns) with labels, and the current sampler's guesses as the baseline
    python tools/belief_model.py collect --model-path B0 --out DIR --first-seed 30000 --seeds 200 --worker 0 \
        [--sampler-baseline 4]
    python tools/belief_model.py train --data DIR... --out belief.pt
    python tools/belief_model.py evaluate --data DIR... --model belief.pt      # guess quality vs the current sampler

polybots diagnostic (not canonical).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import world_sampler as ws  # noqa: E402

BELIEF_VERSION = "belief_v1"
SIZE = 11
N = SIZE * SIZE
TERRAINS = (1, 2, 3, 4, 5, 6)
CHANNELS = 30


def _field(turn, table, row, name):
    return int(np.asarray(row)[list(turn.names[table]).index(name)])


def _cheb(a, b, size=SIZE):
    return max(abs(a % size - b % size), abs(a // size - b // size))


def features(turn, memory: "ws.ViewMemory") -> np.ndarray:
    """[CHANNELS, 11, 11] from our own view and memory only."""
    p = ws.planes(turn)
    me = _field(turn, "scalar_fields", turn.scalars, "viewer")
    now = _field(turn, "scalar_fields", turn.scalars, "turn")
    ex = p["explored"] == 1
    f = np.zeros((CHANNELS, N), np.float32)
    f[0] = ex
    for k, t in enumerate(TERRAINS):
        f[1 + k] = ex & (p["terrain"] == t)
    own, cap = p["owner"], p["capital_of"]
    f[7] = ex & (own == me)
    f[8] = ex & (own > 0) & (own != me) & (own != ws.NATURE)
    city = ex & (p["improvement"] == ws.CITY)
    f[9] = city & (own == me)
    f[10] = city & (own > 0) & (own != me)
    f[11] = city & (own <= 0)  # a village we see
    f[12] = ex & (cap == me)
    f[13] = ex & (cap > 0) & (cap != me)
    uo, uk = p["unit_owner"], p["unit_kind"]
    f[14] = ex & (uk > 0) & (uo == me)
    f[15] = ex & (uk > 0) & (uo > 0) & (uo != me) & (uo != ws.NATURE)
    for i in np.flatnonzero(ex & (own > 0) & (own != me) & (p["ruling_city"] >= 0)):
        r = int(p["ruling_city"][i])
        if 0 <= r < N and not ex[r]:
            f[16, r] = 1.0  # an enemy city we know of by its border
    f[17] = p["ruin_hint"] > 0
    for u in memory.hidden:  # enemy units that walked into the clouds, by how long ago
        age = max(0, now - u.turn)
        f[18, u.tile] += float(np.exp(-age / 2.0))
        f[19, u.tile] = max(f[19, u.tile], float(u.exact and age == 0))
    # where the spread of each remembered unit may have reached by now (the current sampler's reach)
    for u in memory.hidden:
        reach = 0 if (u.exact and now == u.turn) else 2 + 2 * max(0, now - u.turn)
        for i in range(N):
            if _cheb(i, u.tile) <= reach:
                f[20, i] += 1.0 / (1 + reach) ** 2
    own_cap = next((i for i in range(N) if cap[i] == me), None)
    xs, ys = np.arange(N) % SIZE, np.arange(N) // SIZE
    if own_cap is not None:
        f[21] = np.maximum(abs(xs - own_cap % SIZE), abs(ys - own_cap // SIZE)) / 10.0
        f[22] = (xs == (SIZE - 1 - own_cap % SIZE)) | (ys == (SIZE - 1 - own_cap // SIZE))  # mirror lines
    f[23] = xs / 10.0
    f[24] = ys / 10.0
    f[25] = now / 20.0
    f[26] = f[9].sum() / 5.0
    f[27] = f[14].sum() / 10.0
    f[28] = len(memory.hidden) / 10.0
    f[29] = float(any(_field(turn, "player_fields", r, "seat") not in (me, -1) for r in np.asarray(turn.players)))
    return f.reshape(CHANNELS, SIZE, SIZE)


def labels(mine, true, enemy: int):
    """unit [n] (enemy unit kind, 0 none), city [n], capital [n], mask [n] (tiles we have not explored)."""
    pm, pt = ws.planes(mine), ws.planes(true)
    unexplored = pm["explored"] != 1
    unit = np.where((pt["unit_kind"] > 0) & (pt["unit_owner"] == enemy), pt["unit_kind"], 0).astype(np.int16)
    city = ((pt["improvement"] == ws.CITY) & (pt["owner"] == enemy)).astype(np.int8)
    capital = (pt["capital_of"] == enemy).astype(np.int8)
    return unit, city, capital, unexplored.astype(np.int8)


# --- collection ------------------------------------------------------------------------------------------------------

class RecordSeat:
    """Our checkpoint playing (argmax or sampled), keeping a ViewMemory as the search does, and recording at the start
    of each of its turns: features, labels, and (optional) the current sampler's guesses in a few worlds."""

    def __init__(self, model_seat, snap, sampler=None, worlds=0, sample_p=0.0):
        self.model, self.snap, self.sampler, self.worlds = model_seat, snap, sampler, int(worlds)
        self.sample_p = float(sample_p)
        self.rows, self.memory, self.last, self.rng = [], ws.ViewMemory(), None, np.random.default_rng(0)
        self.counts = {}

    def reset(self, seed=0):
        self.rows, self.memory, self.last = [], ws.ViewMemory(), None
        self.rng = np.random.default_rng(int(seed) * 7919 + 17)
        self.model.reset()
        self.snap.deterministic = bool(self.rng.random() >= self.sample_p)  # per game: argmax or sampled

    def move_game(self, game) -> int:
        me = game.mover()
        turn = game.turn()
        self.memory.observe(turn)
        now = _field(turn, "scalar_fields", turn.scalars, "turn")
        if now != self.last:
            self.last = now
            unit, city, capital, mask = labels(turn, game.other_turn(), 3 - me)
            row = {"x": features(turn, self.memory), "unit": unit, "city": city, "capital": capital, "mask": mask,
                   "turn": now}
            if self.sampler is not None and self.worlds:
                view = ws.OwnView(game)
                guesses, caps = [], []
                for _ in range(self.worlds):
                    w = self.sampler.sample(view, self.memory, self.rng)
                    guesses.append(list(w.hidden_units))
                    caps.append(-1 if w.capital_seen or w.capital is None else int(w.capital))
                row["base_units"] = guesses
                row["base_capital"] = caps
            self.rows.append(row)
        index = self.model.move(turn, int(game.turns_ended[me]))
        self.memory.played(turn, index)
        return index


def collect(args):
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools import evaluate_polybots as ev
    from tools.evaluate_combat import clear_training_only_environment, environment_settings
    from tools.search_polybots import RecordingGame

    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    snap = pe.load_snapshot(str(model), encoder)
    sampler = ws.WorldSampler(ef, SIZE, rules_path) if args.sampler_baseline else None
    seat = RecordSeat(pe.PolicySeat(encoder.copy(), snap.act), snap, sampler, args.sampler_baseline, args.sample_p)
    game = RecordingGame(pe.make_batch(ef, SIZE, rules=rules_path), ef)
    games = ev.schedule(args.opponents, range(args.first_seed, args.first_seed + args.seeds), (1, 2), 1,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    args.out.mkdir(parents=True, exist_ok=True)
    opponents, rows, t0 = {}, [], time.time()
    for gi, g in enumerate(games):
        if pe.is_champion_spec(g.opponent):
            opp = opponents.setdefault(g.opponent, pe.make_kevinz_seat(g.opponent, ef, SIZE))
        elif g.opponent.startswith("snapshot:"):
            if g.opponent not in opponents:
                s = ev.make_opponent(g.opponent, encoder, g.seed)
                opponents[g.opponent] = (s, pe.PolicySeat(encoder.copy(), s.act))
            opp = opponents[g.opponent][1]
        else:
            opp = ev.make_opponent(g.opponent, encoder, g.seed)
        snap.reseed(args.worker * 1_000_003 + gi)
        res = ev.play_game(game, g, seat, opp, args.max_turns)
        for r in seat.rows:
            r.update(game=args.worker * 100_000 + gi, seed=g.seed, opponent=g.opponent, outcome=res["outcome"])
        rows += seat.rows
        if (gi + 1) % 50 == 0:
            print(f"[{gi + 1}/{len(games)}] {len(rows)} positions, {time.time() - t0:.0f}s", flush=True)
    _save(rows, args.out / f"w{args.worker:03d}.npz", args)
    encoder.wrapper.close()


def _save(rows, path, args):
    data = {k: np.stack([r[k] for r in rows]) for k in ("x", "unit", "city", "capital", "mask")}
    data.update(turn=np.array([r["turn"] for r in rows], np.int16), game=np.array([r["game"] for r in rows], np.int32),
                seed=np.array([r["seed"] for r in rows], np.int32),
                opponent=np.array([r["opponent"] for r in rows]),
                meta=np.array(json.dumps({"version": BELIEF_VERSION, "args": vars(args)}, default=str)))
    if rows and "base_units" in rows[0]:
        data["base_units"] = np.array(json.dumps([r["base_units"] for r in rows]))
        data["base_capital"] = np.array(json.dumps([r["base_capital"] for r in rows]))
    np.savez_compressed(path, **data)
    print(f"wrote {path}: {len(rows)} positions")


def load(dirs):
    parts = [np.load(f, allow_pickle=False) for d in dirs for f in sorted(glob.glob(str(Path(d) / "*.npz")))]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "unit", "city", "capital", "mask", "turn", "game")}
    if all("base_units" in p for p in parts):
        out["base_units"] = sum((json.loads(str(p["base_units"])) for p in parts), [])
        out["base_capital"] = sum((json.loads(str(p["base_capital"])) for p in parts), [])
    return out


# --- the model -------------------------------------------------------------------------------------------------------

def build_net(width=64, blocks=4):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.a, self.b = nn.Conv2d(w, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=1)
            self.act = nn.SiLU()

        def forward(self, x):
            return self.act(x + self.b(self.act(self.a(x))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(CHANNELS, width, 3, padding=1), nn.SiLU())
            self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
            self.head = nn.Conv2d(width, 3, 1)  # unit, city, capital logits

        def forward(self, x):
            return self.head(self.blocks(self.stem(x))).flatten(2)  # [B, 3, n]

    return Net()


class Belief:
    """The trained model, for the sampler: `predict(turn, memory)` -> per-tile probabilities on unexplored tiles."""

    def __init__(self, path):
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = build_net(**ck["arch"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.torch = torch
        self.cache_key, self.cache = None, None

    def predict(self, turn, memory) -> dict:
        key = (id(memory), _field(turn, "scalar_fields", turn.scalars, "turn"), np.asarray(turn.tiles).tobytes())
        if key == self.cache_key:
            return self.cache
        x = features(turn, memory)
        with self.torch.inference_mode():
            logits = self.net(self.torch.as_tensor(x[None]))[0].numpy().astype(np.float64)
        unexplored = (ws.planes(turn)["explored"] != 1)
        out = _probs(logits, unexplored)
        self.cache_key, self.cache = key, out
        return out


def load_belief(path) -> Belief:
    """The entry point world_sampler's hook (search_polybots --belief PATH) loads."""
    return Belief(path)


def _probs(logits, unexplored):
    sig = 1.0 / (1.0 + np.exp(-logits[:2]))
    cap = np.where(unexplored, logits[2], -np.inf)
    cap = np.exp(cap - cap.max()) if unexplored.any() else np.zeros_like(cap)
    cap = cap / cap.sum() if cap.sum() > 0 else cap
    return {"unit": sig[0] * unexplored, "city": sig[1] * unexplored, "capital": cap}


def train(args):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    d = load(args.data)
    games = np.unique(d["game"])
    rng = np.random.default_rng(args.seed)
    held = set(rng.choice(games, size=max(1, int(len(games) * 0.1)), replace=False).tolist())
    is_held = np.array([g in held for g in d["game"]])
    x = torch.as_tensor(d["x"])
    unit = torch.as_tensor((d["unit"] > 0).astype(np.float32))
    city = torch.as_tensor(d["city"].astype(np.float32))
    cap = torch.as_tensor(d["capital"].astype(np.float32))
    mask = torch.as_tensor(d["mask"].astype(np.float32))
    cap_hidden = (cap * mask).sum(1) > 0  # the capital is somewhere we have not explored
    tr, te = np.flatnonzero(~is_held), np.flatnonzero(is_held)
    net = build_net(args.width, args.blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    def losses(idx):
        lg = net(x[idx])
        m = mask[idx]
        lu = (F.binary_cross_entropy_with_logits(lg[:, 0], unit[idx], reduction="none") * m).sum() / m.sum()
        lc = (F.binary_cross_entropy_with_logits(lg[:, 1], city[idx], reduction="none") * m).sum() / m.sum()
        ch = cap_hidden[idx]
        if ch.any():
            cl = lg[ch, 2].masked_fill(m[ch] == 0, -1e9)
            lk = -(F.log_softmax(cl, 1) * cap[idx][ch]).sum(1).mean()
        else:
            lk = torch.zeros(())
        return lu, lc, lk

    log = []
    steps = int(args.epochs * len(tr) / args.batch_size)
    for step in range(steps):
        idx = torch.as_tensor(rng.choice(tr, size=args.batch_size))
        lu, lc, lk = losses(idx)
        loss = lu + lc + 0.3 * lk
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
            with torch.no_grad():
                vals = [sum(float(l) for l in ls) / 1 for ls in zip(*[losses(torch.as_tensor(te[i:i + 512]))
                                                                       for i in range(0, len(te), 512)])]
                n_chunks = len(range(0, len(te), 512))
                vals = [v / n_chunks for v in vals]
            log.append({"step": step + 1, "train": [float(lu), float(lc), float(lk)], "held_out": vals})
            print(json.dumps(log[-1]), flush=True)
    torch.save({"version": BELIEF_VERSION, "arch": {"width": args.width, "blocks": args.blocks},
                "state": net.state_dict(), "held_out_games": sorted(int(g) for g in held), "log": log,
                "data": [str(p) for p in args.data]}, args.out)
    print(f"wrote {args.out}")


# --- the sampler with the belief -------------------------------------------------------------------------------------

def belief_sampler_class():
    class BeliefSampler(ws.WorldSampler):
        """world_sampler.WorldSampler whose unseen enemy capital and hidden enemy units come from the belief:
        the capital is drawn from its capital distribution; every hidden enemy unit the base sampler placed is
        replaced by one Bernoulli(p_unit) draw per free unexplored tile, except units we watched stop on a tile
        this turn (kept where they are). Explored tiles are untouched (copied from our view by the base)."""

        def __init__(self, ef, size, rules=None, belief=None, parts=("units", "capital")):
            super().__init__(ef, size, rules)
            self.belief, self.parts = belief, tuple(parts)
            self._pred = None

        def _sample(self, view, memory, rng):
            turn = view.turn()
            self._pred = self.belief.predict(turn, memory)
            world = super()._sample(view, memory, rng)
            if "units" in self.parts:
                world = self._reunit(world, turn, memory, rng)
            return world

        def _sample_capital(self, p, me, known, size, rng):
            if "capital" not in self.parts or self._pred is None or self._pred["capital"].sum() <= 0:
                return ws.WorldSampler._sample_capital(p, me, known, size, rng)
            c = self._pred["capital"]
            return int(rng.choice(len(c), p=c / c.sum()))

        def _reunit(self, world, turn, memory, rng):
            cp = json.loads(world.checkpoint)
            st = cp["game"]["state"]
            tiles, graph = st["board"]["tiles"], st["unit_graph"]
            units, effects = graph["units"], graph["effect_lists"]
            p = ws.planes(turn)
            me = _field(turn, "scalar_fields", turn.scalars, "viewer")
            enemy = 3 - me
            now = _field(turn, "scalar_fields", turn.scalars, "turn")
            explored = p["explored"] == 1
            keep_tiles = {u.tile for u in memory.hidden if u.exact and u.turn == now}
            drop = {int(tiles[t]["unit"]) for t in world.hidden_units
                    if tiles[t]["unit"] is not None and t not in keep_tiles}
            # rebuild the unit list without the dropped units (indices are list positions; ids are position + 1)
            remap, new_units, new_effects = {}, [], []
            for k, u in enumerate(units):
                if k in drop:
                    continue
                remap[k] = len(new_units)
                new_units.append(u)
            for k, u in enumerate(new_units):
                u["id"] = k + 1
                if u.get("passenger") is not None:
                    u["passenger"] = remap[int(u["passenger"])]
                new_effects.append(effects[int(u["effects"])])
                u["effects"] = k
            for t in tiles:
                if t["unit"] is not None:
                    t["unit"] = remap.get(int(t["unit"]))
            size = self.size
            enemy_cities = [i for i, t in enumerate(tiles)
                            if t["improvement"] is not None and int(t["improvement"]["kind"]) == ws.CITY
                            and int(t["owner"]) == enemy]
            kinds = sorted(memory.kinds_seen) or [ws.WARRIOR]
            weights = np.array([memory.kinds_seen.get(k, 1) for k in kinds], dtype=float)
            hidden = list(memory.hidden)
            placed = [t for t in world.hidden_units if t in keep_tiles]
            pu = self._pred["unit"]
            for i in np.flatnonzero(rng.random(len(pu)) < pu):
                i = int(i)
                t = tiles[i]
                if explored[i] or t["unit"] is not None or int(t["terrain"]) not in (ws.FIELD, ws.FOREST):
                    continue
                near = [u for u in hidden if _cheb(u.tile, i, size) <= 2 + 2 * max(0, now - u.turn)]
                if near:
                    u = min(near, key=lambda u: _cheb(u.tile, i, size))
                    hidden.remove(u)
                    kind, health, vet, kills = u.kind, 10 * max(u.health, 1), u.veteran, u.kills
                else:
                    kind = int(rng.choice(kinds, p=weights / weights.sum()))
                    health, vet, kills = ws._max_health(kind), 0, 0
                home = min(enemy_cities, key=lambda c: _cheb(c, i, size)) if enemy_cities else None
                xy = ws._xy(i, size)
                new_units.append({"id": len(new_units) + 1, "leader": 0, "follower": 0, "owner": enemy,
                                  "kind": int(kind), "previous_turn_end_coordinates": xy, "coordinates": xy,
                                  "home": ws._xy(home, size) if home is not None else {"x": -1, "y": -1},
                                  "passenger": None, "health": int(health), "promotion_level": int(bool(vet)),
                                  "xp": int(kills), "moved": False, "attacked": False, "direction": 0,
                                  "flipped": False, "created_turn": 0, "effects": len(new_effects),
                                  "is_temporary_explorer": False, "birth_climate": 0, "birth_climate_skin": 0})
                new_effects.append([])
                t["unit"] = len(new_units) - 1
                placed.append(i)
            graph["units"], graph["effect_lists"] = new_units, new_effects
            st["current_unit_id"] = len(new_units) + 1
            world.checkpoint = json.dumps(cp)
            world.hidden_units = placed
            return world

    return BeliefSampler


# --- evaluation: guess quality, as tools/search_polybots.WorldDiagnostics counts it -----------------------------------

def _quality(true_units, guesses, size=SIZE):
    """(true hidden, true with a guess within 1, guesses, guesses with a true unit within 1)."""
    near_t = sum(any(_cheb(h, g, size) <= 1 for g in guesses) for h in true_units)
    near_g = sum(any(_cheb(h, g, size) <= 1 for h in true_units) for g in guesses)
    return len(true_units), near_t, len(guesses), near_g


def evaluate(args):
    import torch

    d = load(args.data)
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    held = set(ck["held_out_games"]) if not args.all else set(np.unique(d["game"]).tolist())
    idx = np.flatnonzero([g in held for g in d["game"]])
    net = build_net(**ck["arch"])
    net.load_state_dict(ck["state"])
    net.eval()
    rng = np.random.default_rng(args.seed)
    acc = {k: np.zeros(4) for k in ("belief", "baseline")}
    capk = {k: [0, 0, 0] for k in ("belief", "baseline", "belief_argmax")}  # guesses, exact, near
    nll = {"unit": 0.0, "n": 0}
    has_base = "base_units" in d
    for i0 in range(0, len(idx), 256):
        chunk = idx[i0:i0 + 256]
        with torch.no_grad():
            lg = net(torch.as_tensor(d["x"][chunk])).numpy().astype(np.float64)
        for j, i in enumerate(chunk):
            m = d["mask"][i] == 1
            pr = _probs(lg[j], m)
            true_units = [int(t) for t in np.flatnonzero((d["unit"][i] > 0) & m)]
            true_cap = np.flatnonzero(d["capital"][i] == 1)
            cap_hidden = len(true_cap) and m[int(true_cap[0])]
            for w in range(args.worlds):
                guess = [int(t) for t in np.flatnonzero(rng.random(N) < pr["unit"])]
                acc["belief"] += _quality(true_units, guess)
                if cap_hidden and pr["capital"].sum() > 0:
                    c = int(rng.choice(N, p=pr["capital"]))
                    capk["belief"][0] += 1
                    capk["belief"][1] += int(c == int(true_cap[0]))
                    capk["belief"][2] += int(_cheb(c, int(true_cap[0])) <= 1)
                if has_base and w < len(d["base_units"][i]):
                    acc["baseline"] += _quality(true_units, [int(t) for t in d["base_units"][i][w]])
                    bc = d["base_capital"][i][w]
                    if cap_hidden and bc >= 0:
                        capk["baseline"][0] += 1
                        capk["baseline"][1] += int(bc == int(true_cap[0]))
                        capk["baseline"][2] += int(_cheb(bc, int(true_cap[0])) <= 1)
            if cap_hidden and pr["capital"].sum() > 0:
                c = int(np.argmax(pr["capital"]))
                capk["belief_argmax"][0] += 1
                capk["belief_argmax"][1] += int(c == int(true_cap[0]))
                capk["belief_argmax"][2] += int(_cheb(c, int(true_cap[0])) <= 1)
    out = {"label": "polybots diagnostic (not canonical)", "positions": int(len(idx)), "worlds_per_position": args.worlds}
    for k, (nt, ntn, ng, ngn) in acc.items():
        if ng or nt:
            out[k] = {"true_hidden": int(nt), "recall_within1": round(ntn / max(nt, 1), 3), "guesses": int(ng),
                      "precision_within1": round(ngn / max(ng, 1), 3), "guesses_per_true": round(ng / max(nt, 1), 3)}
    for k, (n, e, nr) in capk.items():
        if n:
            out[f"capital_{k}"] = {"guesses": n, "exact": round(e / n, 3), "within1": round(nr / n, 3)}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model-path", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--opponents", nargs="+", default=["champion_polybots", "champion_polybots:sample", "rush"])
    c.add_argument("--first-seed", type=int, default=30000)
    c.add_argument("--seeds", type=int, default=100)
    c.add_argument("--worker", type=int, default=0)
    c.add_argument("--learner-tribe", default="oumaji")
    c.add_argument("--max-turns", type=int, default=20)
    c.add_argument("--sample-p", type=float, default=0.5, help="share of games our checkpoint samples its moves")
    c.add_argument("--sampler-baseline", type=int, default=0, help="worlds of the current sampler per position")
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=float, default=10)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--width", type=int, default=64)
    t.add_argument("--blocks", type=int, default=4)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--seed", type=int, default=1)
    e = sub.add_parser("evaluate")
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--worlds", type=int, default=4)
    e.add_argument("--all", action="store_true", help="every position (data the model was not trained on)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None)
    args = p.parse_args(argv)
    {"collect": collect, "train": train, "evaluate": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
