#!/usr/bin/env python3
"""A critic of our own (fogged) view for tools/search_polybots.py, distilled from the checkpoint's privileged critic.

The oracle search scores a position by phi(state) + V_privileged(state), which reads the whole board and the
opponent's own view. This critic learns that same number from what we can see: its input is the observation the
policy gets (our view, encoded by the wrapper), its target phi + V_privileged on the true state. The best such
predictor is the expected value of the target given our view, so the search can use it without hidden information.

    collect: play the checkpoint (argmax in even games, sampled in odd ones) against the given opponents on
             polybots-engine, record (our observation, target) at every turn start and a share of other decisions
    fit:     warm-start from the privileged critic (same network, different input), regress the targets, hold out
             whole games, save X.cleanrl_model.fog_critic.pt

    python tools/fog_critic.py collect --model-path X.cleanrl_model --out data/fog --seeds 1-100 \\
        --opponents champion_polybots champion_polybots:sample rush
    python tools/fog_critic.py fit --model-path X.cleanrl_model --data data/fog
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
sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import evaluate_polybots as ev  # noqa: E402
from tools import search_polybots as sp  # noqa: E402

ab = pe.ab


def fog_critic_path(model_path) -> str:
    return f"{model_path}.fog_critic.pt"


def setup(model_path: Path):
    """The engine, encoder, policy snapshot and privileged critic of a checkpoint (as search_polybots.main)."""
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    meta = read_checkpoint_metadata(str(model_path))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=max_turns, max_legal_actions=max_legal,
                                                        meta=meta))
    snap = pe.load_snapshot(str(model_path), encoder)
    obs_dim = int(np.prod(encoder.observation_space.shape))
    critic = sp.load_critic(model_path, obs_dim)
    return ef, rules_path, encoder, snap, critic, max_turns, obs_dim


class RecordingSeat:
    """Our checkpoint on one seat (through `move_game`), recording (our observation, phi + V_privileged)."""

    def __init__(self, snap, encoder, critic, horizon, every: int, rng):
        import torch

        self.snap, self.encoder, self.critic = snap, encoder, critic
        self.reward = pe.CombatReward(pe.load_combat_reward_weights(), horizon)
        self.every, self.rng, self._torch = int(every), rng, torch
        self.seat = None
        self.rows = []  # (obs float16, target, turns_ended, phi)
        self.counts = {"recorded": 0}
        self._last_turns = None

    def reset(self, seed=0):
        self.snap.reseed(int(seed))
        self.snap.deterministic = (int(seed) // 2) % 2 == 0  # argmax in half the games, sampled in the others
        self.seat = pe.PolicySeat(self.encoder.copy(), self.snap.act)
        self._last_turns = None

    def move_game(self, game) -> int:
        me = game.mover()
        te = int(game.turns_ended[me])
        turn = game.turn()
        turn_start = self._last_turns != te
        self._last_turns = te
        if turn_start or self.rng.random() < 1.0 / self.every:
            self._record(game, turn, me, te)
        return self.seat.move(turn, te)

    def _record(self, game, turn, me, te):
        torch = self._torch
        ot = game.other_turn()
        state = pe.combat_state_from_views(turn, ot, game.kills, unit_id=game.unit_id)
        h = self.reward.host
        h._turn_count = te
        phi = float(sum(h._combat_phi_terms(state).values()))
        full = self.encoder.array(ab.translate(pe.merge_views(turn, ot), te, with_moves=False).obs, te)
        fog = self.encoder.array(ab.translate(turn, te, with_moves=False).obs, te)
        with torch.inference_mode():
            v = float(self.critic(torch.as_tensor(full, dtype=torch.float32).reshape(1, -1))[0, 0])
        from tools.health_critic import health_features  # v2 inputs (H2): unit health of our own view

        self.rows.append((np.asarray(fog, dtype=np.float16), phi + v, te, phi,
                          np.asarray(health_features(turn), dtype=np.float16)))
        self.counts["recorded"] += 1


MC_WIN, MC_OTHER = 90.0, -25.0  # the critic's own scale: last turn of won games ~80, of lost or timed-out ones ~-23


# B0's training reward (cluster/cloud/train.sh recipe; mission/audit.md): outcome, early win, potential paid out at the
# end with terminal_potential, a per-turn penalty, gamma 0.99 per turn. Per-step events are not stored, so not included.
REALIZED = {"win": 60.0, "loss": -15.0, "timeout": -10.0, "early_win": 60.0, "terminal_potential": 0.5,
            "turn_penalty": 0.25, "gamma": 0.99, "max_turns": 20}


def realized_return(d) -> np.ndarray:
    """The return the game actually realised from each recorded position, on the critic's scale (phi + V):
    gamma^(T-t) x (outcome + early win + terminal_potential x phi(last)) + (1 - gamma^(T-t)) x phi(t) - penalty x (T-t),
    with T the game's last turn and phi(last) the potential at the last recorded turn start. Needs the 'phi' field."""
    w = REALIZED
    t = d["turns"].astype(np.float64)
    T = float(t.max()) + 1.0
    o = str(d["outcome"])
    phi = d["phi"].astype(np.float64)
    term = w.get(o, 0.0) + (w["early_win"] * max(0.0, 1.0 - T / w["max_turns"]) if o == "win" else 0.0)
    term += w["terminal_potential"] * float(phi[-1])
    g = w["gamma"] ** (T - t)
    return (g * term + (1.0 - g) * phi - w["turn_penalty"] * (T - t)).astype(np.float32)


def targets(d, kind: str, mix: float) -> np.ndarray:
    """Training target of one game file. shaped: phi + V_privileged (the original). mc: the game's outcome on the
    critic's scale (win MC_WIN, loss or timeout MC_OTHER: the benchmark counts a timeout as not a win). mix: mix * mc
    + (1 - mix) * shaped. Pairs with search_polybots --terminal critic."""
    shaped = d["target"].astype(np.float32)
    if kind == "shaped":
        return shaped
    if kind in ("realized", "realized_mix"):
        real = realized_return(d)
        return real if kind == "realized" else (mix * real + (1.0 - mix) * shaped).astype(np.float32)
    mc = np.full_like(shaped, MC_WIN if str(d["outcome"]) == "win" else MC_OTHER)
    if kind == "mc":
        return mc
    return mix * mc + (1.0 - mix) * shaped


def parse_seeds(text: str):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def collect(args):
    model = args.model_path.resolve()
    ef, rules_path, encoder, snap, critic, max_turns, _ = setup(model)
    rng = np.random.default_rng(args.seed)
    seat = RecordingSeat(snap, encoder, critic, max_turns, args.every, rng)
    game = sp.RecordingGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = ev.schedule(args.opponents, parse_seeds(args.seeds), (1, 2), 1,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    args.out.mkdir(parents=True, exist_ok=True)
    opponents = {}
    t0 = time.perf_counter()
    for i, g in enumerate(games):
        if pe.is_champion_spec(g.opponent):
            if g.opponent not in opponents:
                opponents[g.opponent] = pe.make_kevinz_seat(g.opponent, ef, 11)
            opp = opponents[g.opponent]
        elif g.opponent.startswith("snapshot:"):  # a checkpoint (e.g. our own): argmax in even seeds, sampled in odd
            if g.opponent not in opponents:
                osnap = ev.make_opponent(g.opponent, encoder, g.seed)
                opponents[g.opponent] = (osnap, pe.PolicySeat(encoder.copy(), osnap.act))
            osnap, opp = opponents[g.opponent]
            osnap.reseed(args.seed * 100_003 + i)
            osnap.deterministic = g.seed % 2 == 0
        else:
            opp = ev.make_opponent(g.opponent, encoder, g.seed)
        seat.rows = []
        row = ev.play_game(game, g, seat, opp, max_turns)
        if seat.rows:
            obs = np.stack([r[0] for r in seat.rows])
            target = np.asarray([r[1] for r in seat.rows], dtype=np.float32)
            turns = np.asarray([r[2] for r in seat.rows], dtype=np.int16)
            phi = np.asarray([r[3] for r in seat.rows], dtype=np.float32)
            health = np.stack([r[4] for r in seat.rows])
            label = "snapshot-" + Path(g.opponent[9:]).stem if g.opponent.startswith("snapshot:") else g.opponent
            name = f"{label.replace(':', '-')}_s{g.seed}_seat{g.seat}"
            np.savez_compressed(args.out / f"{name}.npz", obs=obs, target=target, turns=turns, phi=phi, health=health,
                                outcome=np.asarray(row["outcome"]))
        print(f"[{i + 1}/{len(games)}] {g.opponent} seed {g.seed} seat {g.seat}: {row['outcome']}, "
              f"{len(seat.rows)} positions ({time.perf_counter() - t0:.0f}s)", flush=True)


def fit(args):
    import torch

    model = args.model_path.resolve()
    files = sorted(f for f in glob.glob(str(args.data / "*.npz")) if args.data_filter in f)
    if not files:
        raise SystemExit(f"no .npz files in {args.data}")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(files))
    n_val = max(1, int(round(len(files) * args.val_share)))
    val_files = {files[i] for i in order[:n_val]}

    def load(names, with_wins=False):
        obs, target, wins, health = [], [], [], []
        for f in names:
            with np.load(f) as d:
                if args.target.startswith("realized") and "phi" not in d:
                    continue  # collected before phi was stored
                if args.health and "health" not in d:
                    continue  # collected before health was stored
                obs.append(d["obs"])
                if args.health:
                    health.append(d["health"])
                target.append(targets(d, args.target, args.mix))
                wins.append(np.full(len(d["target"]), str(d["outcome"]) == "win"))
        hx = np.concatenate(health) if args.health else None
        if with_wins:
            return np.concatenate(obs), np.concatenate(target), np.concatenate(wins), hx
        return np.concatenate(obs), np.concatenate(target), hx


    x_tr, y_tr, h_tr = load([f for f in files if f not in val_files])
    x_va, y_va, w_va, h_va = load(sorted(val_files), with_wins=True)
    print(f"{len(files)} games: train {len(y_tr)} positions, held out {len(y_va)} ({n_val} games)", flush=True)

    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path

    # The checkpoint's environment settings fix the observation layout the critic is built for.
    _, _, _, _, critic, _, obs_dim = setup(model)  # warm start: the privileged critic's weights and return statistics
    if x_tr.shape[1] != obs_dim:
        raise SystemExit(f"positions have {x_tr.shape[1]} features, the checkpoint's observation {obs_dim}")
    if args.init is not None:  # warm start from a fog critic instead (same network and input)
        critic.load_state_dict(torch.load(args.init, map_location="cpu"))
    if args.fresh:
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

        critic = PrivilegedCritic(obs_dim, value_norm=True)
        critic.update_return_stats(torch.as_tensor(y_tr))
    if args.health:  # v2: the (warm-started) critic + a zero-initialised health branch, so v2 == base at the start
        from tools.health_critic import make_health_critic

        critic = make_health_critic(critic)
    if args.freeze_base:
        for prm in critic.base.parameters():
            prm.requires_grad_(False)

    def batch_x(x, h, idx, device, health_mode="on"):
        xb = torch.as_tensor(x[idx], dtype=torch.float32, device=device)
        if h is None:
            return xb
        hb = h[idx]
        if health_mode == "zero":
            hb = np.zeros_like(hb)
        elif health_mode == "shuffle":
            hb = h[np.random.default_rng(7).permutation(len(h))[: len(hb)]] if len(hb) else hb
        return torch.cat([xb, torch.as_tensor(hb, dtype=torch.float32, device=device)], dim=1)
    device = torch.device(args.device)
    critic.to(device).train()
    opt = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=args.lr)

    def predict(x, h, health_mode="on"):
        critic.eval()
        out = []
        perm = np.random.default_rng(7).permutation(len(x)) if health_mode == "shuffle" else None
        with torch.inference_mode():
            for i in range(0, len(x), 2048):
                idx = np.arange(i, min(i + 2048, len(x)))
                if perm is not None and h is not None:  # each position gets another position's health inputs
                    xb = torch.as_tensor(x[idx], dtype=torch.float32, device=device)
                    xb = torch.cat([xb, torch.as_tensor(h[perm[idx]], dtype=torch.float32, device=device)], dim=1)
                else:
                    xb = batch_x(x, h, idx, device, health_mode)
                out.append(critic(xb).view(-1).cpu())
        critic.train()
        return torch.cat(out).numpy()

    def evaluate(x, y, h=None, health_mode="on"):
        pred = predict(x, h, health_mode)
        mse = float(((pred - y) ** 2).mean())
        row = {"mse": round(mse, 3), "r2": round(1.0 - mse / float(y.var()), 4)}
        if len(y) == len(w_va) and 0 < w_va.sum() < len(w_va):  # held out: does the value rank won games' positions first?
            rank = pred.argsort().argsort().astype(np.float64)
            pos = w_va.astype(bool)
            row["win_auc"] = round(float((rank[pos].mean() - (pos.sum() - 1) / 2) / (~pos).sum()), 4)
        return row

    # new target scale: refit the output statistics to it (not with --init: start from the fog critic's exact outputs)
    if args.target != "shaped" and not args.fresh and args.init is None:
        critic.return_mean.fill_(float(y_tr.mean()))
        critic.return_sq_mean.fill_(float((y_tr.astype(np.float64) ** 2).mean()))
    log = {"privileged_critic": privileged_critic_path(str(model)), "train_positions": int(len(y_tr)),
           "target": args.target, "mix": args.mix, "data": str(args.data),
           "init": str(args.init) if args.init else None,
           "held_out_positions": int(len(y_va)), "held_out_games": int(n_val), "target_std": float(y_tr.std()),
           "epochs": []}
    print("start: held out", evaluate(x_va, y_va, h_va), flush=True)
    for epoch in range(args.epochs):
        perm = rng.permutation(len(y_tr))
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            x = batch_x(x_tr, h_tr, b, device)
            y = torch.as_tensor(y_tr[b], dtype=torch.float32, device=device)
            loss = critic.value_loss(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(b)
        row = {"epoch": epoch + 1, "train_loss": round(total / len(perm), 4), "held_out": evaluate(x_va, y_va, h_va)}
        log["epochs"].append(row)
        print(json.dumps(row), flush=True)
    out = Path(args.out or fog_critic_path(model))
    critic.cpu().eval()
    torch.save(critic.state_dict(), out)
    log["train"] = evaluate(x_tr[: 20000], y_tr[: 20000], None if h_tr is None else h_tr[:20000]) \
        if device.type == "cpu" else None
    if args.health:  # ablation: do the health inputs move the prediction?
        on = predict(x_va, h_va)
        log["ablation"] = {}
        for mode in ("zero", "shuffle"):
            off = predict(x_va, h_va, mode)
            log["ablation"][mode] = {**evaluate(x_va, y_va, h_va, mode),
                                     "mean_abs_change": round(float(np.abs(on - off).mean()), 3),
                                     "p90_abs_change": round(float(np.quantile(np.abs(on - off), 0.9)), 3)}
        log["health_delta_std"] = round(float((on - predict(x_va, h_va, "zero")).std()), 3)
        print("ablation", json.dumps(log["ablation"]), flush=True)
    Path(str(out) + ".json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model-path", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--seeds", default="1-100", help="engine seeds, e.g. 101-300 (keep them apart from evaluation's)")
    c.add_argument("--opponents", nargs="+", default=["champion_polybots", "champion_polybots:sample", "rush"])
    c.add_argument("--learner-tribe", choices=sorted(ev.LEARNER_TRIBES), default="oumaji")
    c.add_argument("--every", type=int, default=4, help="record 1 in N decisions besides every turn start")
    c.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("fit")
    f.add_argument("--model-path", type=Path, required=True)
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--out", default=None)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch-size", type=int, default=256)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--val-share", type=float, default=0.1)
    f.add_argument("--fresh", action="store_true", help="start from random weights, not the privileged critic's")
    f.add_argument("--init", type=Path, default=None, help="warm start from this fog critic (e.g. the original one)")
    f.add_argument("--device", default="cpu")
    f.add_argument("--health", action="store_true",
                   help="v2 (H2): add the zero-initialised health branch on the files' 'health' inputs")
    f.add_argument("--freeze-base", action="store_true", help="with --health: train the health branch only")
    f.add_argument("--target", choices=["shaped", "mc", "mix", "realized", "realized_mix"], default="shaped",
                   help="realized: the return each game actually realised (needs data with 'phi'); realized_mix: "
                        "--mix x realized + (1 - --mix) x shaped")
    f.add_argument("--mix", type=float, default=0.5, help="with --target mix: weight of the Monte-Carlo target")
    f.add_argument("--data-filter", default="", help="only files whose path contains this text")
    f.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    {"collect": collect, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
