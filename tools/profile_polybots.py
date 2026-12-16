"""Where the time goes in one polybots-engine env (docs/polybots-engine.md, "Speed").

Runs one PolybotsCombatEnv in this process with a checkpoint choosing the learner's moves (sampled, as in training)
and splits the wall time into exclusive buckets by wrapping the functions that do the work:

  engine        engine_fast.Batch calls (step, views, moves, previews, other_views, status, ...)
  translate     tools/arena_bot.translate (view and moves -> observation dict and Tribes legal actions)
  encode        the Tribes wrapper's encoding: legal mask and slots, legal-action features, observation vector
  privileged    the privileged critic's input (merge_views + its translate + its observation vector)
  reward        the combat state from both views and the combat reward
  opponent      the scripted (or snapshot) opponent's choices
  policy        the learner's policy forward pass (batch of 1; the trainer batches all envs)
  other         everything else in env.step / env.reset (info dicts, bookkeeping)

  .venv/bin/python tools/profile_polybots.py --model-path X.cleanrl_model --steps 2000 [--random]

Prints steps/s and the share of each bucket. Diagnostic only; nothing here is a result.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TRAINING_ENV = {"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                "POLYVISION_SOLO_NO_OPPONENT_MODE": "0", "POLYVISION_INFO_MODE": "fast", "POLYVISION_MAX_TURNS": "20",
                "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5",
                "POLYVISION_RULES": "polytopia_2_15", "POLYVISION_LEVEL_POOL_GLOB": "levels/phase2_pool_1v1/train/*.csv",
                "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_MAX_LEGAL_ACTIONS": "512", "OMP_NUM_THREADS": "1"}


class Buckets:
    """Exclusive wall time per bucket: a wrapped call's time goes to its bucket minus the wrapped calls inside it."""

    def __init__(self):
        self.total = {}
        self.calls = {}
        self._stack = []  # [bucket, time spent in nested wrapped calls]

    def wrap(self, bucket, fn, inside=None):
        """`inside`: {enclosing bucket: bucket to use instead} (translate under privileged counts as privileged)."""
        @functools.wraps(fn)
        def timed(*a, **k):
            b = bucket
            if inside:
                for frame in self._stack:
                    b = inside.get(frame[0], b)
            self._stack.append([b, 0.0])
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                _, nested = self._stack.pop()
                self.total[b] = self.total.get(b, 0.0) + dt - nested
                self.calls[b] = self.calls.get(b, 0) + 1
                if self._stack:
                    self._stack[-1][1] += dt
        return timed


class TimedBatch:
    """An engine_fast.Batch whose method calls are timed into the `engine` bucket."""

    def __init__(self, batch, buckets):
        self._batch, self._buckets = batch, buckets

    def __len__(self):
        return len(self._batch)

    def __getattr__(self, name):
        attr = getattr(self._batch, name)
        return self._buckets.wrap("engine", attr) if callable(attr) else attr


def instrument(pe, env, buckets: Buckets):
    ab = pe.ab
    priv = {"privileged": "privileged"}
    ab.translate = buckets.wrap("translate", ab.translate, inside=priv)
    pe.merge_views = buckets.wrap("privileged", pe.merge_views)
    enc_cls = type(env.encoder)
    enc_cls.encode = buckets.wrap("encode", enc_cls.encode)
    enc_cls.array = buckets.wrap("privileged", enc_cls.array)
    pe.combat_states_from_views = buckets.wrap("reward", pe.combat_states_from_views)
    pe.CombatReward.step = buckets.wrap("reward", pe.CombatReward.step)
    pe.CombatReward.reset = buckets.wrap("reward", pe.CombatReward.reset)
    pe.rush_move = buckets.wrap("opponent", pe.rush_move)
    pe.random_move = buckets.wrap("opponent", pe.random_move)
    ab.heuristic_move = buckets.wrap("opponent", ab.heuristic_move)
    pe.PolicySeat.move = buckets.wrap("opponent", pe.PolicySeat.move)
    batch = TimedBatch(env.batch, buckets)
    env.batch = env.game.batch = batch
    if hasattr(env, "games"):
        for g in env.games:
            g.batch = batch


def load_policy(env, model_path, meta):
    import torch

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    adapter = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
    agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                       max_legal_actions=meta["max_legal_actions"],
                       legal_action_feature_dim=meta["legal_action_feature_dim"],
                       observation_normalization=observation_normalization_from_metadata(meta))
    agent.load_state_dict(torch.load(model_path, map_location="cpu"))
    agent.eval()

    def act(obs, info):
        with torch.inference_mode():
            dist = agent.get_action_distribution(
                torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1),
                legal_global_ids=torch.as_tensor(info["legal_global_ids_padded"]).reshape(1, -1),
                legal_action_valid_mask=torch.as_tensor(info["legal_action_valid_mask"]).reshape(1, -1),
                legal_action_features=torch.as_tensor(info["legal_action_features_padded"]).unsqueeze(0))
            slot = int(dist.sample()[0])
        return int(info["legal_global_ids_padded"][slot])

    return act


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--random", action="store_true", help="random legal actions instead of the policy")
    args = ap.parse_args(argv)
    for k, v in TRAINING_ENV.items():
        os.environ.setdefault(k, v)
    os.chdir(REPO_ROOT)
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata

    meta = read_checkpoint_metadata(args.model_path)
    pe.use_checkpoint_interface(meta)
    env = pe.PolybotsCombatEnv()
    buckets = Buckets()
    instrument(pe, env, buckets)
    rng = np.random.default_rng(args.seed)
    if args.random:
        def act(obs, info):
            return int(rng.choice(info["legal_global_ids_padded"][info["legal_action_valid_mask"]]))
    else:
        act = load_policy(env, args.model_path, meta)
    act = buckets.wrap("policy", act)
    env_step = buckets.wrap("other", env.step)
    env_reset = buckets.wrap("other", env.reset)

    obs, info = env_reset(seed=args.seed)
    for _ in range(20):  # warm-up (first-touch allocations, torch kernels)
        obs, _r, term, trunc, info = env_step(act(obs, info))
        if term or trunc:
            obs, info = env_reset()
    buckets.total.clear()
    buckets.calls.clear()
    episodes = 0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        obs, _r, term, trunc, info = env_step(act(obs, info))
        if term or trunc:
            episodes += 1
            obs, info = env_reset()
    wall = time.perf_counter() - t0
    env_wall = wall - buckets.total.get("policy", 0.0)
    print(f"{args.steps} learner steps, {episodes} episodes, {wall:.2f}s: {args.steps / wall:.1f} steps/s with the "
          f"policy (batch 1), {args.steps / env_wall:.1f} steps/s env alone; "
          f"{1000 * env_wall / args.steps:.3f} ms per env step")
    order = ["engine", "translate", "encode", "privileged", "reward", "opponent", "policy", "other"]
    for b in order + sorted(set(buckets.total) - set(order)):
        t = buckets.total.get(b, 0.0)
        print(f"  {b:11s} {1000 * t / args.steps:7.3f} ms/step  {100 * t / wall:5.1f}% of wall  "
              f"{100 * t / env_wall if b != 'policy' else float('nan'):5.1f}% of env  "
              f"{buckets.calls.get(b, 0) / args.steps:5.2f} calls/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
