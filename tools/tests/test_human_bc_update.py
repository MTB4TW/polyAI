"""--human-bc-data in the shared PPO update (ppo_update.run_ppo_update; CHANGELOG 162), on the ragged trainer's inputs.

- Off (UpdateState.human_bc None, the default) and on with coefficient 0 (decayed to 0, or the critic warm-up) give
  bitwise the update of a state that never heard of it: same parameters, same losses, no human_bc scalars beyond the
  coefficient.
- On: losses/human_bc and charts/human_bc_coef are logged, the decayed coefficient is used, the parameters differ, the
  human batch does not draw from numpy's global generator (so the PPO shuffle is unchanged), and the same iteration
  draws the same batches (what --resume needs).
- It composes with the advantage filter (the human batch is separate from the filtered PPO rows).
- obs / feats held sparse (SparseRows): exactly the dense rows, so the loss is identical.
No JVM needed.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "tools" / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_human_bc import write_shard  # noqa: E402
from test_ragged_update import D, F, N_ACT, _args, _rollout  # noqa: E402


class _S:
    def scale(self, loss):
        return loss

    def unscale_(self, o):
        pass

    def step(self, o):
        o.step()

    def update(self):
        pass


class _P:
    def add(self, *a):
        pass


def _shards(folder: Path, n=80, version="v_test"):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    write_shard(folder / "h0000.npz", rng, n=n, obs_dim=D, feat_dim=F, games=tuple(range(1, 13)), version=version)
    d = dict(np.load(folder / "h0000.npz"))
    d["ids"] = (d["ids"] % N_ACT).astype(np.int32)
    np.savez_compressed(folder / "h0000.npz", **d)
    return folder


def _aux(folder, coef=0.1, decay=0, batch=16, device="cpu"):
    from py_rl.cleanrl.cleanrl import human_bc_aux
    from py_rl.cleanrl.cleanrl.ppo import Args

    a = Args()
    a.human_bc_data, a.human_bc_coef, a.human_bc_decay_steps, a.human_bc_batch = str(folder), coef, decay, batch
    return human_bc_aux.from_args(a, device, {"phase1_environment_version": "v_test", "observation_dim": D,
                                             "legal_action_feature_dim": F, "max_legal_actions": 512})


def _inputs():
    from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

    agent, batch, _ = _rollout()
    args = _args()
    R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
    return agent, args, (R, boot, gae_fn, groups, B, width, csr)


def _update(agent, args, inputs, *, human_bc="absent", it=1, warmup=0, adv=None, seed=7):
    from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

    R, boot, gae_fn, groups, B, width, csr = inputs
    agent = copy.deepcopy(agent)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5)
    non_critic = [p for n, p in agent.named_parameters() if ".critic." not in "." + n]
    kw = {} if isinstance(human_bc, str) else {"human_bc": human_bc}
    st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(D,), action_shape=(),
                     action_n=N_ACT, legal_trim=32, grad_scaler=_S(), update_autocast_dtype=None,
                     non_critic_params=non_critic, profiler=_P(), **kw)
    a = copy.copy(args)
    a.num_steps, a.num_envs, a.batch_size, a.max_legal_actions = B, 1, B, width
    a.minibatch_size = minibatch_size_for(B, 4)
    a.critic_warmup_steps = warmup
    if adv is not None:
        a.adv_filter_quantile, a.adv_filter_min = adv
    np.random.seed(seed)
    torch.manual_seed(seed)
    stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=it, rollout_step=B, teacher_coef_now=0.0,
                                           behaviour_net=agent, gae_fn=gae_fn, forward_groups=groups,
                                           legal_csr=csr), a)
    return agent, dict(stats.logs), np.random.get_state()[1].copy()


def _same_params(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


PPO_KEYS = ("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "losses/entropy", "losses/clipfrac",
            "losses/old_logprob_recompute_max")


def test_off_and_zero_coefficient_are_bitwise_unchanged(tmp_path):
    agent, args, inputs = _inputs()
    ref, ref_logs, ref_rng = _update(agent, args, inputs)  # a state without the field at all
    off, off_logs, _ = _update(agent, args, inputs, human_bc=None)
    assert _same_params(ref, off) and all(ref_logs[k] == off_logs[k] for k in PPO_KEYS)
    assert not any("human_bc" in k for k in off_logs)
    B = inputs[4]
    decayed = _aux(_shards(tmp_path / "h"), coef=0.1, decay=B)  # coef_at(B) == 0
    assert decayed.coef_at(B) == 0.0
    z, z_logs, z_rng = _update(agent, args, inputs, human_bc=decayed)
    assert _same_params(ref, z) and all(ref_logs[k] == z_logs[k] for k in PPO_KEYS)
    assert z_logs["charts/human_bc_coef"] == 0.0 and "losses/human_bc" not in z_logs
    assert np.array_equal(ref_rng, z_rng)
    # the critic warm-up turns it off too
    w_ref, w_ref_logs, _ = _update(agent, args, inputs, warmup=10 ** 9)
    w, w_logs, _ = _update(agent, args, inputs, human_bc=_aux(tmp_path / "h", coef=0.5), warmup=10 ** 9)
    assert _same_params(w_ref, w) and w_logs["charts/human_bc_coef"] == 0.0


def test_on_logs_loss_and_decayed_coefficient_and_keeps_global_rng(tmp_path):
    agent, args, inputs = _inputs()
    B = inputs[4]
    ref, ref_logs, ref_rng = _update(agent, args, inputs)
    aux = _aux(_shards(tmp_path / "h"), coef=0.2, decay=4 * B)
    on, logs, rng_after = _update(agent, args, inputs, human_bc=aux)
    assert logs["charts/human_bc_coef"] == pytest.approx(0.2 * 0.75)
    assert np.isfinite(logs["losses/human_bc"]) and logs["losses/human_bc"] > 0
    assert not _same_params(ref, on)
    # the PPO shuffle draws from numpy's global generator: the human batches must not, so it ends where it would
    assert np.array_equal(ref_rng, rng_after)
    # the epoch-0 first minibatch saw the same PPO rows (its log-ratio is measured before any step)
    assert logs["losses/first_minibatch_abs_logratio"] == ref_logs["losses/first_minibatch_abs_logratio"]
    # the same iteration draws the same human batches (--resume), another iteration other ones
    again, logs2, _ = _update(agent, args, inputs, human_bc=_aux(tmp_path / "h", coef=0.2, decay=4 * B))
    assert _same_params(on, again) and logs2["losses/human_bc"] == logs["losses/human_bc"]
    other, logs3, _ = _update(agent, args, inputs, human_bc=_aux(tmp_path / "h", coef=0.2, decay=4 * B), it=2)
    assert not _same_params(on, other)


def test_composes_with_advantage_filter(tmp_path):
    agent, args, inputs = _inputs()
    aux = _aux(_shards(tmp_path / "h"), coef=0.1)
    f_ref, f_ref_logs, _ = _update(agent, args, inputs, adv=(0.5, 0.0))
    f_on, f_logs, _ = _update(agent, args, inputs, human_bc=aux, adv=(0.5, 0.0))
    assert f_logs["losses/adv_filter_rows_frac"] == f_ref_logs["losses/adv_filter_rows_frac"]
    assert np.isfinite(f_logs["losses/human_bc"]) and not _same_params(f_ref, f_on)


def test_sparse_storage_is_exact(tmp_path):
    from tools import human_bc as hb

    folder = _shards(tmp_path / "h")
    d = dict(np.load(folder / "h0000.npz"))
    d["obs"][np.abs(d["obs"]) < 1.0] = 0.0  # mostly zeros, as encoded positions are
    d["feats"][np.abs(d["feats"]) < 0.8] = 0.0
    d["obs"][3] = 0.0  # an all-zero row
    np.savez_compressed(folder / "h0000.npz", **d)
    _shards(tmp_path / "h2")  # a second folder: the concatenation of sparse parts
    full = hb.load_shards([str(folder), str(tmp_path / "h2")])
    sp = hb.load_shards([str(folder), str(tmp_path / "h2")], compact=True)
    assert isinstance(sp.obs, hb.SparseRows) and sp.obs.shape == full.obs.shape and sp.feats.shape == full.feats.shape
    assert np.array_equal(sp.obs[np.arange(full.n)], full.obs) and np.array_equal(sp.feats[:], full.feats)
    assert np.array_equal(sp.feats[5:9], full.feats[5:9]) and sp.obs[np.array([], np.int64)].shape == (0, D)
    rows = np.array([3, 0, 7, 120, 3])
    # padded_batch's single gather equals filling row by row (its previous form)
    pb = hb.padded_batch(full, rows)
    k = int(full.count[rows].max())
    for i, r in enumerate(rows):
        s0, c = full.start[r], full.count[r]
        assert np.array_equal(pb.ids[i, :c], full.ids[s0:s0 + c]) and not pb.ids[i, c:].any()
        assert np.array_equal(pb.feats[i, :c], full.feats[s0:s0 + c]) and not pb.feats[i, c:].any()
        assert np.array_equal(pb.teacher[i, :c], full.teacher[s0:s0 + c]) and pb.valid[i].sum() == c
    assert pb.ids.shape == (len(rows), k)
    w = np.ones(full.n)
    a, b = hb.batch_tensors(full, rows, w), hb.batch_tensors(sp, rows, w)
    for k in ("obs", "ids", "valid", "feats", "teacher", "weight"):
        assert getattr(a, k).dtype == getattr(b, k).dtype and torch.equal(getattr(a, k), getattr(b, k)), k


def test_ragged_trainer_wires_it(tmp_path):
    src = (REPO / "py_rl/cleanrl/cleanrl/ppo_ragged.py").read_text()
    assert "human_bc_aux.from_args(args, device, expected_meta=meta)" in src
    assert 'meta["training_human_bc"]' in src
    # the interface check refuses shards of another interface (e.g. s11's, without +monuments_v1)
    folder = _shards(tmp_path / "bad", version="combat_v5+polybots_r124_v1")
    from py_rl.cleanrl.cleanrl import human_bc_aux
    from py_rl.cleanrl.cleanrl.ppo import Args

    a = Args()
    a.human_bc_data, a.human_bc_coef = str(folder), 0.1
    with pytest.raises(RuntimeError):
        human_bc_aux.from_args(a, "cpu", {"phase1_environment_version": "combat_v5+polybots_r124_v1+monuments_v1"})
    assert json.dumps(human_bc_aux.from_args(a, "cpu", None).metadata())  # the sidecar entry is JSON
