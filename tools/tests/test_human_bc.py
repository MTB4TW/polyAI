"""tools/human_bc.py on synthetic shards (no human data, no engine)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools import human_bc as hb  # noqa: E402

COACH = REPO_ROOT / "runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model"


def write_shard(path, rng, n=12, obs_dim=8, feat_dim=3, games=(1, 2, 3), elos=(900, 1300, 1900), version="v_test"):
    counts = rng.integers(2, 6, size=n)
    chosen = np.array([rng.integers(0, c) for c in counts])
    teacher = np.concatenate([np.eye(c, dtype=np.float32)[k] for c, k in zip(counts, chosen)])
    game = np.array([games[i % len(games)] for i in range(n)])
    elo = np.array([elos[i % len(elos)] for i in range(n)], np.float32)
    won = (game % 2).astype(np.int8)
    np.savez_compressed(
        path, obs=rng.normal(size=(n, obs_dim)).astype(np.float32), value=np.zeros(n, np.float32),
        unexpressed=np.zeros(n, np.float32), outcome=np.zeros(n, np.int8), seat=np.zeros(n, np.int8),
        role=np.full(n, 2, np.int8), turn=np.zeros(n, np.int16), round=np.zeros(n, np.int16),
        game=game.astype(np.int32), chosen=chosen.astype(np.int16),
        legal_start=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        ids=rng.integers(0, 100, size=counts.sum()).astype(np.int32),
        feats=rng.normal(size=(counts.sum(), feat_dim)).astype(np.float32), teacher=teacher,
        weight=np.ones(n, np.float32) * 0.7, elo=elo, won=won, cmd=np.arange(n, dtype=np.int32),
        source=np.ones(n, np.int8), meta=np.array(json.dumps({"phase1_environment_version": version})))
    return counts, chosen


def test_weights():
    elo = np.array([800.0, 1200.0, 1600.0, 2400.0])
    won = np.array([1, 1, 0, 1])
    s = hb.elo_weights(elo, won, "sigmoid")
    assert s[1] == pytest.approx(0.5)
    assert s[2] == pytest.approx(0.5 / (1 + np.exp(-2.0)))  # lost: halved
    assert np.all(np.diff(hb.elo_weights(elo, np.ones(4), "sigmoid")) > 0)
    o = hb.elo_weights(elo, np.ones(4), "elo_odds")
    assert o[0] == pytest.approx(0.25) and o[-1] == pytest.approx(4.0) and o[2] == pytest.approx(10 ** 0.25)
    sm = hb.elo_weights(elo, np.ones(4), "softmax", temperature=400.0)
    assert sm.mean() == pytest.approx(1.0) and sm[-1] / sm[-2] == pytest.approx(np.e ** 2)
    assert np.all(hb.elo_weights(elo, won, "none", loss_factor=1.0) == 1.0)
    st = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.all(hb.elo_weights(elo, won, "replay", stored=st) == st)
    with pytest.raises(ValueError):
        hb.elo_weights(elo, won, "bogus")


def test_ess_and_buckets():
    assert hb.effective_sample_size(np.ones(10)) == pytest.approx(10.0)
    assert hb.effective_sample_size(np.array([1.0, 0, 0])) == pytest.approx(1.0)
    names = hb.elo_bucket_names()
    b = hb.elo_bucket(np.array([999, 1000, 1500, 1800, 2500]))
    assert [names[i] for i in b] == ["<1000", "1000-1200", "1400-1600", ">=1800", ">=1800"]


def test_split_is_by_game_and_stable():
    keys = np.repeat(np.arange(200), 5)
    held = hb.split_games(keys, 0.2)
    per_game = held.reshape(200, 5)
    assert np.all(per_game.all(1) | ~per_game.any(1))  # a game is all in or all out
    assert 20 < per_game[:, 0].sum() < 60
    more = hb.split_games(np.repeat(np.arange(400), 5), 0.2)
    assert np.array_equal(more[:1000], held)  # adding games does not move old ones


def test_metrics_known_values():
    logits = np.array([[2.0, 0.0, -np.inf], [0.0, 1.0, 3.0]])
    valid = np.array([[True, True, False], [True, True, True]])
    teacher = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    m = hb.bc_metrics(logits, valid, teacher, np.array([1.0, 3.0]))
    assert m["top1"] == pytest.approx(0.25) and m["top1_unweighted"] == pytest.approx(0.5)
    ce0 = np.log(1 + np.exp(-2.0))
    ce1 = -(0.0 - np.log(1 + np.e + np.e ** 3))
    assert m["bc_loss"] == pytest.approx((ce0 + 3 * ce1) / 4, abs=1e-4)
    assert m["top3"] == pytest.approx(1.0)
    assert m["uniform_top1"] == pytest.approx((1 / 2 + 3 / 3) / 4, abs=1e-4)
    by = hb.bucketed_metrics(logits, valid, teacher, np.array([1.0, 3.0]), np.array([900.0, 1900.0]))
    assert set(by) == {"all", "<1000", ">=1800"} and by["<1000"]["top1"] == 1.0


def test_torch_loss_matches_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, 4))
    valid = rng.random((6, 4)) < 0.8
    valid[:, 0] = True
    teacher = np.zeros((6, 4))
    teacher[np.arange(6), 0] = 1.0
    w = rng.random(6) + 0.1
    ref = hb.bc_metrics(np.where(valid, logits, -np.inf), valid, teacher, w)["bc_loss"]
    got = hb.bc_loss_torch(torch.tensor(logits), torch.tensor(valid), torch.tensor(teacher), torch.tensor(w))
    assert float(got) == pytest.approx(ref, abs=1e-4)


def test_load_shards_and_logits_with_fake_agent(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    c1, k1 = write_shard(tmp_path / "h0000.npz", rng)
    c2, k2 = write_shard(tmp_path / "h0001.npz", rng, games=(4, 5))
    data = hb.load_shards([str(tmp_path)])
    assert data.n == 24 and np.array_equal(data.count, np.concatenate([c1, c2]))
    assert np.array_equal(data.chosen, np.concatenate([k1, k2]))
    assert len(np.unique(data.game_keys())) == 5

    class Oracle:  # puts its top logit on the human's slot, read back from the features we planted
        def get_action_and_value(self, x, legal_global_ids, legal_action_valid_mask, legal_action_features,
                                 selected_slot, return_distribution):
            logits = legal_action_features[..., 0].clone()
            return (None,) * 5 + (SimpleNamespace(logits=logits.masked_fill(~legal_action_valid_mask, -1e8)),)

    for r in range(data.n):  # plant: feature 0 is 5 on the human's slot, 0 elsewhere
        s, c = data.start[r], data.count[r]
        data.feats[s:s + c, 0] = 5.0 * data.teacher[s:s + c]
    rows = np.arange(data.n)
    L, V, T = hb.policy_logits(Oracle(), data, rows, batch_size=5)
    assert V.sum() == data.count.sum() and np.isneginf(L[~V]).all()
    w = hb.elo_weights(data.elo, data.won)
    m = hb.bucketed_metrics(L, V, T, w, data.elo)
    assert m["all"]["top1"] == pytest.approx(1.0) and m["all"]["positions"] == 24


def test_main_dataset_only(tmp_path, capsys):
    rng = np.random.default_rng(2)
    write_shard(tmp_path / "h0000.npz", rng)
    out = tmp_path / "r.json"
    rep = hb.main(["--data", str(tmp_path), "--json", str(out), "--weighting", "elo_odds"])
    assert rep["dataset"]["positions"] == 12 and rep["dataset"]["games"] == 3
    assert json.loads(out.read_text())["weighting"] == "elo_odds"
    assert set(rep["dataset"]["elo_buckets"]) == {"<1000", "1200-1400", ">=1800"}


def test_mixed_versions_refused(tmp_path):
    rng = np.random.default_rng(3)
    write_shard(tmp_path / "h0000.npz", rng, version="a")
    write_shard(tmp_path / "h0001.npz", rng, version="b")
    with pytest.raises(SystemExit):
        hb.load_shards([str(tmp_path)])


@pytest.mark.skipif(not COACH.exists(), reason="local checkpoint runs/init/coach_s11_1500k not present")
def test_real_checkpoint_scores_synthetic_positions(tmp_path):
    pytest.importorskip("torch")
    meta = json.loads(Path(str(COACH) + ".action_interface.json").read_text())
    rng = np.random.default_rng(4)
    n, k = 4, 3
    write_shard(tmp_path / "h0000.npz", rng, n=n, obs_dim=int(meta["observation_dim"]),
                feat_dim=int(meta["legal_action_feature_dim"]), version=meta["phase1_environment_version"])
    data = hb.load_shards([str(tmp_path)])
    data.obs[:] = 0.0
    data.feats[:] = 0.0
    data.ids[:] = 0  # id 0 is END_TURN-like in every catalog; any valid id works for a shape check
    agent = hb.load_checkpoint(COACH, data.meta)
    L, V, T = hb.policy_logits(agent, data, np.arange(data.n))
    assert np.isfinite(L[V]).all()
    with pytest.raises(SystemExit):
        hb.load_checkpoint(COACH, {"phase1_environment_version": "other"})
