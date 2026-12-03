"""polybots_fast_policy: the exact-input memo returns the network's own earlier output and bypasses what it must."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pol_env.Tribes.py import polybots_fast_policy as fp  # noqa: E402


class TinyAgent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.state = torch.nn.Linear(6, 4)
        self.score = torch.nn.Linear(4 + 3, 1)
        self.forward_calls = 0

    def get_action_distribution(self, x, action_mask=None, legal_global_ids=None, legal_action_valid_mask=None,
                                legal_action_features=None):
        self.forward_calls += 1
        h = torch.tanh(self.state(x))
        k = legal_global_ids.shape[1]
        z = torch.cat([h.unsqueeze(1).expand(-1, k, -1), legal_action_features], dim=-1)
        logits = self.score(z).squeeze(-1).masked_fill(~legal_action_valid_mask, -1e8)
        return torch.distributions.Categorical(logits=logits)


class Snap:
    def __init__(self):
        self.agent = TinyAgent()


def _inputs(rng, b=1, k=5):
    x = torch.as_tensor(rng.standard_normal((b, 6)).astype(np.float32))
    ids = torch.as_tensor(np.tile(np.arange(k), (b, 1)), dtype=torch.long)
    valid = torch.as_tensor(np.tile(np.arange(k) < 3, (b, 1)))
    feats = torch.as_tensor(rng.standard_normal((b, k, 3)).astype(np.float32))
    return x, ids, valid, feats


def _call(agent, x, ids, valid, feats):
    return agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                         legal_action_features=feats)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(fp.FAST_POLICY_ENV_VAR, raising=False)
    monkeypatch.delenv(fp.VERIFY_ENV_VAR, raising=False)


def test_hit_returns_the_networks_own_output():
    snap = fp.install(Snap())
    reference = TinyAgent()
    rng = np.random.default_rng(1)
    inputs = [_inputs(rng) for _ in range(6)]
    with torch.inference_mode():
        for _ in range(3):
            for inp in inputs:
                got = _call(snap.agent, *inp)
                want = _call(reference, *inp)
                assert torch.equal(got.logits, want.logits) and torch.equal(got.probs, want.probs)
    assert snap.agent.forward_calls == len(inputs)  # every repeat was a hit


def test_equal_values_with_other_bytes_miss():
    snap = fp.install(Snap())
    rng = np.random.default_rng(2)
    x, ids, valid, feats = _inputs(rng)
    x[0, 0] = 0.0
    y = x.clone()
    y[0, 0] = -0.0  # == 0.0, but other bytes: must not share an entry
    with torch.inference_mode():
        _call(snap.agent, x, ids, valid, feats)
        _call(snap.agent, y, ids, valid, feats)
    assert snap.agent.forward_calls == 2


def test_bypasses_batches_training_and_the_toggle(monkeypatch):
    snap = fp.install(Snap())
    rng = np.random.default_rng(3)
    batch = _inputs(rng, b=3)
    single = _inputs(rng)
    with torch.inference_mode():
        _call(snap.agent, *batch)
        _call(snap.agent, *batch)
    assert snap.agent.forward_calls == 2  # batches are never cached
    _call(snap.agent, *single)
    _call(snap.agent, *single)
    assert snap.agent.forward_calls == 4  # outside inference mode (training) never cached
    monkeypatch.setenv(fp.FAST_POLICY_ENV_VAR, "0")
    with torch.inference_mode():
        _call(snap.agent, *single)
        _call(snap.agent, *single)
    assert snap.agent.forward_calls == 6  # POLYVISION_FAST_POLICY=0: the network runs every time


def test_sampling_draws_the_same_slots():
    snap = fp.install(Snap())
    reference = TinyAgent()
    rng = np.random.default_rng(4)
    inputs = [_inputs(rng) for _ in range(4)]
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a, b = [], []
    with torch.inference_mode():
        for i in range(40):
            inp = inputs[i % len(inputs)]
            a.append(int(torch.multinomial(_call(snap.agent, *inp).probs[0], 1, generator=g1).item()))
            b.append(int(torch.multinomial(_call(reference, *inp).probs[0], 1, generator=g2).item()))
    assert a == b


def test_capacity_evicts_oldest_and_verify_mode(monkeypatch):
    snap = fp.install(Snap(), capacity=2)
    rng = np.random.default_rng(5)
    i1, i2, i3 = (_inputs(rng) for _ in range(3))
    monkeypatch.setenv(fp.VERIFY_ENV_VAR, "1")
    with torch.inference_mode():
        for inp in (i1, i2, i3, i1):
            _call(snap.agent, *inp)
        assert snap.agent.forward_calls == 4  # i1 was evicted by i3
        before = fp.STATS["verified"]
        _call(snap.agent, *i3)  # a hit, rerun and compared
        assert fp.STATS["verified"] == before + 1
    assert fp.install(snap) is snap and isinstance(snap.agent.get_action_distribution, fp.MemoDistribution)
