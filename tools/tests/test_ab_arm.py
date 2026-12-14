"""tools/batched/ab_arm.py: both arms take the bench_combined recipe unchanged apart from --init-from / --network-arch."""
from argparse import Namespace

from tools.batched import ab_arm
from tools.batched import bench_combined as bc


def _args(init, arch):
    return Namespace(init_from=init, arch=arch, exp_name="x", seed=30801, total_timesteps=750_000,
                     save_frequency=250_000, shards=4, slots=512, cpu=False)


def test_arms_differ_only_in_init_and_arch(monkeypatch, tmp_path):
    monkeypatch.setenv("KEVINZ_CHAMPION_WEIGHTS", str(tmp_path / "w.npz"))
    a, env_a = ab_arm.build(_args(str(tmp_path / "a.cleanrl_model"), "spatial_resnet_composed"))
    b, env_b = ab_arm.build(_args(str(tmp_path / "b.cleanrl_model"), "spatial_transformer_kq"))
    assert env_a == env_b
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and len(diff) == 2
    assert a[a.index("--network-arch") + 1] == "spatial_resnet_composed"
    assert b[b.index("--network-arch") + 1] == "spatial_transformer_kq"
    for argv in (a, b):
        assert "--save-model" in argv and "--async-update" in argv and "--mps" in argv
        assert argv[argv.index("--scheduler") + 1] == "ragged"
        assert argv[argv.index("--save-frequency") + 1] == "250000"
        # every recipe flag other than the swapped values is present unchanged
        rec = bc.recipe()
        for flag in ("--target-kl", "--update-epochs", "--learning-rate", "--ent-coef", "--gamma"):
            assert argv[argv.index(flag) + 1] == rec[rec.index(flag) + 1]
