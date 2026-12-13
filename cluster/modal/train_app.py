"""Combat (Phase 2) PPO on polybots-engine on Modal: the plan's section 5b ("FOR DEVIN'S CLAUDE.md").

One CPU container (cpu=16, 32 GiB, no GPU) runs cluster/cloud/train.sh exactly as a cloud VM would. runs/ is the
Modal Volume `polyai-coach-runs`, so every save persists and a call with the same EXP_NAME and SEED resumes the
newest checkpoint (train.sh does that). Nothing goes to W&B: TRACK=0 and WANDB_MODE=disabled are forced, and no
secret is attached. See cluster/modal/README.md.

    bash cluster/modal/run.sh smoke                                   # <= 3 min, a few cents
    bash cluster/modal/run.sh bench --num-envs 14                     # 2-minute steps/s benchmark
    bash cluster/modal/run.sh --detach launch \\
        --exp-name devin_coach_v1_modal_s2 --seed 2 --total-timesteps 3000000 \\
        --recipe cluster/combat_coach_v1.env --env-file cluster/modal/allfeat_base.env

The image builds polybots-engine v0.2.0 (commit 73c9bc3) from its public repository with both patches of
tools/engine_patches/ applied, in one layer that deletes the clone afterwards: the engine carries its rules inside
the compiled module, so no rules file stays in the image. The champion's weights are downloaded from
kevinz917/superhuman-polytopia-bot at a pinned commit and SHA-256 checked (docs/kevinz-bot.md). No rules.json /
GameLogicData file is ever uploaded, and the code upload skips .git, .venv, runs/, outputs/ and wandb/.
run.sh runs `modal run cluster/modal/train_app.py::<entrypoint>` from a frozen copy of the tree.
"""
from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

import modal

# --- settings ---------------------------------------------------------------------------------------------------

APP_NAME = "polyai-coach"
VOLUME_NAME = "polyai-coach-runs"
PYTHON_VERSION = "3.11"
# Hardware is chosen per launch through the environment of `modal run` (the app is re-imported with it):
# POLYAI_MODAL_CPU (physical cores), POLYAI_MODAL_MEM_GIB, POLYAI_MODAL_GPU (e.g. L4, T4, A10G; unset = CPU only).
CPU = float(os.environ.get("POLYAI_MODAL_CPU", "16"))
MEMORY_MIB = int(float(os.environ.get("POLYAI_MODAL_MEM_GIB", "32")) * 1024)
GPU = os.environ.get("POLYAI_MODAL_GPU") or None
# The torch wheel index of the image: cu121 with a GPU, else cpu. POLYAI_MODAL_TORCH_INDEX=cu121 gives a CPU-only call
# the GPU image's torch (2.5.1+cu121, what the L4 runs use) and its cached layers (`dev` below).
TORCH_INDEX = os.environ.get("POLYAI_MODAL_TORCH_INDEX") or ("cu121" if GPU else "cpu")
if GPU and TORCH_INDEX == "cpu" and modal.is_local():
    raise SystemExit(f"POLYAI_MODAL_GPU={GPU} with POLYAI_MODAL_TORCH_INDEX=cpu: the GPU would run CPU torch and be "
                     "paid for nothing; unset POLYAI_MODAL_TORCH_INDEX")
GPU_PRICE_PER_HOUR = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A100": 2.10, "L40S": 1.95}
TIMEOUT_S = 6 * 3600  # Modal's hard limit per call; the trainer is stopped (and saves) before it
STOP_MARGIN_S = 15 * 60  # SIGTERM this long before the timeout: ppo.py saves, then the Volume is committed
COMMIT_EVERY_S = 10 * 60
# l4bench's hard bound per call (Modal kills the container at this timeout): POLYAI_MODAL_BENCH_TIMEOUT_MIN, at most 55.
# Worst-case cost of one l4bench call = PRICE_PER_HOUR * BENCH_TIMEOUT_S / 3600 (plus the image build).
BENCH_TIMEOUT_S = int(min(55.0, float(os.environ.get("POLYAI_MODAL_BENCH_TIMEOUT_MIN", "55"))) * 60)
# Price of one container (`modal billing rates`, 2026-12-04): $0.0473 per core-hour, $0.008 per GiB-hour.
PRICE_PER_HOUR = CPU * 0.0473 + (MEMORY_MIB / 1024) * 0.008 + GPU_PRICE_PER_HOUR.get(GPU or "", 0.0)

ENGINE_URL = "https://github.com/polybots-dev/polybots-engine"
ENGINE_COMMIT = "73c9bc30f5ff719d1455db8bbd7ab85d907d21c3"  # v0.2.0, the commit reviewed in docs/polybots-engine.md
KEVINZ_COMMIT = "03b8dd2680e2fbff716e1a14d9857e951b87f0ea"  # the clone docs/kevinz-bot.md audited
CHAMPION_URL = f"https://raw.githubusercontent.com/kevinz917/superhuman-polytopia-bot/{KEVINZ_COMMIT}/weights/champion"
CHAMPION_SHA256 = "90618f5a24d44f76987eb2c002858a9e8c34e3f2bf1ba78e9a19de354ca4fc2c"  # = tools/kevinz_bot/champion.py

REMOTE_REPO = "/root/polyAI"
REMOTE_RUNS = f"{REMOTE_REPO}/runs"
REMOTE_KEVINZ = "/root/repos/kevinz-bot/src"  # where the Mac keeps it, so $HOME/repos/kevinz-bot/src still works
CHAMPION_DIR = "/opt/champion/champion"
JAVA_HOME = "/usr/lib/jvm/java-11-openjdk-amd64"  # a link to Temurin 11; train.sh's JDK 11 glob finds it

# The tree to upload: this repository, or POLYAI_MODAL_SRC (e.g. an rsync snapshot, so that edits or test caches
# written while the image builds do not abort the upload).
# Inside the container this file is /root/train_app.py and the repository is REMOTE_REPO.
if modal.is_local():
    REPO = Path(os.environ.get("POLYAI_MODAL_SRC") or Path(__file__).resolve().parents[2]).expanduser().resolve()
    KEVINZ_LOCAL = Path(os.environ.get("KEVINZ_BOT_SRC", "~/repos/kevinz-bot/src")).expanduser()
else:
    REPO, KEVINZ_LOCAL = Path(REMOTE_REPO), Path(REMOTE_KEVINZ)

# dockerignore-style, relative to the uploaded directory.
NEVER_UPLOAD = ["rules*.json", "**/rules*.json", "GameLogicData*", "**/GameLogicData*", "**/__pycache__",
                "**/.DS_Store", "**/*.pyc", "**/.pytest_cache", "**/.mypy_cache", ".cache", ".env*", "**/.env",
                "**/.netrc"]
REPO_IGNORE = NEVER_UPLOAD + [".git", ".venv", ".runtime", "runs", "outputs", "wandb", "logs", ".claude",
                              ".devcontainer", "local/polybots", "pol_env/Tribes/out", "**/action_embeddings_cache"]
KEVINZ_IGNORE = NEVER_UPLOAD + [".git", "weights", "benchmark", "**/target", "**/.venv", "**/node_modules",
                                "**/*.npz", "**/*.bin", "**/*.safetensors", "**/*.pt"]

# --- image ------------------------------------------------------------------------------------------------------

_engine_build = " && ".join([
    # One layer: the clone (which holds the engine's rules-124.json) is deleted before the layer is written.
    f"git clone -q {ENGINE_URL} /tmp/pe",
    f"git -C /tmp/pe checkout -q {ENGINE_COMMIT}",
    f'test "$(git -C /tmp/pe rev-parse HEAD)" = {ENGINE_COMMIT}',
    "git -C /tmp/pe apply /opt/engine_patches/polybots-engine-0.2.0-export-import.patch"
    " /opt/engine_patches/polybots-engine-0.2.0-scout-wire.patch",
    "cd /tmp/pe/python && maturin build --release -o /tmp/pe-wheels",
    "pip install --no-deps /tmp/pe-wheels/engine_fast-0.2.0-*.whl",
    "cd / && rm -rf /tmp/pe /tmp/pe-wheels /root/.cargo/registry /root/.cargo/git",
    "python -c \"import engine_fast as e; b = e.Batch(games=1, size=11); "
    "assert hasattr(b, 'export_state') and hasattr(b, 'import_state'); print('engine_fast rules', e.RULES)\"",
])

_champion_fetch = " && ".join([
    f"mkdir -p {CHAMPION_DIR}",
    f"curl -fsSL --retry 3 -o {CHAMPION_DIR}/final.npz {CHAMPION_URL}/final.npz",
    f"curl -fsSL --retry 3 -o {CHAMPION_DIR}/final.json {CHAMPION_URL}/final.json",
    f'echo "{CHAMPION_SHA256}  {CHAMPION_DIR}/final.npz" | sha256sum -c -',
])

_temurin = " && ".join([
    "curl -fsSL https://packages.adoptium.net/artifactory/api/gpg/key/public | gpg --dearmor -o /usr/share/keyrings/adoptium.gpg",
    'echo "deb [signed-by=/usr/share/keyrings/adoptium.gpg] https://packages.adoptium.net/artifactory/deb '
    '$(. /etc/os-release && echo $VERSION_CODENAME) main" > /etc/apt/sources.list.d/adoptium.list',
    "apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q temurin-11-jdk",
    f"ln -sfn $(ls -d /usr/lib/jvm/temurin-11-jdk-* | head -n 1) {JAVA_HOME}",
    f"{JAVA_HOME}/bin/javac -version",
])

_java_compile = " && ".join([
    f"cd {REMOTE_REPO}",
    "ln -sfn /opt/venv .venv",  # train.sh sources .venv/bin/activate
    "mkdir -p pol_env/Tribes/out",
    "javac -nowarn -cp pol_env/Tribes/lib/json.jar -d pol_env/Tribes/out -sourcepath pol_env/Tribes/src"
    " $(find pol_env/Tribes/src -name '*.java')",
    "test -f pol_env/Tribes/out/core/RulesVersion.class",
    # Fail the build, not the run, if the code needs a newer Python than the image's.
    "python -m compileall -q py_rl/cleanrl/cleanrl pol_env/Tribes/py tools > /dev/null",
    # The champion's weights load through our loader (SHA-256 against final.json and the known hash, shapes).
    "python -c \"from tools.kevinz_bot import champion; champion.load_params(); print('champion weights OK')\"",
])

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("git", "curl", "ca-certificates", "gnupg", "build-essential", "pkg-config", "procps")
    .run_commands(_temurin)
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
                  " | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path")
    .env({"PATH": f"/root/.cargo/bin:{JAVA_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "JAVA_HOME": JAVA_HOME})
    .pip_install("torch", index_url="https://download.pytorch.org/whl/" + TORCH_INDEX)
    .pip_install_from_requirements(str(REPO / "cluster/requirements-linux.txt"))
    .pip_install("maturin>=1.16,<2")
    .add_local_dir(REPO / "tools/engine_patches", "/opt/engine_patches", copy=True)
    .run_commands(_engine_build)
    .run_commands(_champion_fetch)
    .pip_install("pytest")  # the batched gates in l4bench
    .run_commands("python -m venv --system-site-packages /opt/venv")
    .env({"KEVINZ_CHAMPION_WEIGHTS": f"{CHAMPION_DIR}/final.npz", "KEVINZ_BOT_SRC": REMOTE_KEVINZ,
          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
          "TRACK": "0", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true"})
)
base_image = image  # everything but this repository (the `dev` image mounts the tree instead of building it in)
image = (
    image
    .add_local_dir(REPO, REMOTE_REPO, copy=True, ignore=REPO_IGNORE)
    .run_commands(_java_compile)
)
DEV_SRC = "/root/devsrc"
# `dev`: the same layers without the repository layer and the Java build; the tree is mounted when the container
# starts (no image build per edit) and copied next to the runs Volume, Java compiled only when asked.
dev_image = base_image.add_local_dir(REPO, DEV_SRC, ignore=REPO_IGNORE)
if not modal.is_local() or KEVINZ_LOCAL.is_dir():
    # Their code without weights or rule files (the polybots champion needs only the weights fetched above).
    image = image.add_local_dir(KEVINZ_LOCAL, REMOTE_KEVINZ, ignore=KEVINZ_IGNORE)
    dev_image = dev_image.add_local_dir(KEVINZ_LOCAL, REMOTE_KEVINZ, ignore=KEVINZ_IGNORE)

app = modal.App(APP_NAME, image=image)
runs_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# --- the run, inside the container --------------------------------------------------------------------------------

# Values the container always sets (no W&B on Modal; the champion's weights are the downloaded, checked ones).
FORCED_ENV = {"TRACK": "0", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "WANDB_UPLOAD": "0",
              "WANDB_LOG_EVAL": "0", "KEVINZ_CHAMPION_WEIGHTS": f"{CHAMPION_DIR}/final.npz",
              "KEVINZ_BOT_SRC": REMOTE_KEVINZ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)


def _check_env(env: dict) -> dict:
    out = {}
    for k, v in env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"not an environment variable name: {k!r}")
        if SECRET_NAME.search(k):
            raise ValueError(f"{k}: secrets are never passed to the Modal app (no W&B on Modal)")
        out[k] = str(v)
    if "--track" in out.get("EXTRA_PPO_ARGS", "").split():
        raise ValueError("EXTRA_PPO_ARGS has --track: W&B is off on Modal")
    return out


def _machine_report():
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    lines = [f"os.cpu_count={os.cpu_count()} affinity={len(os.sched_getaffinity(0))}",
             f"cgroup cpu.max={cpu_max.read_text().strip() if cpu_max.exists() else '-'}"]
    for cmd in (["nproc"], ["free", "-g"], ["df", "-h", "/dev/shm", REMOTE_RUNS], ["java", "-version"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            lines.append(f"$ {' '.join(cmd)}\n{(r.stdout + r.stderr).strip()}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"$ {' '.join(cmd)}: {e}")
    print("[MODAL] machine\n" + "\n".join(lines), flush=True)


def _run_train(env: dict, budget_s: float, log_path: str) -> int:
    """train.sh in the foreground with its output in the log; SIGTERM (ppo.py saves) after budget_s seconds."""
    full = dict(os.environ)
    full.update(_check_env(env))
    full.update(FORCED_ENV)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    shown = {k: full[k] for k in sorted(env) if k in full}
    print("[MODAL] env: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in shown.items()), flush=True)

    proc = subprocess.Popen(["bash", "cluster/cloud/train.sh"], cwd=REMOTE_REPO, env=full, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)

    def pump():
        with open(log_path, "a", encoding="utf-8") as log:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

    def commit_loop(stop: threading.Event):
        while not stop.wait(COMMIT_EVERY_S):
            try:
                runs_volume.commit()
            except Exception as e:  # noqa: BLE001
                print(f"[MODAL] volume commit failed (retrying later): {e}", flush=True)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    stop = threading.Event()
    committer = threading.Thread(target=commit_loop, args=(stop,), daemon=True)
    committer.start()
    try:
        rc = proc.wait(timeout=budget_s)
    except subprocess.TimeoutExpired:
        print(f"[MODAL] time budget of {budget_s:.0f}s reached: SIGTERM (ppo.py saves a resumable checkpoint)",
              flush=True)
        proc.send_signal(signal.SIGTERM)  # train.sh execs ppo.py, so this is ppo.py
        try:
            rc = proc.wait(timeout=min(STOP_MARGIN_S - 120, 600))
        except subprocess.TimeoutExpired:
            print("[MODAL] ppo.py did not stop: killing it", flush=True)
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()
    finally:
        stop.set()
        reader.join(timeout=30)
        runs_volume.commit()
    note = " (143 = stopped by the SIGTERM above, after saving)" if rc == 143 else ""
    print(f"[MODAL] train.sh exited with {rc}{note}; Volume {VOLUME_NAME} committed", flush=True)
    return rc


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


@app.function(cpu=CPU, memory=MEMORY_MIB, gpu=GPU, timeout=TIMEOUT_S, volumes={REMOTE_RUNS: runs_volume})
def train(env: dict, budget_s: float = TIMEOUT_S - STOP_MARGIN_S) -> dict:
    """Run cluster/cloud/train.sh with these variables (EXP_NAME, TOTAL_TIMESTEPS, RECIPE, INIT_FROM, ...)."""
    budget_s = min(budget_s, TIMEOUT_S - STOP_MARGIN_S)
    _machine_report()
    exp = env.get("EXP_NAME", "run")
    log = f"{REMOTE_RUNS}/modal_logs/{exp}_{_stamp()}.log"
    t0 = time.time()
    rc = _run_train(env, budget_s, log)
    hours = (time.time() - t0) / 3600
    result = {"exit_code": rc, "log": log.replace(REMOTE_RUNS + "/", ""), "hours": round(hours, 3),
              "est_cost_usd": round(hours * PRICE_PER_HOUR, 3),
              "run_dirs": sorted(p.name for p in Path(REMOTE_RUNS).glob(f"PolybotsCombat-v0__{exp}__*"))}
    print(f"[MODAL] {result}", flush=True)
    return result


@app.function(cpu=CPU, memory=MEMORY_MIB, gpu=GPU, timeout=30 * 60, volumes={REMOTE_RUNS: runs_volume})
def benchmark(env: dict, seconds: float = 120) -> dict:
    """Real training for `seconds` (nothing kept), then steps/s by part (tools/speed_report.py) and $/1M steps."""
    _machine_report()
    exp = env.get("EXP_NAME") or f"bench_{_stamp()}"
    env = {"TOTAL_TIMESTEPS": "100000000000", "SAVE_EVERY": "100000000000", **env, "EXP_NAME": exp}
    log = f"/tmp/{exp}.log"
    _run_train(env, seconds, log)
    for d in Path(REMOTE_RUNS).glob(f"PolybotsCombat-v0__{exp}__*"):
        subprocess.run(["rm", "-rf", str(d)], check=False)
    runs_volume.commit()
    rep = subprocess.run(["python", "tools/speed_report.py", log, "--skip", "2", "--price-per-hour",
                          f"{PRICE_PER_HOUR:.4f}"], cwd=REMOTE_REPO, capture_output=True, text=True)
    sps = [int(m.group(1)) for m in re.finditer(r"^SPS: (\d+) ", Path(log).read_text(), re.M)]
    print("[BENCH] speed report\n" + rep.stdout + rep.stderr, flush=True)
    result = {"iterations": len(sps), "last_average_sps": sps[-1] if sps else None,
              "price_per_hour": round(PRICE_PER_HOUR, 4),
              "usd_per_million_steps": round(PRICE_PER_HOUR / (sps[-1] * 3600) * 1e6, 3) if sps else None}
    print(f"[BENCH] {result}", flush=True)
    return result


@app.function(cpu=CPU, memory=MEMORY_MIB, gpu=GPU, timeout=BENCH_TIMEOUT_S, volumes={REMOTE_RUNS: runs_volume})
def batched_bench(cells: list, epochs: list, iterations: int, warmup: int, tests: bool, name: str,
                  budget_s: float, price_per_hour: float) -> dict:
    """The batched pipeline on this container's GPU (docs/batched-pipeline/benchmark.md): first the CPU-exact gates
    of tools/tests/test_batched_combined.py and test_ragged_async.py (run-time selftests on Linux BLAS), then
    tools/batched/bench_combined.py --device cuda over `cells` once per epochs setting (0 = the recipe's target_kl).
    Results go to the Volume under bench_l4/; cells that would start after budget_s seconds are skipped. A cell
    CONFIG:N:S:E carries its own fixed epochs (0 = target_kl) and runs once, in the first `epochs` pass only."""
    t0 = time.time()
    _machine_report()
    for cmd in (["nvidia-smi"], ["python", "-c", "import torch; print('torch', torch.__version__, 'cuda',"
                                 " torch.cuda.is_available(), torch.cuda.get_device_name(0))"]):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=REMOTE_REPO)
        print(f"[L4BENCH] $ {' '.join(cmd[:2])}\n{(r.stdout + r.stderr).strip()}", flush=True)
    out_dir = Path(REMOTE_RUNS) / "bench_l4" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(FORCED_ENV)
    # Many JVMs starting at once in a container can collide on /tmp/hsperfdata (PIDs repeat across namespaces); the
    # JVM's warning then lands on stdout where py4j reads the gateway port (seen in the first L4 run).
    env.setdefault("POLYVISION_JVM_OPTS", "-XX:-UsePerfData")
    result = {"name": name, "tests": None, "runs": [], "skipped": []}
    if tests:
        tenv = dict(env, POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots", POLYVISION_RUN_JAVA_TESTS="1",
                    POLYVISION_RUN_BATCHED_EQUIV="1", CUDA_VISIBLE_DEVICES="")  # the gates are CPU-exact
        r = subprocess.run(["python", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                            "tools/tests/test_batched_combined.py", "tools/tests/test_ragged_async.py"],
                           cwd=REMOTE_REPO, env=tenv, capture_output=True, text=True, timeout=20 * 60)
        (out_dir / "gates.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-20000:])
        tail = "\n".join((r.stdout or "").strip().splitlines()[-25:])
        print(f"[L4BENCH] gates rc={r.returncode} ({time.time() - t0:.0f}s)\n{tail}", flush=True)
        result["tests"] = {"returncode": r.returncode, "tail": tail}
        runs_volume.commit()
    jsonl = out_dir / "results.jsonl"
    for i_e, e in enumerate(epochs):
        for cell in cells:
            own_epochs = cell.count(":") == 3
            if own_epochs and i_e:
                continue
            if time.time() - t0 > budget_s:
                result["skipped"].append(f"{cell}@E{e}")
                continue
            argv = ["python", "tools/batched/bench_combined.py", "--device", "cuda", "--cells", cell, "--repeats", "1",
                    "--iterations", str(iterations), "--warmup", str(warmup), "--load-limit", "1000",
                    "--out", str(jsonl), "--log-dir", str(out_dir / "logs")]
            if int(e) and not own_epochs:
                argv += ["--fixed-epochs", str(int(e))]
            t1 = time.time()
            cell_timeout = max(60.0, min(20 * 60.0, BENCH_TIMEOUT_S - 180 - (time.time() - t0)))
            try:
                r = subprocess.run(argv, cwd=REMOTE_REPO, env=env, capture_output=True, text=True,
                                   timeout=cell_timeout)
            except subprocess.TimeoutExpired as exc:  # keep the call (and the cells already done) alive
                r = subprocess.CompletedProcess(argv, -9, str(exc.stdout or ""), f"timeout after {cell_timeout:.0f}s")
            line = (r.stdout.strip().splitlines() or [""])[-1]
            print(f"[L4BENCH] {cell} epochs={'cell' if own_epochs else (e or 'target_kl')} rc={r.returncode} {time.time() - t1:.0f}s "
                  f"{line[:600]}{r.stderr[-1500:] if r.returncode else ''}", flush=True)
            result["runs"].append({"cell": cell, "epochs": e, "returncode": r.returncode, "s": round(time.time() - t1)})
            runs_volume.commit()
    if jsonl.exists():
        s = subprocess.run(["python", "tools/batched/bench_combined.py", "--summarize", str(jsonl), "--warmup",
                            str(warmup)], cwd=REMOTE_REPO, capture_output=True, text=True)
        result["summary"] = s.stdout + s.stderr
        (out_dir / "summary.md").write_text(result["summary"])
        print("[L4BENCH] summary\n" + result["summary"], flush=True)
    hours = (time.time() - t0) / 3600
    # the GPU is chosen on the launching machine (POLYAI_MODAL_GPU), so its price comes from there
    result["hours"], result["est_cost_usd"] = round(hours, 3), round(hours * price_per_hour, 3)
    runs_volume.commit()
    print(f"[L4BENCH] done in {hours:.2f} h, about ${result['est_cost_usd']:.2f}", flush=True)
    return result


# CPU only, small and short: a command (a pytest selection, a probe) on Linux x86 for the exactness dev loop.
DEV_CPU = min(16.0, float(os.environ.get("POLYAI_MODAL_DEV_CPU", "4")))           # at most ~$0.27 per 20-min call
DEV_MEMORY_MIB = int(min(32.0, float(os.environ.get("POLYAI_MODAL_DEV_MEM_GIB", "8"))) * 1024)
DEV_TIMEOUT_S = 20 * 60
DEV_PRICE_PER_HOUR = DEV_CPU * 0.0473 + (DEV_MEMORY_MIB / 1024) * 0.008


# A separate app: `modal run` builds the images of every function of the app it runs, and this one never needs the
# repository layer or the Java build of `image`.
dev_app = modal.App(APP_NAME + "-dev", image=dev_image)


@dev_app.function(cpu=DEV_CPU, memory=DEV_MEMORY_MIB, timeout=DEV_TIMEOUT_S, volumes={REMOTE_RUNS: runs_volume})
def dev_command(cmd: str, java: bool, budget_s: float, extra_env: dict) -> dict:
    """`cmd` (bash) in REMOTE_REPO on a copy of the mounted tree; runs/ is the Volume (no explicit commit, but Modal
    may persist writes at exit).
    java=True compiles pol_env/Tribes/out first (as the image build does)."""
    t0 = time.time()
    _machine_report()
    subprocess.run(f"cp -a {DEV_SRC}/. {REMOTE_REPO}/ && ln -sfn /opt/venv {REMOTE_REPO}/.venv", shell=True,
                   check=True)
    env = dict(os.environ)
    env.update(FORCED_ENV)
    env.setdefault("POLYVISION_JVM_OPTS", "-XX:-UsePerfData")
    env.update(extra_env)
    if java:
        j = _java_compile.split(" && ", 2)[2].split(" && test -f")[0]  # mkdir + javac
        r = subprocess.run(j, shell=True, cwd=REMOTE_REPO, capture_output=True, text=True)
        print(f"[DEV] javac rc={r.returncode} ({time.time() - t0:.0f}s) {r.stderr[-2000:]}", flush=True)
        if r.returncode != 0:   # do not run the command against a missing or partial out/
            return {"returncode": r.returncode, "output": "javac failed\n" + r.stdout[-20000:] + r.stderr[-20000:],
                    "minutes": round((time.time() - t0) / 60, 2)}
    # Its own process group, so a timeout kills pytest and the JVMs under bash too, not only bash.
    p = subprocess.Popen(["bash", "-c", cmd], cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        so, se = p.communicate(timeout=max(30.0, budget_s - (time.time() - t0)))
        out, rc = so + "\n--- stderr ---\n" + se[-20000:], p.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        so, se = p.communicate()
        out, rc = f"TIMEOUT after {budget_s}s\n{(so or '')[-20000:]}\n--- stderr ---\n{(se or '')[-5000:]}", -9
    hours = (time.time() - t0) / 3600
    print(f"[DEV] rc={rc} {hours * 60:.1f} min, about ${hours * DEV_PRICE_PER_HOUR:.3f}", flush=True)
    return {"returncode": rc, "output": out[-60000:], "minutes": round(hours * 60, 2)}


# --- local entrypoints ----------------------------------------------------------------------------------------------

INIT_1M = "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"


def read_env_file(path: str) -> dict:
    """KEY=VALUE pairs from a shell-style env file (`export A=1 B=2`, comments). $VAR and ${VAR} expand from keys
    already read and from HOME (/root in the container) only, never from this machine's environment."""
    out: dict = {}
    if not path:
        return out
    text = (REPO / path if not Path(path).is_absolute() else Path(path)).read_text()

    def expand(v: str) -> str:
        return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: out.get(m.group(1), "/root" if m.group(1) ==
                      "HOME" else ""), v)

    for raw in text.splitlines():
        line = raw.split(" #")[0].strip() if not raw.lstrip().startswith("#") else ""
        if not line:
            continue
        for tok in shlex.split(line):
            if tok == "export" or "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            out[k] = expand(v)
    return out


def parse_sets(sets: str) -> dict:
    """--sets "A=1,B=2" as a dict (for a value with a comma in it, use an env file)."""
    return dict(s.split("=", 1) for s in sets.split(",") if s.strip()) if sets else {}


def dividing_minibatch(batch: int, target: int = 512) -> int:
    """A minibatch size near `target` that divides the batch. ppo.py slices range(0, batch, batch // m), so a batch
    that m does not divide leaves a last minibatch of batch % m samples: with NUM_ENVS=14 (1792 steps, train.sh's
    default 512 gives m=3) that is one sample, whose advantage std is NaN, and the first update turns every weight
    into NaN. 14 envs -> 448 (4 minibatches)."""
    best = None
    for m in range(1, batch + 1):
        if batch % m == 0 and (best is None or abs(batch // m - target) < abs(best - target)):
            best = batch // m
    return best


def _launch_env(exp_name, total_timesteps, seed, recipe, env_file, sets, num_envs, save_every, init_from,
                torch_threads):
    env = {"RECIPE": recipe, "INIT_FROM": init_from, "LEAGUE_GLOB": init_from, "NUM_ENVS": str(num_envs),
           "SAVE_EVERY": str(save_every), "SEED": str(seed), "TORCH_THREADS": str(torch_threads)}
    env.update(read_env_file(env_file))
    env.update(parse_sets(sets))
    env.update({"EXP_NAME": exp_name, "TOTAL_TIMESTEPS": str(total_timesteps)})
    env.setdefault("MINIBATCH_SIZE", str(dividing_minibatch(int(env["NUM_ENVS"]) * int(env.get("NUM_STEPS", 128)))))
    if env.get("RECIPE") and not (REPO / env["RECIPE"]).is_file():
        raise SystemExit(f"RECIPE={env['RECIPE']} is not in the repository (it is uploaded from {REPO})")
    return _check_env(env)


@app.local_entrypoint()
def launch(exp_name: str, total_timesteps: int, seed: int = 2,
           recipe: str = "cluster/cloud/recipes/champion_polybots.env",
           env_file: str = "cluster/modal/allfeat_base.env", sets: str = "", num_envs: int = 14,
           save_every: int = 250000, init_from: str = INIT_1M, torch_threads: int = 4, hours: float = 5.75):
    """One call of at most 6 h. Run it again with the same --exp-name and --seed to resume."""
    env = _launch_env(exp_name, total_timesteps, seed, recipe, env_file, sets, num_envs, save_every, init_from,
                      torch_threads)
    print(f"[MODAL] {APP_NAME}: train {exp_name} for at most {hours} h at about ${PRICE_PER_HOUR:.2f}/h")
    print(train.remote(env, budget_s=hours * 3600))


@app.local_entrypoint()
def bench(num_envs: int = 14, seconds: int = 120, torch_threads: int = 4,
          recipe: str = "cluster/cloud/recipes/champion_polybots.env",
          env_file: str = "cluster/modal/allfeat_base.env", sets: str = "", init_from: str = INIT_1M):
    """2-minute steps/s benchmark of the run's settings (nothing is kept)."""
    env = _launch_env(f"bench_{_stamp()}", 100_000_000_000, 1, recipe, env_file, sets, num_envs, 100_000_000_000,
                      init_from, torch_threads)
    print(benchmark.remote(env, seconds=seconds))


@app.local_entrypoint()
def smoke(num_envs: int = 4, seconds: int = 150):
    """<= 3 minutes: engine build, Java, the champion's weights, train.sh and a save to the Volume."""
    env = _launch_env("modal_smoke", 100_000_000_000, 1, "cluster/cloud/recipes/champion_polybots.env",
                      "cluster/modal/allfeat_base.env", "", num_envs, 100_000_000_000, INIT_1M, 2)
    print(train.remote(env, budget_s=seconds))


@app.local_entrypoint()
def l4bench(cells: str = "async:32:1,lockstep:512:1,ragged:512:8,ragged_async:512:4,ragged_async:512:8",
            epochs: str = "3,0", iterations: int = 6, warmup: int = 2, tests: bool = True, name: str = "",
            minutes: float = 45):
    """The batched pipeline on a GPU: POLYAI_MODAL_GPU=L4 bash cluster/modal/run.sh l4bench (see batched_bench)."""
    if not GPU:
        raise SystemExit("set POLYAI_MODAL_GPU (e.g. L4) for l4bench")
    name = name or f"{GPU.lower()}_{_stamp()}"
    # cells start only within `minutes`; leave the last one (and the summary) room before the hard timeout
    minutes = min(float(minutes), BENCH_TIMEOUT_S / 60 - 4)
    print(f"[MODAL] l4bench {name} on {GPU} (cpu={CPU:g}, {MEMORY_MIB // 1024} GiB) at about ${PRICE_PER_HOUR:.2f}/h, "
          f"cells start within {minutes:g} min, hard timeout {BENCH_TIMEOUT_S // 60} min "
          f"(worst case about ${PRICE_PER_HOUR * BENCH_TIMEOUT_S / 3600:.2f})")
    res = batched_bench.remote([c for c in cells.split(",") if c], [int(e) for e in epochs.split(",")], iterations,
                               warmup, tests, name, minutes * 60, PRICE_PER_HOUR)
    print({k: v for k, v in res.items() if k != "summary"})
    print(res.get("summary", ""))


@dev_app.local_entrypoint()
def dev(cmd: str, java: bool = False, minutes: float = 10, env: str = ""):
    """A command on a small CPU container (POLYAI_MODAL_DEV_CPU cores, default 4; at most 20 min), e.g.
    POLYAI_MODAL_TORCH_INDEX=cu121 bash cluster/modal/run.sh dev --cmd "python -m pytest -q ..." [--java]."""
    if GPU:
        raise SystemExit("dev is CPU only: unset POLYAI_MODAL_GPU")
    minutes = min(float(minutes), DEV_TIMEOUT_S / 60 - 1)
    print(f"[MODAL] dev on cpu={DEV_CPU:g} torch index {TORCH_INDEX}, at most {minutes:g} min "
          f"(about ${DEV_PRICE_PER_HOUR * minutes / 60:.3f})")
    res = dev_command.remote(cmd, java, minutes * 60, _check_env(parse_sets(env)))
    print(res["output"])
    print(f"[MODAL] dev rc={res['returncode']} in {res['minutes']} min")
