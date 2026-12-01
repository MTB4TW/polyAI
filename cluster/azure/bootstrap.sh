#!/usr/bin/env bash
# ==============================================================================
# Set up a fresh Ubuntu 22.04 VM for polybots training (docs/azure.md, step 3). Run on the VM, from the repo:
#
#   bash cluster/azure/bootstrap.sh
#
# Installs: system packages, JDK 11 (each env worker runs the Tribes wrapper once, for its action catalog),
# Python 3.12 (deadsnakes) with .venv, the CUDA build of PyTorch that matches the driver (CPU build without a
# GPU), the requirements, polybots-engine 0.2.0 built from its reviewed tag, the Azure CLI (for finish.sh's
# deallocation through the VM's managed identity), and compiles the Java engine. Idempotent: rerun after a
# failure. Stores no credentials; run `wandb login` yourself afterwards (docs/azure.md, step 4).
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$PWD"
ENGINE_TAG="${ENGINE_TAG:-v0.2.0}"
ENGINE_URL="${ENGINE_URL:-https://github.com/polybots-dev/polybots-engine}"

echo "==> system packages"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q git tmux build-essential pkg-config curl jq rsync \
    openjdk-11-jdk-headless software-properties-common ca-certificates
if ! command -v python3.12 >/dev/null; then
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12 python3.12-venv python3.12-dev
fi
if ! command -v az >/dev/null; then
    # Microsoft's packaged installer for Debian/Ubuntu (adds its apt repository).
    curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
fi

echo "==> Java engine (JDK 11)"
JAVA11=$(ls -d /usr/lib/jvm/java-11-openjdk-*/bin | head -n 1)
export PATH="$JAVA11:$PATH"
javac -version
mkdir -p pol_env/Tribes/out
javac -nowarn -cp pol_env/Tribes/lib/json.jar -d pol_env/Tribes/out -sourcepath pol_env/Tribes/src \
    $(find pol_env/Tribes/src -name '*.java') 2>&1 | grep -v "^Note:" || true
grep -q "java-11-openjdk" "$HOME/.bashrc" || echo "export PATH=$JAVA11:\$PATH" >> "$HOME/.bashrc"

echo "==> Python venv"
[ -x .venv/bin/python ] || python3.12 -m venv .venv
.venv/bin/pip install -q --upgrade pip wheel
# PyTorch: the CUDA wheel the driver supports (nvidia-smi's "CUDA Version" is the newest the driver can run).
TORCH_INDEX=https://download.pytorch.org/whl/cpu
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    CUDA_MAX=$(nvidia-smi | grep -Eo "CUDA Version: [0-9]+\.[0-9]+" | grep -Eo "[0-9]+\.[0-9]+")
    case "$CUDA_MAX" in
        12.[89]*|1[3-9].*) TORCH_INDEX=https://download.pytorch.org/whl/cu128;;
        12.[67]*) TORCH_INDEX=https://download.pytorch.org/whl/cu126;;
        12.[45]*) TORCH_INDEX=https://download.pytorch.org/whl/cu124;;
        *) TORCH_INDEX=https://download.pytorch.org/whl/cu121;;
    esac
    echo "driver supports CUDA $CUDA_MAX -> $TORCH_INDEX"
fi
.venv/bin/pip install -q torch --index-url "$TORCH_INDEX"
.venv/bin/pip install -q -r cluster/requirements-linux.txt

echo "==> polybots-engine $ENGINE_TAG (Rust, from the reviewed tag)"
if ! .venv/bin/python -c "import engine_fast" 2>/dev/null; then
    if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
    fi
    [ -d "$HOME/polybots-engine" ] || git clone "$ENGINE_URL" "$HOME/polybots-engine"
    git -C "$HOME/polybots-engine" fetch --tags -q && git -C "$HOME/polybots-engine" checkout -q "$ENGINE_TAG"
    (cd "$HOME/polybots-engine/python" && PATH="$HOME/.cargo/bin:$PATH" "$REPO/.venv/bin/pip" install -q .)
fi

echo "==> checks"
.venv/bin/python - <<'EOF'
import engine_fast as e, numpy, torch
e.Batch(games=1, size=11)
print("engine_fast", e.RULES, "numpy", numpy.__version__, "torch", torch.__version__,
      "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
echo "CPUs: $(nproc)  memory: $(free -g | awk '/Mem:/ {print $2}') GB  disk free: $(df -h . | awk 'NR==2 {print $4}')"
echo
echo "Bootstrap done. Next (docs/azure.md, step 4): copy the starting checkpoint to runs/init/, then wandb login."
