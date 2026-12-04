#!/usr/bin/env bash
# One-shot setup for a machine that has nothing but Python and a network.
#
#   bash scripts/setup.sh              # detect hardware, pick the right build
#   bash scripts/setup.sh --cpu        # force the CPU build
#   bash scripts/setup.sh --no-venv    # install into the current environment
#   bash scripts/setup.sh --skip-tests
#
# You do NOT need the CUDA toolkit or cuDNN installed. The PyTorch wheel bundles both.
# The only thing that must come from NVIDIA is the GPU driver.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=".venv"; FORCE_CPU=0; USE_VENV=1; RUN_TESTS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) FORCE_CPU=1; shift ;;
    --venv) VENV="$2"; shift 2 ;;
    --no-venv) USE_VENV=0; shift ;;
    --skip-tests) RUN_TESTS=0; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }
warn() { printf '   \033[33m! %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------- 1. python --
say "Python"
command -v python3 >/dev/null || { echo "python3 not found. Install Python 3.9 or newer." >&2; exit 1; }
PY_OK=$(python3 -c 'import sys; print(1 if sys.version_info[:2] >= (3,9) else 0)')
note "$(python3 --version) at $(command -v python3)"
if [[ "$PY_OK" != "1" ]]; then
  echo "   Python 3.9 or newer is required." >&2
  echo "   Debian/Ubuntu: sudo apt install python3 python3-venv python3-pip" >&2
  echo "   Fedora:        sudo dnf install python3 python3-pip" >&2
  echo "   macOS:         brew install python@3.12" >&2
  exit 1
fi
command -v curl >/dev/null || command -v wget >/dev/null || \
  warn "neither curl nor wget found; scripts/download.sh will not work"

# ------------------------------------------------------------- 2. free disk --
say "Disk space"
AVAIL_MB=$(df -Pm . | awk 'NR==2 {print $4}')
note "${AVAIL_MB} MB free here"
if [[ "${AVAIL_MB:-0}" -lt 4000 ]]; then
  warn "under 4 GB free. PyTorch alone is ~2.5 GB (CUDA build) or ~200 MB (CPU build)."
fi

# ------------------------------------------------------- 3. NVIDIA driver? --
say "GPU and NVIDIA driver"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
MODE="cpu"

driver_help() {
  cat <<'HELP'
   No usable NVIDIA driver was found. The project will install the CPU build and
   still run (2,171 short sequences: minutes, not hours).

   To use a GPU later, install the driver only. Not the CUDA toolkit, not cuDNN.
     Ubuntu/Debian : sudo ubuntu-drivers autoinstall      (or: sudo apt install nvidia-driver-550)
     Fedora        : sudo dnf install akmod-nvidia
     Arch          : sudo pacman -S nvidia
     WSL2          : install the driver on Windows, not inside WSL
     Windows       : https://www.nvidia.com/Download/index.aspx
   Reboot, check with `nvidia-smi`, then re-run this script.
HELP
}

if [[ "$FORCE_CPU" -eq 1 ]]; then
  note "CPU build requested with --cpu"
elif ! command -v nvidia-smi >/dev/null 2>&1; then
  warn "nvidia-smi not found"
  driver_help
elif ! nvidia-smi -L >/dev/null 2>&1; then
  warn "nvidia-smi is present but no GPU responds (driver not loaded?)"
  driver_help
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read -r line; do note "$line"; done
  DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  DRIVER_MAJOR="${DRIVER%%.*}"
  VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  note "driver ${DRIVER}, ${VRAM_MB} MB of video memory"
  # CUDA 12.x wheels need driver >= 525.60.13 on Linux; CUDA 11.8 needs >= 450.80.02.
  if   [[ "${DRIVER_MAJOR:-0}" -ge 525 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu128"; MODE="cu128"
    note "driver is new enough for the CUDA 12.8 build"
  elif [[ "${DRIVER_MAJOR:-0}" -ge 450 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"; MODE="cu118"
    warn "driver ${DRIVER} is older than 525; falling back to the CUDA 11.8 build"
  else
    warn "driver ${DRIVER} is too old for any current CUDA build; using CPU"
    note "update the driver (see above) and re-run to get the GPU build"
  fi
  if [[ "${VRAM_MB:-0}" -lt 2000 && "$MODE" != "cpu" ]]; then
    warn "under 2 GB of video memory: keep the default 35M model, or use --cpu"
  fi
fi
note "install target: ${MODE}"

# ------------------------------------------------------------ 4. environment --
if [[ "$USE_VENV" -eq 1 ]]; then
  say "Virtual environment"
  if [[ ! -d "$VENV" ]]; then
    python3 -m venv "$VENV" 2>/dev/null || {
      echo "   venv failed. Debian/Ubuntu needs: sudo apt install python3-venv" >&2; exit 1; }
    note "created $VENV"
  else
    note "reusing $VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
else
  say "Using the current environment (--no-venv)"
fi
python -m pip install --quiet --upgrade pip wheel

say "Installing PyTorch (${MODE})"
note "this is the big one: ~2.5 GB for a CUDA build, ~200 MB for CPU"
python -m pip install --quiet torch --index-url "$TORCH_INDEX"

say "Installing the remaining dependencies"
python -m pip install --quiet -r requirements.txt

# ---------------------------------------------------------------- 5. verify --
say "Verifying the install"
python - <<'PY'
import sys
import torch
print(f"   torch            {torch.__version__}")
print(f"   built for CUDA   {torch.version.cuda or 'CPU-only build'}")
print(f"   GPU usable       {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   cuDNN            {torch.backends.cudnn.version()}  (bundled with the wheel)")
    print(f"   device           {torch.cuda.get_device_name(0)}")
    a = torch.randn(256, 256, device="cuda")
    assert torch.allclose(a @ torch.eye(256, device="cuda"), a, atol=1e-3)
    print("   matmul           ok")
    torch.nn.Conv1d(4, 8, 3).cuda()(torch.randn(2, 4, 32, device="cuda"))
    print("   cuDNN conv       ok")
elif torch.version.cuda:
    print("   A CUDA build is installed but no GPU answers.")
    print("   Usually the driver is older than the build. Run nvidia-smi.")
    print("   The project still works: it falls back to CPU by itself.")
else:
    print("   CPU build: fine for this project, just slower.")
for mod in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "yaml", "transformers"):
    __import__(mod)
print("   dependencies     ok")
PY

say "Downloading the dataset and the model"
bash scripts/download.sh

if [[ "$RUN_TESTS" -eq 1 ]]; then
  say "Tests"
  python -m pytest tests -q
fi

say "Ready"
cat <<MSG
   ${USE_VENV:+source $VENV/bin/activate}
   python -m hivdr --check     # environment and data, no training
   python -m hivdr             # the full comparison, results in results/
MSG
