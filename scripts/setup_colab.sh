#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "============================================================"
echo "  Qwen3-TTS Production Runtime - Colab & Linux Setup"
echo "  Project: ${PROJECT_DIR}"
echo "============================================================"

# 1. System audio & runtime dependencies
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/4] Installing system dependencies (sox, ffmpeg, libsndfile1)..."
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq sox libsox-fmt-all ffmpeg libsndfile1 curl >/dev/null
else
  echo "[1/4] Skipping apt-get (non-Debian environment)."
fi

# 2. Install cloudflared for zero-config HTTPS API URL from Colab
echo "[2/4] Checking cloudflared binary..."
if ! command -v cloudflared >/dev/null 2>&1; then
  ARCH="$(uname -m)"
  case "${ARCH}" in
    x86_64|amd64) CF_BIN="cloudflared-linux-amd64" ;;
    aarch64|arm64) CF_BIN="cloudflared-linux-arm64" ;;
    *) CF_BIN="cloudflared-linux-amd64" ;;
  esac
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/${CF_BIN}" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
  echo "      Installed cloudflared: $(cloudflared --version | head -n 1)"
else
  echo "      cloudflared already installed: $(cloudflared --version | head -n 1)"
fi

# 3. Install Python dependencies
echo "[3/4] Installing Python packages from requirements.txt..."
python3 -m pip install -q --upgrade pip
python3 -m pip install -q -r "${PROJECT_DIR}/requirements.txt"
python3 -c "import openvoice.models, openvoice.mel_processing, openvoice.utils" 2>/dev/null || \
  python3 -m pip install -q --no-deps git+https://github.com/myshell-ai/OpenVoice.git

# 4. Optional FlashAttention 2 for Ampere+ GPUs (L4 / A100 / RTX 30xx+)
echo "[4/4] Checking GPU compute capability for FlashAttention 2..."
if [[ "${INSTALL_FLASH_ATTN:-0}" == "1" ]]; then
  python3 - <<'PY'
import subprocess, sys, torch
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    print(f"      Detected GPU: {name} (sm_{major}{minor})")
    if major >= 8:
        print("      Installing flash-attn (this may take a few minutes)...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"], check=False)
    else:
        print("      GPU compute capability < 8.0 (e.g., T4); using PyTorch SDPA instead of FlashAttention 2.")
else:
    print("      No CUDA GPU detected; skipping flash-attn.")
PY
else
  echo "      Skipping flash-attn build (PyTorch SDPA is used automatically; set INSTALL_FLASH_ATTN=1 on A100/L4 if desired)."
fi

# Create .env from .env.example if missing
if [[ ! -f "${PROJECT_DIR}/.env" && -f "${PROJECT_DIR}/.env.example" ]]; then
  cp "${PROJECT_DIR}/.env.example" "${PROJECT_DIR}/.env"
  echo "      Created default ${PROJECT_DIR}/.env"
fi

# Keep Colab Notebooks/tts-runtime.ipynb in sync with colab_launcher.ipynb
if [[ -f "${PROJECT_DIR}/scripts/sync_notebook.py" ]]; then
  python3 "${PROJECT_DIR}/scripts/sync_notebook.py" --once || true
fi

echo ""
echo "Setup complete! Launch server + public API URL with:"
echo "  python3 ${PROJECT_DIR}/scripts/colab_launch.py"
