#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This project must be set up inside WSL2 Ubuntu/Linux." >&2
  exit 1
fi

if [[ "$PROJECT_ROOT" == /mnt/* ]]; then
  echo "Project root is under /mnt. Move it into the WSL filesystem before setup." >&2
  echo "Current root: $PROJECT_ROOT" >&2
  exit 1
fi

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "python3.11 is required but not installed." >&2
  exit 1
fi

if ! command -v sumo >/dev/null 2>&1; then
  echo "SUMO is required inside WSL but was not found in PATH." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found inside WSL. GPU passthrough is not available." >&2
  exit 1
fi

export SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
if [[ ! -d "$SUMO_HOME" ]]; then
  echo "SUMO_HOME is not valid: $SUMO_HOME" >&2
  exit 1
fi

if [[ -d /usr/lib/wsl/lib ]]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
  if [[ -z "${DRJIT_LIBOPTIX_PATH:-}" ]]; then
    if [[ -e /usr/lib/wsl/lib/libnvoptix.so.1 ]]; then
      export DRJIT_LIBOPTIX_PATH=/usr/lib/wsl/lib/libnvoptix.so.1
    elif [[ -e /usr/lib/wsl/lib/libnvoptix_loader.so.1 ]]; then
      export DRJIT_LIBOPTIX_PATH=/usr/lib/wsl/lib/libnvoptix_loader.so.1
    fi
  fi
fi

VENV_DIR="${PROJECT_ROOT}/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
  python3.11 -m venv "$VENV_DIR"
fi

source "${VENV_DIR}/bin/activate"
python --version
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r "${PROJECT_ROOT}/requirements.txt"

echo "WSL environment ready."
echo "Project root: $PROJECT_ROOT"
echo "Virtualenv: $VENV_DIR"
echo "SUMO_HOME: $SUMO_HOME"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-}"
echo "DRJIT_LIBOPTIX_PATH: ${DRJIT_LIBOPTIX_PATH:-unset}"
