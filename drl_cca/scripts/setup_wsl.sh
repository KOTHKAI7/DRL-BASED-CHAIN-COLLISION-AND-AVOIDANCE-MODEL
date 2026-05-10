#!/bin/bash
# setup_wsl.sh - Automated WSL2 Ubuntu 24.04 Setup for DRL-CCA

set -e

echo "================================================================="
echo " DRL-CCA WSL2 Setup Automation (Ubuntu 24.04)                    "
echo "================================================================="

# 2. apt installations handled externally as root to prevent sudo prompt hanging

# Export SUMO_HOME if not already in bashrc
export SUMO_HOME=/usr/share/sumo
if ! grep -q "SUMO_HOME" ~/.bashrc; then
    echo "export SUMO_HOME=/usr/share/sumo" >> ~/.bashrc
    echo "Added SUMO_HOME to ~/.bashrc"
fi

# Validate SUMO_HOME path exists and sumo binary works
if [ ! -d "$SUMO_HOME" ]; then
    echo "ERROR: SUMO_HOME=$SUMO_HOME does not exist. SUMO installation failed."
    exit 1
fi
if ! command -v sumo &>/dev/null; then
    echo "ERROR: 'sumo' binary not found on PATH. Check installation."
    exit 1
fi
SUMO_VER=$(sumo --version 2>&1 | head -1)
echo "SUMO OK: $SUMO_VER"
echo "SUMO_HOME=$SUMO_HOME"

# 3. Setting up Python Virtual Environment
echo "[3/4] Creating python virtual environment 'drl_cca_env'..."
if [ ! -d "$HOME/drl_cca_env" ]; then
    python3 -m venv $HOME/drl_cca_env
fi

# Ensure pip is up to date
$HOME/drl_cca_env/bin/pip install --upgrade pip

# 4. Installing Python Dependencies
echo "[4/4] Installing Python packages (PyTorch, TensorFlow, SIONNA)..."
# PyTorch with CUDA 12.1
$HOME/drl_cca_env/bin/pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121

# TensorFlow (required for SIONNA)
$HOME/drl_cca_env/bin/pip install tensorflow==2.16.1

# SIONNA, RL, and SUMO python APIs
# NOTE ISS-04: Pinning SIONNA to 0.19.1 (not 0.17 as in original SRS) because
# envs/channel.py uses TDL + RicianBlockFading API from 0.19.x. See requirements.txt.
# Also using --no-deps for sionna because it asks for tensorflow<2.16 which fails on Py 3.12.
$HOME/drl_cca_env/bin/pip install --no-deps sionna==0.19.1
$HOME/drl_cca_env/bin/pip install stable-baselines3==2.3.2 gymnasium==0.29.1 traci==1.20.0 sumolib==1.20.0
$HOME/drl_cca_env/bin/pip install numpy==1.26.4 pandas==2.2.2 pyyaml==6.0.1 matplotlib==3.9.0 scipy==1.13.0 tqdm==4.66.4

echo "================================================================="
echo " Setup Complete! "
echo " Please run: source ~/drl_cca_env/bin/activate "
echo "================================================================="

# Quick GPU validation
echo "Running quick GPU validation..."
$HOME/drl_cca_env/bin/python3 -c "import torch; print(f'PyTorch CUDA Available: {torch.cuda.is_available()}')"
$HOME/drl_cca_env/bin/python3 -c "import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; import tensorflow as tf; print(f'TensorFlow GPUs: {len(tf.config.list_physical_devices(\"GPU\"))}')"
