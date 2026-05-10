#!/bin/bash
# test_channel_import.sh — quick channel.py import smoke test
source ~/drl_cca_env/bin/activate
export SUMO_HOME=/usr/share/sumo
export TF_CPP_MIN_LOG_LEVEL=3
cd '/mnt/c/Users/Asus/OneDrive/Desktop/minor project/implementation/drl_cca'
python -c "from envs.channel import SionnaV2VChannel; print('channel.py OK')"
