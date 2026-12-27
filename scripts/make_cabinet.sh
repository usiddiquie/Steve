#!/usr/bin/env bash
# The cabinet's URDF and USD (assets/cabinet/, not committed): run after a change of source/steve_il/envs/cabinet.py
set -euo pipefail
cd "$(dirname "$0")/.."
PY="taskset -c 16-31 $HOME/isaac/envs/env_a2world/bin/python"
mkdir -p assets/cabinet
$PY source/steve_il/envs/cabinet.py assets/cabinet/cabinet.urdf
OMNI_KIT_ACCEPT_EULA=YES $PY scripts/convert_urdf.py --headless --urdf assets/cabinet/cabinet.urdf --usd assets/cabinet/usd/cabinet.usd
