#!/usr/bin/env bash
# One-time CCTV setup on 64-bit Raspberry Pi OS (Bookworm).
#   bash pi/setup_pi.sh
set -euo pipefail
cd "$(dirname "$0")/.."        # go to the project root

echo "== 1. System packages =="
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential ffmpeg python3-picamera2

echo "== 2. Python venv (--system-site-packages: exposes apt-installed picamera2) ==" 
python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel
pip install cython numpy                 # required to build insightface
pip install -r requirements-pi.txt

echo "== 3. Models =="
python -m tools.download_models || true

echo "== 4. Config & folders =="
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env. Set CCTV_PASS, the camera source, and Telegram (optional)."
fi
mkdir -p outputs/recordings

echo "== 5. Check =="
python -m tools.check_setup || true

echo ""
echo "Setup complete. Now run: nano .env, then bash pi/run_cctv.sh"
