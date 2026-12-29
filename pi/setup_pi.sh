#!/usr/bin/env bash
# Raspberry Pi OS 64-bit (Bookworm) par CCTV ka ek-baar setup.
#   bash pi/setup_pi.sh
set -euo pipefail
cd "$(dirname "$0")/.."        # project root par jao

echo "== 1. System packages =="
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential ffmpeg python3-picamera2

echo "== 2. Python venv (--system-site-packages: apt wala picamera2 dikhe) =="
python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel
pip install cython numpy                 # insightface build ke liye
pip install -r requirements-pi.txt

echo "== 3. Models =="
python -m tools.download_models || true

echo "== 4. Config & folders =="
if [ ! -f .env ]; then
    cp .env.example .env
    echo ".env bana diya. Isme CCTV_PASS, camera source aur Telegram (optional) bharein."
fi
mkdir -p outputs/recordings

echo "== 5. Check =="
python -m tools.check_setup || true

echo ""
echo "Setup complete. Ab: nano .env   phir chalayein: bash pi/run_cctv.sh"
