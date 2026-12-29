# Raspberry Pi CCTV (Face ID)

Headless face detection + ID, live stream, chehra dikhne par recording, Telegram alert, aur boot par auto-start.

## Hardware
- Raspberry Pi 5 (best) ya Pi 4 (4GB+), 64-bit Raspberry Pi OS (Bookworm)
- Pi Camera Module 3, ya USB webcam, ya RTSP IP camera
- Official 5V adapter (Pi 5: 5A, Pi 4: 3A), fan wala case
- 64GB+ SD ya SSD (recording ke liye SSD better)

## Quick start
```bash
cd face_detection_project
bash pi/setup_pi.sh          # packages, venv, models, .env
nano .env                    # CCTV_CAMERA, CCTV_PASS, Telegram (optional)
bash pi/run_cctv.sh          # test run
```
Browser: `http://<pi-ip>:8000` (login: CCTV_USER / CCTV_PASS)

Boot par auto-start:
```bash
sudo cp pi/cctv.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cctv
journalctl -u cctv -f
```

## Camera options (`.env` me `CCTV_CAMERA`)
| Value | Matlab |
|---|---|
| `picam` | Pi Camera Module |
| `0` | USB webcam |
| `rtsp://user:pass@ip:554/stream1` | IP/CCTV camera |

Command line se: `.venv/bin/python -m pi.cctv_main --camera rtsp://...`

## Folder ke hisaab se files
- `config.py` (root): CCTV settings
- `core/`: detector, recognizer, identity, pipeline, utils (PC aur Pi dono use karte hain)
- `cctv/`: camera, recorder, stream_server, notifier (sirf Pi CCTV)
- `pi/`: cctv_main.py, setup_pi.sh, run_cctv.sh, cctv.service
- `pc/`: webcam_detect.py, video_detect.py (display wale, Pi par nahi chalenge)
- `tools/`: download_models.py, check_setup.py
- `requirements-pi.txt`, `.env.example`: Pi ke liye

## Performance tuning
- FPS kam ho to `config.py` me `CCTV_DETECT_EVERY_N` badhayein (3 -> 5), ya `CCTV_DET_SIZE` 320 karein.
- Stream laggy ho to `CAMERA_FPS` 10 aur `STREAM_JPEG_QUALITY` 60 karein.

## Troubleshooting
- `insightface` install fail: `pip install cython` chalayein, phir `pip install -r requirements-pi.txt`.
- `picamera2` not found: venv `--system-site-packages` se bana ho (setup_pi.sh ye karta hai). `sudo apt install python3-picamera2` check karein.
- RTSP par frame nahi: URL pehle VLC me test karein; special characters URL-encode karein.
- Pi garam: fan lagayein, `vcgencmd measure_temp` se dekhein.

## Security
- `CCTV_PASS` zaroor badlein. Router par port forward na karein, bahar se dekhne ke liye Tailscale/WireGuard.
- SSH password band karke SSH key use karein.
- `persons_edgeface_xxs.json` aur recordings privacy-sensitive hain.
