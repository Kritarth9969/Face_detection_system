<div align="center">

# 📹 Raspberry Pi CCTV

### Face ID · Live Stream · Auto Recording · Telegram Alerts

[![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-4%20%7C%205-C51A4A?logo=raspberrypi&logoColor=white)](#)
[![OS](https://img.shields.io/badge/OS-64--bit%20Bookworm-A22846)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![Mode](https://img.shields.io/badge/Mode-Headless-success)](#)

**Headless face detection + ID, live stream, recording when a face appears, Telegram alerts, and auto-start on boot.**

[Hardware](#-hardware) · [Quick start](#-quick-start) · [Camera](#-camera-options) · [Auto-start](#-auto-start-on-boot) · [Tuning](#-performance-tuning) · [Troubleshooting](#-troubleshooting) · [Security](#-security)

</div>

---

## 🧰 Hardware

| Part | Recommended |
|---|---|
| 🧠 **Board** | Raspberry Pi 5 (best) or Pi 4 (4 GB+) |
| 💿 **OS** | 64-bit Raspberry Pi OS (**Bookworm**) |
| 📷 **Camera** | Pi Camera Module 3, **or** USB webcam, **or** RTSP IP camera |
| 🔌 **Power** | Official 5V adapter (Pi 5: **5 A**, Pi 4: **3 A**) |
| 🌬️ **Cooling** | Fan-equipped case |
| 💾 **Storage** | 64 GB+ SD card, **or** SSD (SSD is better for recordings) |

---

## 🚀 Quick start

```bash
cd face_detection_project
bash pi/setup_pi.sh          # packages, venv, models, .env
nano .env                    # CCTV_CAMERA, CCTV_PASS, Telegram (optional)
bash pi/run_cctv.sh          # test run
```

🌐 **Open in a browser:** `http://<pi-ip>:8000`
🔑 **Login:** `CCTV_USER` / `CCTV_PASS`

---

## 🎥 Camera options

Set `CCTV_CAMERA` in `.env`:

| Value | Meaning |
|:--|---|
| `picam` | 🍓 Pi Camera Module |
| `0` | 🎦 USB webcam |
| `rtsp://user:pass@ip:554/stream1` | 🏠 IP / CCTV camera |

You can also pass it from the command line:
```bash
.venv/bin/python -m pi.cctv_main --camera rtsp://...
```

---

## ⏰ Auto-start on boot

```bash
sudo cp pi/cctv.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cctv
journalctl -u cctv -f        # live logs
```

---

## 🗂️ Project files

| Folder / File | Purpose | Runs on Pi? |
|---|---|:-:|
| `config.py` | CCTV settings (root) | ✅ |
| `core/` | detector, recognizer, identity, pipeline, utils | ✅ (also used on PC) |
| `cctv/` | camera, recorder, stream_server, notifier | ✅ |
| `pi/` | `cctv_main.py`, `setup_pi.sh`, `run_cctv.sh`, `cctv.service` | ✅ |
| `pc/` | `webcam_detect.py`, `video_detect.py` (display-enabled) | ❌ |
| `tools/` | `download_models.py`, `check_setup.py` | ✅ |
| `requirements-pi.txt` | Pi dependencies | ✅ |
| `.env.example` | secrets template | ✅ |

---

## ⚡ Performance tuning

| Problem | Fix |
|---|---|
| 🐢 Low FPS | Increase `CCTV_DETECT_EVERY_N` in `config.py` (`3` → `5`), or set `CCTV_DET_SIZE` to `320` |
| 📶 Stream is laggy | Set `CAMERA_FPS` to `10` and `STREAM_JPEG_QUALITY` to `60` |

---

## 🛠️ Troubleshooting

<details>
<summary><b>❌ <code>insightface</code> installation fails</b></summary>

```bash
pip install cython
pip install -r requirements-pi.txt
```
</details>

<details>
<summary><b>❌ <code>picamera2</code> not found</b></summary>

The venv should use `--system-site-packages` (`setup_pi.sh` does this).
Check:
```bash
sudo apt install python3-picamera2
```
</details>

<details>
<summary><b>❌ No frame arrives from RTSP</b></summary>

Test the URL in **VLC** first. URL-encode special characters (`@`, `#`, `%`, etc.).
</details>

<details>
<summary><b>🔥 Pi is overheating</b></summary>

Install a fan and check the temperature:
```bash
vcgencmd measure_temp
```
</details>

---

## 🔐 Security

> ⚠️ **This is a privacy-sensitive system. Follow these safeguards.**

- 🔑 Change `CCTV_PASS`.
- 🚫 Do not configure **port forwarding** on the router. Use **Tailscale** or **WireGuard** for remote access.
- 🗝️ Disable SSH password login and use an **SSH key**.
- 🗃️ `persons_edgeface_xxs.json` and recordings are privacy-sensitive. Do not share them.

---

<div align="center">

**Made for 🏠 safety · Do not store faces without consent.**

</div>