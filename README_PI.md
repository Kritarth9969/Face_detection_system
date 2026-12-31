<div align="center">

# 📹 Raspberry Pi CCTV

### Face ID · Live Stream · Auto Recording · Telegram Alerts

[![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-4%20%7C%205-C51A4A?logo=raspberrypi&logoColor=white)](#)
[![OS](https://img.shields.io/badge/OS-64--bit%20Bookworm-A22846)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![Mode](https://img.shields.io/badge/Mode-Headless-success)](#)

**Headless face detection + ID, live stream, chehra dikhne par recording, Telegram alert, aur boot par auto-start.**

[Hardware](#-hardware) · [Quick start](#-quick-start) · [Camera](#-camera-options) · [Auto-start](#-auto-start-on-boot) · [Tuning](#-performance-tuning) · [Troubleshooting](#-troubleshooting) · [Security](#-security)

</div>

---

## 🧰 Hardware

| Part | Recommended |
|---|---|
| 🧠 **Board** | Raspberry Pi 5 (best) ya Pi 4 (4 GB+) |
| 💿 **OS** | 64-bit Raspberry Pi OS (**Bookworm**) |
| 📷 **Camera** | Pi Camera Module 3, **ya** USB webcam, **ya** RTSP IP camera |
| 🔌 **Power** | Official 5V adapter (Pi 5: **5 A**, Pi 4: **3 A**) |
| 🌬️ **Cooling** | Fan wala case |
| 💾 **Storage** | 64 GB+ SD card, **ya** SSD (recording ke liye SSD behtar) |

---

## 🚀 Quick start

```bash
cd face_detection_project
bash pi/setup_pi.sh          # packages, venv, models, .env
nano .env                    # CCTV_CAMERA, CCTV_PASS, Telegram (optional)
bash pi/run_cctv.sh          # test run
```

🌐 **Browser mein kholein:** `http://<pi-ip>:8000`
🔑 **Login:** `CCTV_USER` / `CCTV_PASS`

---

## 🎥 Camera options

`.env` mein `CCTV_CAMERA` set karein:

| Value | Matlab |
|:--|---|
| `picam` | 🍓 Pi Camera Module |
| `0` | 🎦 USB webcam |
| `rtsp://user:pass@ip:554/stream1` | 🏠 IP / CCTV camera |

Command line se bhi de sakte hain:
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

| Folder / File | Kaam | Pi par chalta hai? |
|---|---|:-:|
| `config.py` | CCTV settings (root) | ✅ |
| `core/` | detector, recognizer, identity, pipeline, utils | ✅ (PC bhi use karta hai) |
| `cctv/` | camera, recorder, stream_server, notifier | ✅ |
| `pi/` | `cctv_main.py`, `setup_pi.sh`, `run_cctv.sh`, `cctv.service` | ✅ |
| `pc/` | `webcam_detect.py`, `video_detect.py` (display wale) | ❌ |
| `tools/` | `download_models.py`, `check_setup.py` | ✅ |
| `requirements-pi.txt` | Pi ki dependencies | ✅ |
| `.env.example` | secrets ka template | ✅ |

---

## ⚡ Performance tuning

| Problem | Fix |
|---|---|
| 🐢 FPS kam hai | `config.py` mein `CCTV_DETECT_EVERY_N` badhayein (`3` → `5`), ya `CCTV_DET_SIZE` ko `320` karein |
| 📶 Stream laggy hai | `CAMERA_FPS` ko `10` aur `STREAM_JPEG_QUALITY` ko `60` karein |

---

## 🛠️ Troubleshooting

<details>
<summary><b>❌ <code>insightface</code> install fail ho raha hai</b></summary>

```bash
pip install cython
pip install -r requirements-pi.txt
```
</details>

<details>
<summary><b>❌ <code>picamera2</code> not found</b></summary>

Venv `--system-site-packages` ke saath bana hona chahiye (`setup_pi.sh` ye karta hai).
Check karein:
```bash
sudo apt install python3-picamera2
```
</details>

<details>
<summary><b>❌ RTSP par frame nahi aa raha</b></summary>

Pehle URL ko **VLC** mein test karein. Special characters (`@`, `#`, `%` wagaira) ko URL-encode karein.
</details>

<details>
<summary><b>🔥 Pi garam ho raha hai</b></summary>

Fan lagayein aur temperature check karein:
```bash
vcgencmd measure_temp
```
</details>

---

## 🔐 Security

> ⚠️ **Ye privacy-sensitive system hai. Inhe zaroor follow karein.**

- 🔑 `CCTV_PASS` zaroor badlein.
- 🚫 Router par **port forward na karein**. Bahar se dekhne ke liye **Tailscale** ya **WireGuard** use karein.
- 🗝️ SSH password band karke **SSH key** use karein.
- 🗃️ `persons_edgeface_xxs.json` aur recordings privacy-sensitive hain. Inhe share na karein.

---

<div align="center">

**Made for 🏠 safety · Consent ke bina chehre store na karein.**

</div>