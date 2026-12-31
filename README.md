<div align="center">

# 🎯 Face ID Project

### SCRFD + EdgeFace · Ek chehra, ek hi ID

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![ONNX](https://img.shields.io/badge/Runtime-ONNX-005CED?logo=onnx&logoColor=white)](#)
[![Platform](https://img.shields.io/badge/Platform-PC%20%7C%20Raspberry%20Pi-C51A4A?logo=raspberrypi&logoColor=white)](#)
[![License](https://img.shields.io/badge/License-Add%20yours-lightgrey)](#)

**Webcam, recorded video ya Raspberry Pi CCTV, har jagah ek hi chehre ko ek hi ID milti hai.**

[Features](#-features) · [Pipeline](#-how-it-works) · [Setup](#-setup) · [Run](#-run) · [Tuning](#-threshold-tuning) · [Tests](#-tests)

</div>

---

## ✨ Features

| | Feature | Kya karta hai |
|:-:|---|---|
| 🔍 | **SCRFD detection** | Chhote aur door ke chehre bhi detect karta hai |
| 🧬 | **EdgeFace embeddings** | Har chehre ka numerical fingerprint banata hai |
| 🆔 | **Persistent IDs** | Ek insaan ko har baar ek hi ID milti hai |
| 🎥 | **Multi-source** | Webcam, video file, Raspberry Pi CCTV |
| 🧩 | **Tiled detection** | Frame ko overlapping tiles mein baant kar door ke logon ko pakadta hai |
| 🧠 | **Smart consolidation** | Video ke tracks ko offline mein unique persons mein jodta hai |
| 📡 | **Live stream** | Browser mein CCTV ka live view |
| 🔔 | **Telegram alerts** | Naya chehra dikhne par notification |

---

## 🔄 How it works

```mermaid
flowchart LR
    A[📷 Input<br/>Webcam · Video · RTSP] --> B[🔍 SCRFD<br/>Face detection]
    B --> C[🧩 Tiled detection<br/>optional]
    C --> D[🎯 Tracker<br/>frame-to-frame]
    D --> E[🧬 EdgeFace<br/>Embedding]
    E --> F{🗂️ Gallery<br/>match?}
    F -- Haan --> G[🆔 Existing ID]
    F -- Nahi --> H[🆕 New ID]
    G --> I[🖼️ Annotated output]
    H --> I
```

### Video mode: do pass

| Pass | Kya hota hai |
|---|---|
| **1. Detect + track** | Poore frame aur overlapping tiles par detection. Side profile chehre bhi embedding dete hain, lekin unka weight kam hota hai. |
| **2. Consolidate** | Saare tracks ek saath dekh kar IDs tay hoti hain. Do tracks ek insaan ke tab maane jaate hain jab embedding milti hai **aur** wo kabhi ek hi frame mein ek saath nahi dikhe. |
| **3. Render** | Final IDs ke saath annotated video aur CSV. |

> 💡 **Rule:** Ek hi frame mein do chehre kabhi ek insaan nahi ho sakte.

---

## 🗂️ Project structure

```
face_detection_project/
├── config.py                 # sab paths, thresholds, CCTV settings
├── requirements.txt          # PC ke liye
├── requirements-pi.txt       # Raspberry Pi ke liye
├── .env.example              # Pi CCTV secrets ka template
├── models/                   # .onnx files
├── outputs/                  # video/CSV outputs, Pi recordings
│
├── core/                     # PC aur Pi dono ka shared logic
│   ├── detector.py           # SCRFD wrapper
│   ├── recognizer.py         # EdgeFace embedding
│   ├── identity.py           # PersonRegistry (gallery) + FaceTracker
│   ├── pipeline.py           # detect → track → identity + drawing
│   ├── consolidate.py        # video tracks → unique persons
│   └── utils.py              # FPS counter
│
├── cctv/                     # Raspberry Pi CCTV modules
│   ├── camera.py             # Pi Camera / USB / RTSP
│   ├── recorder.py           # clip, snapshot, retention
│   ├── stream_server.py      # browser live stream
│   └── notifier.py           # Telegram alert
│
├── pc/                       # PC entry points (display wale)
│   ├── webcam_detect.py
│   └── video_detect.py
│
├── pi/                       # Raspberry Pi entry points
│   ├── cctv_main.py          # headless CCTV
│   ├── setup_pi.sh
│   ├── run_cctv.sh
│   └── cctv.service          # systemd auto-start
│
├── tools/
│   ├── download_models.py
│   ├── check_setup.py
│   └── calibrate.py          # thresholds ki calibration
│
└── tests/
    ├── test_identity.py      # unit tests
    ├── test_consolidate.py   # model ki zaroorat nahi
    └── test_real_video.py    # real models + video
```

---

## 🛠️ Setup

### PC

```bash
pip install -r requirements.txt
python -m tools.download_models
python -m tools.check_setup
```

> ⚠️ **Zaroori:** `scrfd_2.5g_bnkps.onnx` automatically download nahi hota. InsightFace model zoo se lekar `models/` mein rakhein.

### Raspberry Pi

```bash
bash pi/setup_pi.sh
nano .env
bash pi/run_cctv.sh
```

Poori guide: 📘 [`README_PI.md`](README_PI.md)

---

## ▶️ Run

### 💻 Webcam

```bash
python -m pc.webcam_detect                  # q dabakar band karein
python -m pc.webcam_detect --every 3 --cpu
python -m pc.webcam_detect --reset_db       # gallery reset
```

### 🎬 Video file

```bash
python -m pc.video_detect --input "path/to/video.mp4"
python -m pc.video_detect --input "path/to/video.mp4" --save
python -m pc.video_detect --input "path/to/video.mp4" --tiles 3x2   # bade frame / door ke log
python -m pc.video_detect --input "path/to/video.mp4" --tiles 1x1   # tez, door ke chehre miss honge
```

| Option | Matlab |
|---|---|
| `--every N` | Har N frame par detection (speed ke liye) |
| `--cpu` | CPU par chalayein |
| `--tiles 3x2` | Tiled detection, door ke chehre ke liye |
| `--save` | Annotated video aur CSV `outputs/` mein |
| `--reset_db` | Gallery khaali karein |
| `--threshold` | Match threshold override |

---

## ⚙️ Threshold tuning

`config.py` mein `MATCH_THRESHOLD` (ya `--threshold`).

| Value | Asar |
|:-:|---|
| `0.3` | 🔀 Zyada merge (do log ek ID mein aa sakte hain) |
| **`0.4`** | ⚖️ **Default** |
| `0.5` | 🔒 Strict (ek hi insaan ko do ID mil sakti hain) |

### Video consolidation

| Problem | Fix |
|---|---|
| 🙋 Ek insaan ko do ID | `--merge_thresh` kam karein (`0.34`) |
| 👥 Do log ek ID mein | `--merge_thresh` badhayein (`0.42`) |
| ✋ Haath/kursi ko person maana ja raha hai | `config.py` mein `CLUSTER_MIN_FACE_SCORE` badhayein |

Default `--merge_thresh` **0.38** hai. `CLUSTER_MIN_FACE_SCORE` default **0.55** hai.

### ID stability

1. **Upgrade ke baad gallery reset karein:** `python -m pc.webcam_detect --reset_db`
   (purane embeddings flip-TTA wale embeddings se mel nahi khate)
2. **Calibration:** `calib/<naam>/` mein har insaan ke 3+ photos rakhein, phir
   ```bash
   python -m tools.calibrate --dir calib
   ```
   Suggested values `config.py` mein daalein.
3. **Chhote ya dhundhle chehre:** quality gate ki wajah se ID nahi banti. Ise `MATCH_MIN_PX` aur `BLUR_MIN` se control karein.

---

## 🧪 Tests

```bash
python tests/test_identity.py                             # unit tests
python tests/test_consolidate.py                          # model ki zaroorat nahi
python tests/test_real_video.py --input two_faces.mp4     # real models + video
```

---

## 🧭 Quick reference

| Kaam | Command |
|---|---|
| Install | `pip install -r requirements.txt` |
| Models download | `python -m tools.download_models` |
| Setup check | `python -m tools.check_setup` |
| Webcam | `python -m pc.webcam_detect` |
| Video | `python -m pc.video_detect --input "file.mp4"` |
| Pi CCTV | `bash pi/run_cctv.sh` |

---

<div align="center">

**Made with 🧠 + 📷 · Privacy ka dhyan rakhein: chehre ki data sirf consent se store karein.**

⭐ Pasand aaye to star zaroor dein!

</div>