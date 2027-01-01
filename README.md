<div align="center">

# 🎯 Face ID Project

### SCRFD + EdgeFace · One face, one ID

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![ONNX](https://img.shields.io/badge/Runtime-ONNX-005CED?logo=onnx&logoColor=white)](#)
[![Platform](https://img.shields.io/badge/Platform-PC%20%7C%20Raspberry%20Pi-C51A4A?logo=raspberrypi&logoColor=white)](#)
[![License](https://img.shields.io/badge/License-Add%20yours-lightgrey)](#)

**Webcam, recorded video, and Raspberry Pi CCTV consistently assign the same ID to the same face.**

[Features](#-features) · [Pipeline](#-how-it-works) · [Setup](#-setup) · [Run](#-run) · [Tuning](#-threshold-tuning) · [Tests](#-tests)

</div>

---

## ✨ Features

| | Feature | Description |
|:-:|---|---|
| 🔍 | **SCRFD detection** | Detects small and distant faces |
| 🧬 | **EdgeFace embeddings** | Creates a numerical fingerprint for each face |
| 🆔 | **Persistent IDs** | Assigns the same person the same ID every time |
| 🎥 | **Multi-source** | Webcam, video file, Raspberry Pi CCTV |
| 🧩 | **Tiled detection** | Splits frames into overlapping tiles to detect distant people |
| 🧠 | **Smart consolidation** | Groups video tracks offline into unique persons |
| 📡 | **Live stream** | Displays the CCTV feed in a browser |
| 🔔 | **Telegram alerts** | Sends a notification when a new face is detected |

---

## 🔄 How it works

```mermaid
flowchart LR
    A[📷 Input<br/>Webcam · Video · RTSP] --> B[🔍 SCRFD<br/>Face detection]
    B --> C[🧩 Tiled detection<br/>optional]
    C --> D[🎯 Tracker<br/>frame-to-frame]
    D --> E[🧬 EdgeFace<br/>Embedding]
    E --> F{🗂️ Gallery<br/>match?}
    F -- Yes --> G[🆔 Existing ID]
    F -- No --> H[🆕 New ID]
    G --> I[🖼️ Annotated output]
    H --> I
```

### Video mode: two passes

| Pass | Description |
|---|---|
| **1. Detect + track** | Detect across the full frame and overlapping tiles. Side-profile faces contribute embeddings, but with lower weight. |
| **2. Consolidate** | Examine all tracks together and determine IDs. Two tracks belong to one person only when embeddings match **and** they never appear together in one frame. |
| **3. Render** | Render an annotated video and CSV with final IDs. |

> 💡 **Rule:** Two faces in the same frame can never represent one person.

---

## 🗂️ Project structure

```
face_detection_project/
├── config.py                 # all paths, thresholds, and CCTV settings
├── requirements.txt          # for PC
├── requirements-pi.txt       # for Raspberry Pi
├── .env.example              # Pi CCTV secrets template
├── models/                   # .onnx files
├── outputs/                  # video/CSV outputs, Pi recordings
│
├── core/                     # shared logic for PC and Pi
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
├── pc/                       # PC entry points (display-enabled)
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
│   └── calibrate.py          # threshold calibration
│
└── tests/
    ├── test_identity.py      # unit tests
    ├── test_consolidate.py   # no model required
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

> ⚠️ **Required:** `scrfd_2.5g_bnkps.onnx` is not downloaded automatically. Obtain it from the InsightFace model zoo and place it in `models/`.

### Raspberry Pi

```bash
bash pi/setup_pi.sh
nano .env
bash pi/run_cctv.sh
```

Full guide: 📘 [`README_PI.md`](README_PI.md)

---

## ▶️ Run

### 💻 Webcam

```bash
python -m pc.webcam_detect                  # press q to stop
python -m pc.webcam_detect --every 3 --cpu
python -m pc.webcam_detect --reset_db       # gallery reset
```

### 🎬 Video file

```bash
python -m pc.video_detect --input "path/to/video.mp4"
python -m pc.video_detect --input "path/to/video.mp4" --save
python -m pc.video_detect --input "path/to/video.mp4" --tiles 3x2   # large frame / distant people
python -m pc.video_detect --input "path/to/video.mp4" --tiles 1x1   # faster, may miss distant faces
```

| Option | Meaning |
|---|---|
| `--every N` | Run detection every N frames (for speed) |
| `--cpu` | Run on CPU |
| `--tiles 3x2` | Tiled detection for distant faces |
| `--save` | Annotated video and CSV in `outputs/` |
| `--reset_db` | Clear the gallery |
| `--threshold` | Match threshold override |

---

## ⚙️ Threshold tuning

Set `MATCH_THRESHOLD` in `config.py` (or use `--threshold`).

| Value | Asar |
|:-:|---|
| `0.3` | 🔀 More merging (two people may share one ID) |
| **`0.4`** | ⚖️ **Default** |
| `0.5` | 🔒 Strict (one person may receive two IDs) |

### Video consolidation

| Problem | Fix |
|---|---|
| 🙋 One person receives two IDs | Lower `--merge_thresh` (`0.34`) |
| 👥 Two people share one ID | Raise `--merge_thresh` (`0.42`) |
| ✋ Hand/chair is detected as a person | Raise `CLUSTER_MIN_FACE_SCORE` in `config.py` |

The default `--merge_thresh` is **0.38**. The default `CLUSTER_MIN_FACE_SCORE` is **0.55**.

### ID stability

1. **Reset the gallery after upgrading:** `python -m pc.webcam_detect --reset_db`
   (old embeddings do not match embeddings generated with flip-TTA)
2. **Calibration:** Place 3+ photos of each person in `calib/<name>/`, then run
   ```bash
   python -m tools.calibrate --dir calib
   ```
   Add the suggested values to `config.py`.
3. **Small or blurry faces:** the quality gate may prevent ID creation. Control this with `MATCH_MIN_PX` and `BLUR_MIN`.

---

## 🧪 Tests

```bash
python tests/test_identity.py                             # unit tests
python tests/test_consolidate.py                          # no model required
python tests/test_real_video.py --input two_faces.mp4     # real models + video
```

---

## 🧭 Quick reference

| Task | Command |
|---|---|
| Install | `pip install -r requirements.txt` |
| Models download | `python -m tools.download_models` |
| Setup check | `python -m tools.check_setup` |
| Webcam | `python -m pc.webcam_detect` |
| Video | `python -m pc.video_detect --input "file.mp4"` |
| Pi CCTV | `bash pi/run_cctv.sh` |

---

<div align="center">

**Made with 🧠 + 📷 · Protect privacy: store face data only with consent.**

⭐ If you like it, please give it a star!

</div>