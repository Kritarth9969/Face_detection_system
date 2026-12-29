# Face ID Project (SCRFD + EdgeFace)

Ek hi chehre ko har baar ek hi ID milti hai, chahe webcam ho, recorded video ho, ya Raspberry Pi CCTV ho.

## Folder structure

```
face_detection_project/
├── config.py                 # root: sab paths, thresholds, CCTV settings
├── requirements.txt          # PC ke liye
├── requirements-pi.txt       # Raspberry Pi ke liye
├── .env.example              # Pi CCTV ke secrets ka template (.env banayein)
├── .gitignore
├── README.md
├── README_PI.md              # Pi CCTV ki poori guide
├── models/                   # .onnx files
├── outputs/                  # --save ki video/CSV, Pi ki recordings
├── core/                     # PC aur Pi dono ka shared logic
│   ├── detector.py           # SCRFD wrapper
│   ├── recognizer.py         # EdgeFace embedding
│   ├── identity.py           # PersonRegistry (gallery) + FaceTracker
│   ├── pipeline.py           # detect -> track -> identity + drawing
│   ├── consolidate.py        # video: tracks ko unique persons me jodna (offline)
│   └── utils.py              # FPS counter
├── cctv/                     # Pi CCTV ke modules
│   ├── camera.py             # Pi Camera / USB / RTSP
│   ├── recorder.py           # clip, snapshot, retention
│   ├── stream_server.py      # browser live stream
│   └── notifier.py           # Telegram alert
├── pc/                       # PC entry points (display wale)
│   ├── webcam_detect.py
│   └── video_detect.py
├── pi/                       # Pi entry points aur setup
│   ├── cctv_main.py          # headless CCTV entry point
│   ├── setup_pi.sh           # ek-baar setup
│   ├── run_cctv.sh           # .env load karke chalata hai
│   └── cctv.service          # systemd auto-start
├── tools/                    # helper scripts
│   ├── download_models.py
│   └── check_setup.py
└── tests/
    ├── test_identity.py      # unit tests
    └── test_real_video.py    # real models + video test
```

## Setup (PC)

```bash
pip install -r requirements.txt
python -m tools.download_models
python -m tools.check_setup
```

`scrfd_2.5g_bnkps.onnx` automatically download nahi hota. InsightFace model zoo se lekar `models/` me rakhein.

## Run (PC)

```bash
python -m pc.webcam_detect                       # press q to quit
python -m pc.webcam_detect --every 3 --cpu
python -m pc.video_detect --input "path/to/video.mp4"
python -m pc.video_detect --input "path/to/video.mp4" --save
python -m pc.video_detect --input "path/to/video.mp4" --tiles 3x2     # bade frame / zyada door ke log
python -m pc.video_detect --input "path/to/video.mp4" --tiles 1x1     # purana, tez (door ke chehre miss honge)
```

Gallery reset: `--reset_db`.

## Tests

```bash
python tests/test_identity.py
python tests/test_real_video.py --input two_faces.mp4
```

## Raspberry Pi CCTV

Poori guide `README_PI.md` me hai. Short me:

```bash
bash pi/setup_pi.sh
nano .env
bash pi/run_cctv.sh
```

## Threshold tuning

`config.py` me `MATCH_THRESHOLD` (ya `--threshold`). Kam (0.3) = zyada merge, zyada (0.5) = strict. Default 0.4.

## Video: door ke log aur unique ID (naya)

Video mode me do pass hote hain:

1. **Pass 1 (detect + track):** detector poore frame ke saath 2x2 overlapping tiles par bhi chalta hai (`--tiles`),
   taki door ke chhote chehre bhi detect hon. Profile (side) chehre bhi embedding dete hain, bas unka weight kam hota hai.
2. **Consolidate (offline):** saare tracks ek saath dekh kar ID tay hoti hai.
   - Do tracks ek hi insaan ke maane jaate hain agar unka embedding milta hai (`--merge_thresh`, default 0.38)
     **aur** wo kabhi ek hi frame me ek saath nahi dikhe. Ek frame me do chehre kabhi ek insaan nahi.
   - Haath, kursi jaise false positive (kam detector score, bahut kam frames) ko person nahi maana jaata.
3. **Pass 2 (render):** final IDs ke saath annotated video aur CSV.

Webcam aur Pi CCTV ka live ID logic pehle jaisa hi hai.

Threshold calibrate karna: agar ek hi insaan ko do ID mil rahi hain, `--merge_thresh` thoda kam karein (0.34).
Agar do alag log ek ID me mil rahe hain, thoda badhayein (0.42). `config.py` me `CLUSTER_MIN_FACE_SCORE`
(0.55) bhi dekhein: kam karne par haath wale false positive ID le sakte hain.

Tests: `python tests/test_consolidate.py` (model ki zaroorat nahi).

## ID stability tuning

- Pehli baar upgrade ke baad gallery reset karein: `python -m pc.webcam_detect --reset_db`
  (purane embeddings flip-TTA wale embeddings se mel nahi khate).
- ID fir bhi flicker kare to thresholds calibrate karein: `calib/<naam>/` me har insaan ke 3+ photos rakhein, phir
  `python -m tools.calibrate --dir calib` chalayein aur suggested values `config.py` me daalein.
- Chhote ya dhundhle chehre par ID nahi banti: ye quality gate ki wajah se hai (`MATCH_MIN_PX`, `BLUR_MIN`).
