"""Central configuration. Sab paths, thresholds aur tracking settings yahin se.

PC (Dell Latitude 3400, CPU) ke defaults yahi hain. GPU ho to CTX_ID = 0 karein.
Raspberry Pi CCTV ki settings neeche "CCTV" section me hain.
Secrets (passwords, Telegram token) yahan mat likhein; unhe .env me rakhein.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# 0 = GPU (CUDA, detector par), -1 = CPU
CTX_ID = -1

# ---- Detection -------------------------------------------------------------
# Webcam (real-time): SCRFD-500M, halka aur fast
WEBCAM_MODEL = os.path.join(MODEL_DIR, "scrfd_2.5g_bnkps.onnx")
WEBCAM_INPUT_SIZE = 640
WEBCAM_DET_THRESH = 0.4          # recall badhaya; galat chehre quality gate se hatte hain
WEBCAM_DETECT_EVERY_N = 2       # har N frame par detection (baaki frames pe last result)

# Recorded video: SCRFD-2.5G, zyada accurate
VIDEO_MODEL = os.path.join(MODEL_DIR, "scrfd_2.5g_bnkps.onnx")
VIDEO_INPUT_SIZE = 640          # door ke chehre ke liye 800 try karein (slow hoga)
VIDEO_DET_THRESH = 0.4
VIDEO_EVERY_N = 2

NMS_THRESH = 0.4

# ---- Recognition -----------------------------------------------------------
# EdgeFace XXS: 112x112 input, 512-dim embedding. Webcam aur video dono ke liye SAME.
RECOGNITION_MODEL = os.path.join(MODEL_DIR, "edgeface_xxs.onnx")
RECOG_THREADS = 4

# ---- Identity (gallery) ----------------------------------------------------
# ID gallery file. Isi se ID har run me same rehti hai.
PERSON_DB = os.path.join(BASE_DIR, "persons_edgeface_xxs.json")

# Cosine similarity (0..1). Apne camera ke hisaab se set karne ke liye: python -m tools.calibrate
MATCH_THRESHOLD = 0.38          # isse upar = wahi insaan
NEW_THRESHOLD = 0.28            # isse neeche = naya insaan. Beech ka gray zone: naya ID nahi banta
MAX_EMB_PER_PERSON = 8          # ek insaan ke alag angles/light ke embeddings
UPDATE_BELOW = 0.6              # match ho par sim isse kam ho to naya angle maan kar embedding add

# Chhote chehre par embedding kam bharosemand hota hai: threshold size ke hisaab se badhta hai.
SMALL_FACE_PX = 16              # is size se chhota = poore SMALL threshold
LARGE_FACE_PX = 64              # is size se bada = normal threshold; beech me linear interpolation
SMALL_MATCH_THRESHOLD = 0.6
SMALL_NEW_THRESHOLD = 0.45
USE_FLIP_TTA = True             # same model: original + flip ka average, zyada stable embedding

# ---- Face quality gate (blur, profile, size) -------------------------------
MATCH_MIN_PX = 12               # ID match ke liye min chehra size (original frame me)
ENROLL_MIN_PX = 12              # naya ID banane ke liye min size (threshold size ke hisaab se strict hota hai)
BLUR_CHECK_PX = 40              # blur check sirf is size se bade chehre par (chhote upscale hote hain, hamesha blurry dikhte)
BLUR_MIN = 30.0                 # 112px aligned crop ka Laplacian variance; kam = dhundhla
BLUR_MIN_ENROLL = 50.0
# Yaw = |nose offset| / eye distance; 0 = seedha chehra, ~1 = 45 degree, >2 = lagbhag profile.
YAW_MAX_MATCH = 0.45            # webcam/CCTV (live) ID match: purana behaviour
YAW_MAX_ENROLL = 0.25           # live naya ID: purana behaviour
# Video (offline): profile chehre bhi embedding collect karte hain, lekin weight kam (quality.sample_weight).
# Final ID offline consolidation se milti hai, isliye profile ka embedding bhi kaam aata hai.
YAW_MAX_COLLECT = 1.5
QUAL_MIN_SCORE = 0.5            # detector confidence
ENROLL_MIN_SCORE = 0.6
MIN_FACE_PX = MATCH_MIN_PX      # purana naam (compatibility)

# ---- Voting: ID ek frame se nahi badalti -----------------------------------
VOTE_WINDOW = 7                 # last kitne good frames ke votes dekhne hain
CONFIRM_VOTES = 2               # track ko ID dene ke liye
ENROLL_CONFIRM = 3              # naya ID banane ke liye (zyada strict)
SWITCH_VOTES = 5                # confirmed track ka ID badalne ke liye (window me majority)
ENROLL_SAMPLES = 3              # naye ID ke shuru ke embeddings
RECHECK_EVERY = 10              # confirmed track ko itne detection rounds baad dobara verify

# ---- Video: door ke log + offline ID consolidation --------------------------
# Detector ko poore frame ke saath kuch overlapping tiles par bhi chalate hain: door ke chhote chehre
# bade hokar detect hote hain. (1, 1) = sirf poora frame (purana behaviour). Pi/webcam par ye use nahi hota.
VIDEO_TILE_GRID = (2, 2)        # (cols, rows)
VIDEO_TILE_OVERLAP = 0.2        # tiles ek-doosre me kitne % overlap karen
COLLECT_EVERY = 1               # video me har kitne detection round par track ka embedding collect ho
TRACK_MAX_SAMPLES = 40          # ek track ke max stored embeddings (weight ke hisaab se)
# Offline merge: do tracks ka average embedding (cosine) isse upar ho aur dono kabhi ek hi frame me na dikhe
# to wo ek insaan hain. Same frame me dikhne wale do chehre kabhi ek insaan nahi ho sakte.
CLUSTER_MERGE_THRESH = 0.38
CLUSTER_MIN_SAMPLES = 2         # itne good embeddings se kam wala track ID nahi leta
# Haath/kursi jaise false positive ke scores 0.40-0.51 the; asli chehre 0.59+. Track ka median
# detection score isse kam ho to wo person nahi (ID "?" hi rahega).
CLUSTER_MIN_FACE_SCORE = 0.55
CLUSTER_MIN_ROUNDS = 5          # kam detection rounds par dikhne wala track person nahi

# ---- Tracking --------------------------------------------------------------
TRACK_IOU_THRESH = 0.3
TRACK_CENTER_FRAC = 0.8         # IoU fail (tez harkat) ho to center distance (x size) se track jodo
TRACK_MAX_MISSED = 8            # itne detection rounds tak chehra na mile to track khatam

# =============================================================================
# ---- CCTV (Raspberry Pi, headless) ------------------------------------------
# =============================================================================

# Camera source: "picam" (Pi Camera Module) | "0" (USB webcam) | "rtsp://user:pass@ip:554/stream1"
CAMERA_SOURCE = os.environ.get("CCTV_CAMERA", "picam")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_RECONNECT_SEC = 5        # camera band ho to itne second baad dobara connect

# Pi par detection: model same (det_500m), input chhota, har 3rd frame par
CCTV_MODEL = WEBCAM_MODEL
CCTV_DET_SIZE = 640
CCTV_DET_THRESH = 0.4
CCTV_DETECT_EVERY_N = 4         # Pi 4 par 5-6, Pi 5 par 3-4 try karein

# Live stream (browser me http://<pi-ip>:8000)
STREAM_HOST = "0.0.0.0"
STREAM_PORT = 8000
STREAM_JPEG_QUALITY = 70
STREAM_USER = os.environ.get("CCTV_USER", "admin")
STREAM_PASS = os.environ.get("CCTV_PASS", "")
STREAM_NO_AUTH = os.environ.get("CCTV_NO_AUTH", "0") == "1"   # sirf test ke liye

# Recording aur retention
RECORD_DIR = os.path.join(OUTPUT_DIR, "recordings")
RECORD_ON_DETECTION = True
RECORD_PRE_SEC = 3              # chehra dikhne se pehle ke seconds bhi clip me
RECORD_POST_SEC = 10            # chehra jaane ke baad itne seconds aur record
RECORD_MAX_SEC = 120            # ek clip ki max length
SNAPSHOT_ON_NEW_PERSON = True
RETENTION_DAYS = 7              # itne din purani recordings delete
MIN_FREE_GB = 2.0               # disk free isse kam ho to purani files hatao
SAVE_GALLERY_EVERY_SEC = 600    # gallery ko itne second me save (power cut se bachav)

# Telegram alert (optional). .env me TELEGRAM_TOKEN aur TELEGRAM_CHAT_ID dein.
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
NOTIFY_ON_NEW_PERSON = True
NOTIFY_COOLDOWN_SEC = 60
