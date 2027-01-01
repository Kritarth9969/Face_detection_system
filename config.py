"""Central configuration. All paths, thresholds, and tracking settings are defined here.

The defaults are for a PC (Dell Latitude 3400, CPU). Set CTX_ID = 0 to use a GPU.
Raspberry Pi CCTV settings are in the "CCTV" section below.
Do not store secrets (passwords or Telegram tokens) here; keep them in .env.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# 0 = GPU (CUDA, detector), -1 = CPU
CTX_ID = -1

# ---- Detection -------------------------------------------------------------
# Webcam (real-time): SCRFD-500M, lightweight and fast
WEBCAM_MODEL = os.path.join(MODEL_DIR, "scrfd_2.5g_bnkps.onnx")
WEBCAM_INPUT_SIZE = 640
WEBCAM_DET_THRESH = 0.4          # Recall increased; false faces are removed by the quality gate
WEBCAM_DETECT_EVERY_N = 2       # Run detection every N frames (reuse the last result on other frames)

# Recorded video: SCRFD-2.5G, more accurate
VIDEO_MODEL = os.path.join(MODEL_DIR, "scrfd_2.5g_bnkps.onnx")
VIDEO_INPUT_SIZE = 640          # Try 800 for distant faces (it will be slower)
VIDEO_DET_THRESH = 0.4
VIDEO_EVERY_N = 2

NMS_THRESH = 0.4

# ---- Recognition -----------------------------------------------------------
# EdgeFace XXS: 112x112 input, 512-dim embedding. SAME for webcam and video.
RECOGNITION_MODEL = os.path.join(MODEL_DIR, "edgeface_xxs.onnx")
RECOG_THREADS = 4

# ---- Identity (gallery) ----------------------------------------------------
# ID gallery file. This keeps IDs consistent across runs.
PERSON_DB = os.path.join(BASE_DIR, "persons_edgeface_xxs.json")

# Cosine similarity (0..1). Calibrate for your camera with: python -m tools.calibrate
MATCH_THRESHOLD = 0.38          # Above this = the same person
NEW_THRESHOLD = 0.28            # Below this = a new person. Between values is the gray zone: no new ID
MAX_EMB_PER_PERSON = 8          # Embeddings for different angles and lighting of one person
UPDATE_BELOW = 0.6              # Add an embedding for a new angle when similarity is below this

# Embeddings for small faces are less reliable: the threshold increases based on size.
SMALL_FACE_PX = 16              # Smaller than this uses the full SMALL threshold
LARGE_FACE_PX = 64              # Larger than this uses the normal threshold; interpolate in between
SMALL_MATCH_THRESHOLD = 0.6
SMALL_NEW_THRESHOLD = 0.45
USE_FLIP_TTA = True             # Average original and flipped inputs for a more stable embedding

# ---- Face quality gate (blur, profile, size) -------------------------------
MATCH_MIN_PX = 12               # Minimum face size for ID matching (in the original frame)
ENROLL_MIN_PX = 12              # Minimum size for creating a new ID (strictness varies with threshold size)
BLUR_CHECK_PX = 40              # Run blur check only for faces larger than this (small faces are upscaled and always appear blurry)
BLUR_MIN = 30.0                 # Laplacian variance of the 112px aligned crop; lower = blurrier
BLUR_MIN_ENROLL = 50.0
# Yaw = |nose offset| / eye distance; 0 = front-facing, ~1 = 45 degrees, >2 = nearly profile.
YAW_MAX_MATCH = 0.45            # Live webcam/CCTV ID matching: legacy behavior
YAW_MAX_ENROLL = 0.25           # Live new-ID enrollment: legacy behavior
# Offline video: profile faces are still collected for embeddings, but with lower weight (quality.sample_weight).
# The final ID comes from offline consolidation, so profile embeddings remain useful.
YAW_MAX_COLLECT = 1.5
QUAL_MIN_SCORE = 0.5            # detector confidence
ENROLL_MIN_SCORE = 0.6
MIN_FACE_PX = MATCH_MIN_PX      # Legacy name (compatibility)

# ---- Voting: ID does not change from a single frame --------------------------
VOTE_WINDOW = 7                 # Number of recent good-frame votes to inspect
CONFIRM_VOTES = 2               # Votes required to assign an ID to a track
ENROLL_CONFIRM = 3              # Votes required to create a new ID (stricter)
SWITCH_VOTES = 5                # Majority needed within the window to change a confirmed track's ID
ENROLL_SAMPLES = 3              # Initial embeddings for a new ID
RECHECK_EVERY = 10              # Reverify a confirmed track after this many detection rounds

# ---- Video: distant people + offline ID consolidation ------------------------
# The detector is also run on overlapping tiles around the full frame so distant small faces
# appear larger and are easier to detect. (1, 1) means the full frame only (legacy behavior). Pi/webcam do not use this.
VIDEO_TILE_GRID = (2, 2)        # (cols, rows)
VIDEO_TILE_OVERLAP = 0.2        # Percentage overlap between tiles
COLLECT_EVERY = 1               # Collect a track embedding every N detection rounds in video
TRACK_MAX_SAMPLES = 40          # Maximum embeddings stored for a track (based on weight)
# Offline merge: if two tracks' average embeddings have cosine similarity above this and their detections
# never appear in the same frame, they belong to one person. Two faces in the same frame can never be one person.
CLUSTER_MERGE_THRESH = 0.38
CLUSTER_MIN_SAMPLES = 2         # Tracks with fewer than this many good embeddings do not receive an ID
# False positives such as hands/chairs scored 0.40-0.51; real faces score 0.59+. If a track's median
# detection score is below this, it is not a person (it remains ID "?").
CLUSTER_MIN_FACE_SCORE = 0.55
CLUSTER_MIN_ROUNDS = 5          # Tracks seen in fewer detection rounds are not persons

# ---- Tracking --------------------------------------------------------------
TRACK_IOU_THRESH = 0.3
TRACK_CENTER_FRAC = 0.8         # If IoU fails (fast motion), join tracks using center distance (x size)
TRACK_MAX_MISSED = 8            # End a track when no face is found for this many detection rounds

# =============================================================================
# ---- CCTV (Raspberry Pi, headless) ------------------------------------------
# =============================================================================

# Camera source: "picam" (Pi Camera Module) | "0" (USB webcam) | "rtsp://user:pass@ip:554/stream1"
CAMERA_SOURCE = os.environ.get("CCTV_CAMERA", "picam")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_RECONNECT_SEC = 5        # reconnect after this many seconds if the camera closes

# On Pi: same model (det_500m), smaller input, run every third frame
CCTV_MODEL = WEBCAM_MODEL
CCTV_DET_SIZE = 640
CCTV_DET_THRESH = 0.4
CCTV_DETECT_EVERY_N = 4         # Try 5-6 on Pi 4 and 3-4 on Pi 5

# Live stream (browser me http://<pi-ip>:8000)
STREAM_HOST = "0.0.0.0"
STREAM_PORT = 8000
STREAM_JPEG_QUALITY = 70
STREAM_USER = os.environ.get("CCTV_USER", "admin")
STREAM_PASS = os.environ.get("CCTV_PASS", "")
STREAM_NO_AUTH = os.environ.get("CCTV_NO_AUTH", "0") == "1"   # Test only

# Recording and retention
RECORD_DIR = os.path.join(OUTPUT_DIR, "recordings")
RECORD_ON_DETECTION = True
RECORD_PRE_SEC = 3              # Include seconds before the face first appears
RECORD_POST_SEC = 10            # Continue recording for this many seconds after the face leaves
RECORD_MAX_SEC = 120            # Maximum length of one clip
SNAPSHOT_ON_NEW_PERSON = True
RETENTION_DAYS = 7              # Delete recordings older than this many days
MIN_FREE_GB = 2.0               # Delete older files when free disk space falls below this
SAVE_GALLERY_EVERY_SEC = 600    # Save the gallery every few seconds to reduce loss after a power cut

# Telegram alert (optional). Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in .env.
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
NOTIFY_ON_NEW_PERSON = True
NOTIFY_COOLDOWN_SEC = 60
