"""Setup check: dependencies, model files, aur har model load ho raha hai ya nahi.

  python -m tools.check_setup
"""
import importlib
import os
import sys

import config

OK, FAIL = "[OK]  ", "[FAIL]"


def check_imports():
    ok = True
    for mod in ["cv2", "numpy", "onnxruntime", "insightface", "tqdm", "requests"]:
        try:
            m = importlib.import_module(mod)
            print(f"{OK} {mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            print(f"{FAIL} {mod}: {e}")
            ok = False
    return ok


def check_models():
    ok = True
    for label, path in [("webcam detector", config.WEBCAM_MODEL),
                        ("video detector", config.VIDEO_MODEL),
                        ("recognizer", config.RECOGNITION_MODEL)]:
        if os.path.isfile(path):
            print(f"{OK} {label}: {os.path.basename(path)}")
        else:
            print(f"{FAIL} {label} missing: {path}")
            ok = False
    return ok


def check_load():
    ok = True
    try:
        from core.detector import FaceDetector
        from core.recognizer import Recognizer
        import numpy as np

        for label, path, size, th in [
            ("webcam detector", config.WEBCAM_MODEL, config.WEBCAM_INPUT_SIZE, config.WEBCAM_DET_THRESH),
            ("video detector", config.VIDEO_MODEL, config.VIDEO_INPUT_SIZE, config.VIDEO_DET_THRESH),
        ]:
            if not os.path.isfile(path):
                continue
            det = FaceDetector(path, size, th)
            boxes, kpss = det.detect(np.zeros((480, 640, 3), dtype=np.uint8))
            print(f"{OK} {label} load + dry run (boxes shape {boxes.shape})")

        if os.path.isfile(config.RECOGNITION_MODEL):
            rec = Recognizer(config.RECOGNITION_MODEL, config.RECOG_THREADS)
            dummy_kps = [[38, 51], [74, 51], [56, 72], [42, 92], [71, 92]]
            emb = rec.embed(np.zeros((112, 112, 3), dtype=np.uint8) + 128, dummy_kps)
            print(f"{OK} recognizer load + dry run (embedding dim {emb.shape[0]})")
    except Exception as e:
        print(f"{FAIL} model load: {e}")
        ok = False
    return ok


def main():
    print(f"Python {sys.version.split()[0]}\n")
    results = [check_imports(), check_models()]
    if all(results):
        results.append(check_load())
    print("\nSab theek hai. Ab webcam_detect.py ya video_detect.py chalayein."
          if all(results) else "\nUpar ke FAIL items theek karein.")


if __name__ == "__main__":
    main()
