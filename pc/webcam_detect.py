"""Real-time face detection + stable person ID from laptop webcam.
Detection: SCRFD-500M | Recognition: EdgeFace XXS

IDs are saved in the persistent gallery (persons_edgeface_xxs.json), so
the same person receives the same ID in every run. The gallery is shared with video mode.

  python webcam_detect.py                    # normal
  python webcam_detect.py --every 3 --cpu    # Higher FPS
  python webcam_detect.py --no_save          # Keep IDs only for this run
  python webcam_detect.py --reset_db         # Clear gallery and create new IDs

Press 'q' to quit.
"""
import argparse

import cv2

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from core.detector import FaceDetector
from core.pipeline import FaceIDPipeline, draw_results, make_registry
from core.recognizer import Recognizer
from core.utils import FPSCounter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--every", type=int, default=config.WEBCAM_DETECT_EVERY_N,
                        help="Run detection every N frames (higher = higher FPS)")
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD,
                        help="Match threshold (lower = one person per ID; higher = stricter)")
    parser.add_argument("--no_save", action="store_true", help="Do not save the gallery")
    parser.add_argument("--reset_db", action="store_true", help="Clear the gallery and start fresh")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    args = parser.parse_args()

    ctx = -1 if args.cpu else config.CTX_ID
    detector = FaceDetector(config.WEBCAM_MODEL, config.WEBCAM_INPUT_SIZE,
                            config.WEBCAM_DET_THRESH, ctx_id=ctx)
    recognizer = Recognizer(config.RECOGNITION_MODEL, config.RECOG_THREADS)
    registry = make_registry(args.threshold, persist=not args.no_save, reset=args.reset_db)
    print(f"Gallery: {len(registry.persons)} people previously | "
          f"{'will save' if not args.no_save else 'will not save'}")
    pipeline = FaceIDPipeline(detector, recognizer, registry, every=args.every)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam, index: {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps = FPSCounter()
    print("Webcam is running. Press 'q' in the window to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)                  # mirror view
            results = pipeline.process(frame)
            draw_results(frame, results)
            cv2.putText(frame, f"FPS: {fps.tick():.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Face ID - Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        registry.save()
        print(f"Unique persons in this session: {len(pipeline.seen)}  |  "
              f"Gallery total: {len(registry.persons)}")


if __name__ == "__main__":
    main()
