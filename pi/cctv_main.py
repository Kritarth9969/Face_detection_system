"""Raspberry Pi headless CCTV: camera -> detect + ID -> record/alert -> live stream.

  python cctv_main.py                                   # config/.env ke hisaab se
  python cctv_main.py --camera rtsp://user:pass@192.168.1.50:554/stream1
  python cctv_main.py --camera 0                        # USB webcam
  python cctv_main.py --reset_db                        # gallery khali karke shuru
  python cctv_main.py --no_record --no_stream           # sirf detection/ID test

Band karne ke liye Ctrl+C (service me: sudo systemctl stop cctv).
"""
import argparse
import signal
import threading
import time
from datetime import datetime

import cv2

import config
from cctv.camera import Camera
from core.detector import FaceDetector
from cctv.notifier import Notifier
from core.pipeline import FaceIDPipeline, draw_results, make_registry
from core.recognizer import Recognizer
from cctv.recorder import EventRecorder, cleanup_old, ensure_disk_space
from cctv.stream_server import FrameHub, start_server
from core.utils import FPSCounter


class LatestFrame:
    """Camera ko alag thread me padhta hai. Hamesha latest frame deta hai, purana buffer lag nahi banta."""

    def __init__(self, cam):
        self.cam = cam
        self.frame = None
        self.stamp = 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            frame = self.cam.read_or_reconnect()
            if frame is None:
                continue
            with self.lock:
                self.frame = frame
                self.stamp += 1

    def get(self):
        with self.lock:
            return self.frame, self.stamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default=None,
                        help="picam | 0 | rtsp://... (default: CCTV_CAMERA / config)")
    parser.add_argument("--every", type=int, default=config.CCTV_DETECT_EVERY_N,
                        help="Har N frame par detection")
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    parser.add_argument("--reset_db", action="store_true", help="Gallery khali karke shuru karein")
    parser.add_argument("--no_save", action="store_true", help="Gallery save na karein")
    parser.add_argument("--no_record", action="store_true", help="Recording band")
    parser.add_argument("--no_stream", action="store_true", help="Live stream band")
    args = parser.parse_args()

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    source = args.camera if args.camera is not None else config.CAMERA_SOURCE

    # Pi par GPU nahi hota, isliye CPU (ctx_id=-1) hard-coded
    detector = FaceDetector(config.CCTV_MODEL, config.CCTV_DET_SIZE, config.CCTV_DET_THRESH, ctx_id=-1)
    recognizer = Recognizer(config.RECOGNITION_MODEL, config.RECOG_THREADS)
    registry = make_registry(args.threshold, persist=not args.no_save, reset=args.reset_db)
    pipeline = FaceIDPipeline(detector, recognizer, registry, every=args.every)
    notifier = Notifier()
    recorder = None if args.no_record else EventRecorder()

    hub = FrameHub()
    if not args.no_stream:
        start_server(hub)

    cam = Camera(source)
    grabber = LatestFrame(cam)
    fps = FPSCounter()

    seen_this_run = set()
    last_stamp = -1
    last_gallery_save = last_cleanup = time.time()

    print(f"CCTV chal raha hai | gallery: {len(registry.persons)} log | "
          f"stream: {'off' if args.no_stream else f'port {config.STREAM_PORT}'}")
    try:
        while not stop.is_set():
            frame, stamp = grabber.get()
            if frame is None or stamp == last_stamp:
                time.sleep(0.01)
                continue
            last_stamp = stamp

            results = pipeline.process(frame)
            draw_results(frame, results)
            cv2.putText(frame, f"{datetime.now():%d-%m-%Y %H:%M:%S}  FPS {fps.tick():.1f}",
                        (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Har naye person (is run me pehli baar dikha) par snapshot + alert
            for _, pid, _ in results:
                if pid and pid not in seen_this_run:
                    seen_this_run.add(pid)
                    if recorder is not None and config.SNAPSHOT_ON_NEW_PERSON:
                        recorder.snapshot(frame, pid)
                    if config.NOTIFY_ON_NEW_PERSON:
                        notifier.alert(pid, f"CCTV: person dikha ({pid})", frame)

            if recorder is not None:
                recorder.update(frame, has_face=len(results) > 0)
            if not args.no_stream:
                hub.publish(frame)

            now = time.time()
            if now - last_gallery_save > config.SAVE_GALLERY_EVERY_SEC:
                registry.save()
                last_gallery_save = now
            if recorder is not None and now - last_cleanup > 3600:
                removed = cleanup_old() + ensure_disk_space()
                if removed:
                    print(f"Purani recordings delete: {removed}")
                last_cleanup = now
    finally:
        grabber.running = False
        grabber.thread.join(timeout=3)
        cam.release()
        if recorder is not None:
            recorder.close()
        registry.save()
        print(f"Band. Is session me unique persons: {len(pipeline.seen)} | gallery: {len(registry.persons)}")


if __name__ == "__main__":
    main()
