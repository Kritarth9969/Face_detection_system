"""Raspberry Pi headless CCTV: camera -> detect + ID -> record/alert -> live stream.

  python cctv_main.py                                   # according to config/.env
  python cctv_main.py --camera rtsp://user:pass@192.168.1.50:554/stream1
  python cctv_main.py --camera 0                        # USB webcam
  python cctv_main.py --reset_db                        # clear the gallery and start fresh
  python cctv_main.py --no_record --no_stream           # detection/ID test only

Stop with Ctrl+C (or, for the service: sudo systemctl stop cctv).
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
    """Reads the camera on a separate thread. Always returns the latest frame and avoids an old-frame buffer."""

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
                        help="Run detection every N frames")
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    parser.add_argument("--reset_db", action="store_true", help="Clear the gallery and start fresh")
    parser.add_argument("--no_save", action="store_true", help="Do not save the gallery")
    parser.add_argument("--no_record", action="store_true", help="Disable recording")
    parser.add_argument("--no_stream", action="store_true", help="Disable live stream")
    args = parser.parse_args()

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    source = args.camera if args.camera is not None else config.CAMERA_SOURCE

    # Pi has no GPU, so CPU (ctx_id=-1) is hard-coded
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

    print(f"CCTV is running | gallery: {len(registry.persons)} people | "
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

            # For every new person (first seen in this run), take a snapshot and send an alert
            for _, pid, _ in results:
                if pid and pid not in seen_this_run:
                    seen_this_run.add(pid)
                    if recorder is not None and config.SNAPSHOT_ON_NEW_PERSON:
                        recorder.snapshot(frame, pid)
                    if config.NOTIFY_ON_NEW_PERSON:
                        notifier.alert(pid, f"CCTV: person detected ({pid})", frame)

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
                    print(f"Old recordings deleted: {removed}")
                last_cleanup = now
    finally:
        grabber.running = False
        grabber.thread.join(timeout=3)
        cam.release()
        if recorder is not None:
            recorder.close()
        registry.save()
        print(f"Stopped. Unique persons in this session: {len(pipeline.seen)} | gallery: {len(registry.persons)}")


if __name__ == "__main__":
    main()
