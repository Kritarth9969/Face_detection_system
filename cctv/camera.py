"""Camera abstraction: Pi Camera (picamera2), USB webcam, or RTSP IP camera.

Source (config.CAMERA_SOURCE or --camera):
  "picam"                         Pi Camera Module (picamera2)
  "0", "1", ...                   USB webcam index
  "rtsp://user:pass@ip:554/..."   IP camera

read_or_reconnect() returns a frame and reconnects automatically after a disconnect.
"""
import time

import cv2

import config


def parse_source(src):
    s = str(src).strip()
    return int(s) if s.isdigit() else s


class Camera:
    def __init__(self, source=config.CAMERA_SOURCE, width=config.CAMERA_WIDTH,
                 height=config.CAMERA_HEIGHT, fps=config.CAMERA_FPS):
        self.source = parse_source(source)
        self.width, self.height, self.fps = width, height, fps
        self.cap = None
        self.picam = None
        self._open()

    def _open(self):
        self.release()
        if self.source == "picam":
            from picamera2 import Picamera2       # Required only on Pi
            self.picam = Picamera2()
            cfg = self.picam.create_video_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"})
            self.picam.configure(cfg)
            self.picam.start()
            time.sleep(1.0)                       # sensor warm-up
            print(f"Camera: Pi Camera {self.width}x{self.height}")
            return

        if isinstance(self.source, str) and self.source.startswith("rtsp://"):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # avoid buffering old frames (reduce lag)
        else:
            self.cap = cv2.VideoCapture(self.source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self.cap.isOpened():
            self.cap = None
            raise RuntimeError(f"Could not open camera: {self.source}")
        print(f"Camera: {self.source}")

    def read(self):
        try:
            if self.picam is not None:
                # picamera2 RGB888 array is in BGR layout in memory and is ready for OpenCV
                return True, self.picam.capture_array("main")
            if self.cap is not None:
                return self.cap.read()
        except Exception as e:
            print(f"Camera read error: {e}")
        return False, None

    def read_or_reconnect(self):
        ok, frame = self.read()
        if ok and frame is not None:
            return frame
        print(f"No camera frame received; reconnecting after {config.CAMERA_RECONNECT_SEC}s...")
        time.sleep(config.CAMERA_RECONNECT_SEC)
        try:
            self._open()
        except Exception as e:
            print(f"Reconnect fail: {e}")
        return None

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.picam is not None:
            try:
                self.picam.stop()
                self.picam.close()
            except Exception:
                pass
            self.picam = None
