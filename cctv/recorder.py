"""Event recorder: chehra dikhne par clip, naye person par snapshot, aur purani files ki safai.

Clip flow: chehra dikha -> record shuru (RECORD_PRE_SEC pehle ka bhi shamil).
Chehra gaya -> RECORD_POST_SEC tak aur record. RECORD_MAX_SEC par zaroor band.
"""
import collections
import datetime as dt
import os
import shutil
import time

import cv2

import config


class EventRecorder:
    def __init__(self, fps=config.CAMERA_FPS, out_dir=config.RECORD_DIR):
        self.fps = max(1, int(fps))
        self.out_dir = out_dir
        self.pre = collections.deque(maxlen=max(1, int(config.RECORD_PRE_SEC * self.fps)))
        self.writer = None
        self.path = None
        self.started = 0.0
        self.last_face = 0.0
        os.makedirs(out_dir, exist_ok=True)

    def _day_dir(self, now):
        d = os.path.join(self.out_dir, now.strftime("%Y-%m-%d"))
        os.makedirs(d, exist_ok=True)
        return d

    def update(self, frame, has_face):
        now = time.time()
        if has_face:
            self.last_face = now

        if self.writer is None:
            self.pre.append(frame)
            if has_face and config.RECORD_ON_DETECTION:
                self._start(frame)
            return

        self.writer.write(frame)
        if now - self.last_face > config.RECORD_POST_SEC or now - self.started > config.RECORD_MAX_SEC:
            self._stop()

    def _start(self, frame):
        h, w = frame.shape[:2]
        now = dt.datetime.now()
        self.path = os.path.join(self._day_dir(now), now.strftime("%H%M%S") + ".mp4")
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.started = time.time()
        for f in self.pre:                 # pehle ke frames (pre-roll)
            self.writer.write(f)
        self.pre.clear()
        print(f"[REC] start: {self.path}")

    def _stop(self):
        if self.writer is not None:
            self.writer.release()
            print(f"[REC] saved: {self.path}")
            self.writer = None
        self.pre.clear()

    def snapshot(self, frame, label):
        now = dt.datetime.now()
        path = os.path.join(self._day_dir(now), f"{now:%H%M%S}_{label}.jpg")
        cv2.imwrite(path, frame)
        return path

    def close(self):
        self._stop()


# ---- Retention / disk ------------------------------------------------------

def _all_files(root):
    out = []
    for r, _, files in os.walk(root):
        out += [os.path.join(r, f) for f in files]
    return out


def free_gb(path=config.RECORD_DIR):
    return shutil.disk_usage(path).free / 1e9


def cleanup_old(root=config.RECORD_DIR, days=config.RETENTION_DAYS):
    """RETENTION_DAYS se purani files delete, khali folders bhi."""
    cutoff = time.time() - days * 86400
    removed = 0
    for p in _all_files(root):
        if os.path.getmtime(p) < cutoff:
            os.remove(p)
            removed += 1
    for r, dirs, _ in os.walk(root, topdown=False):
        for d in dirs:
            dp = os.path.join(r, d)
            if not os.listdir(dp):
                os.rmdir(dp)
    return removed


def ensure_disk_space(root=config.RECORD_DIR, min_gb=config.MIN_FREE_GB):
    """Disk kam ho to sabse purani file se shuru karke delete karta hai."""
    removed = 0
    while free_gb(root) < min_gb:
        files = _all_files(root)
        if not files:
            break
        os.remove(min(files, key=os.path.getmtime))
        removed += 1
    return removed
