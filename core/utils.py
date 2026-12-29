"""Small helpers."""
import time


class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.prev = time.time()
        self.fps = 0.0
        self.smoothing = smoothing

    def tick(self):
        now = time.time()
        dt = now - self.prev
        self.prev = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * inst
        return self.fps
