"""Detect -> track -> identity, ek jagah. Webcam aur video dono isi ko use karte hain."""
import zlib

import cv2

import config
from core.consolidate import assign_ids, cluster_tracks
from core.identity import FaceTracker, PersonRegistry

UNKNOWN = "?"
PALETTE = [
    (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
    (0, 255, 255), (128, 255, 0), (255, 255, 0), (0, 0, 255),
]


def make_registry(threshold=config.MATCH_THRESHOLD, persist=True, reset=False):
    registry = PersonRegistry(config.PERSON_DB, threshold=threshold, persist=persist)
    if reset:
        registry.reset()
    return registry


class FaceIDPipeline:
    """Detect -> track -> identity.

    collect=True (video): tracks ke embeddings store hote hain; end me consolidate() se
    final unique IDs milti hain. tile_grid: distant chehron ke liye tiled detection.
    Webcam/Pi me defaults (collect=False, tile_grid=None) purana behaviour dete hain.
    """

    def __init__(self, detector, recognizer, registry, every=2,
                 iou_thresh=config.TRACK_IOU_THRESH, max_missed=config.TRACK_MAX_MISSED,
                 collect=False, tile_grid=None, tile_overlap=config.VIDEO_TILE_OVERLAP):
        self.detector = detector
        self.registry = registry
        self.tracker = FaceTracker(registry, recognizer, iou_thresh, max_missed, collect=collect)
        self.every = max(1, int(every))
        self.tile_grid = tile_grid
        self.tile_overlap = tile_overlap
        self.frame_idx = 0
        self.results = []       # [(bbox, pid, score)]
        self.tids = []          # results ke saath same order me track ids
        self.seen = set()       # is run me dikhe sab unique pids (live IDs)
        self.final_ids = {}     # consolidate() ke baad {tid: pid}
        self.clusters = []

    def _detect(self, frame):
        if self.tile_grid and tuple(self.tile_grid) != (1, 1):
            from core.detector import detect_tiled
            return detect_tiled(self.detector, frame, self.tile_grid, self.tile_overlap)
        return self.detector.detect(frame)

    def process(self, frame):
        """Har frame pe call karein. Detection sirf har N frame par, baaki me last result."""
        if self.frame_idx % self.every == 0:
            boxes, kpss = self._detect(frame)
            detections = [(boxes[i, :4], kpss[i], float(boxes[i, 4])) for i in range(len(boxes))]
            tracked = self.tracker.update(frame, detections)
            self.results = [(bbox, pid, float(boxes[i, 4]))
                            for i, (bbox, pid) in enumerate(tracked)]
            self.tids = list(self.tracker.last_tids)
            self.seen.update(pid for _, pid, _ in self.results if pid)
        self.frame_idx += 1
        return self.results

    def consolidate(self, merge_thresh=config.CLUSTER_MERGE_THRESH,
                    min_samples=config.CLUSTER_MIN_SAMPLES):
        """Video ke end par call karein: track -> final unique ID. Return {tid: pid}."""
        tracks = list(self.tracker.archive.values())
        self.clusters = cluster_tracks(tracks, merge_thresh, min_samples)
        self.final_ids = assign_ids(self.clusters, self.registry)
        return self.final_ids


def color_for_id(pid):
    if not pid:
        return (160, 160, 160)
    return PALETTE[zlib.crc32(pid.encode()) % len(PALETTE)]   # stable: ID ka color nahi badlega


def draw_results(frame, results, show_faces_count=True):
    """Boxes + ID label + count overlay. frame ko in-place update karta hai."""
    for bbox, pid, _ in results:
        x1, y1, x2, y2 = map(int, bbox[:4])
        color = color_for_id(pid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, pid or UNKNOWN, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if show_faces_count:
        persons = len({pid for _, pid, _ in results if pid})
        cv2.putText(frame, f"Faces: {len(results)}  Persons: {persons}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    return frame
