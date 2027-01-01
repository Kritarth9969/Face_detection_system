"""Tests: offline consolidation (same frame = different people), track filters, tiled detection merge.
Real models are not required.

  python tests/test_consolidate.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from core.consolidate import cluster_tracks, assign_ids  # noqa: E402
from core.detector import _nms, detect_tiled  # noqa: E402
from core.identity import FaceTracker, PersonRegistry  # noqa: E402
from core.quality import sample_weight  # noqa: E402
from tests.test_identity import FakeRecognizer, det  # noqa: E402


def run_tracker(schedule, max_missed=0):
    """schedule: list [(who, x, y)] for each round. Return tracker (tracks in archive)."""
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=max_missed, collect=True)
    for step in schedule:
        dets = []
        for who, x, y in step:
            b, k = det(x, y, size=60, who=who)
            dets.append((b[:4], k, 0.9))
        tr.update(None, dets)
    return tr, reg


def test_same_frame_faces_never_merge():
    # two different people (who=0, who=1) appear together every round: embeddings differ, but
    # for the hard-rule check, force the same embedding and two tracks in the same round.
    sched = [[(0, 100, 100), (0, 300, 100)] for _ in range(8)]
    tr, reg = run_tracker(sched)
    tracks = list(tr.archive.values())
    assert len(tracks) == 2
    clusters = cluster_tracks(tracks)
    assert len(clusters) == 2, "two faces appearing in the same frame cannot be one person"


def test_same_person_split_into_two_tracks_merges():
    # person 0 rounds 1-8 (track A), gap rounds 9-10 (track dies: max_missed=0), then rounds 11-18 (track B)
    sched = [[(0, 100, 100)] for _ in range(8)] + [[] for _ in range(2)] + [[(0, 100, 100)] for _ in range(8)]
    tr, reg = run_tracker(sched)
    tracks = list(tr.archive.values())
    assert len(tracks) == 2, "a new track should be created after the gap (test setup)"
    clusters = cluster_tracks(tracks)
    assert len(clusters) == 1, "two tracks of the same person should join one cluster"
    ids = assign_ids(clusters, reg)
    assert len(set(ids.values())) == 1


def test_different_people_different_ids():
    sched = [[(0, 100, 100)] for _ in range(6)] + [[] for _ in range(2)] + [[(3, 400, 100)] for _ in range(6)]
    tr, reg = run_tracker(sched)
    clusters = cluster_tracks(list(tr.archive.values()))
    ids = assign_ids(clusters, reg)
    assert len(set(ids.values())) == 2


def test_hand_like_low_score_track_is_not_a_person():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=0, collect=True)
    for _ in range(8):
        b, k = det(100, 100, size=60, who=0)
        tr.update(None, [(b[:4], k, 0.45)])     # low score: hand-like false positive
    clusters = cluster_tracks(list(tr.archive.values()))
    assert clusters == [], "a track with low detector score should not become a person"


def test_too_short_track_is_not_a_person():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=0, collect=True)
    for _ in range(3):                           # too few rounds (< CLUSTER_MIN_ROUNDS)
        b, k = det(100, 100, size=60, who=0)
        tr.update(None, [(b[:4], k, 0.9)])
    assert cluster_tracks(list(tr.archive.values())) == []


def test_profile_gets_lower_weight_than_frontal():
    bbox = np.array([0, 0, 60, 60], dtype=np.float32)
    frontal = np.zeros((5, 2), dtype=np.float32)
    frontal[:, 0] = [20, 40, 30, 22, 38]; frontal[:, 1] = [20, 20, 30, 45, 45]
    profile = frontal.copy(); profile[2, 0] = 75        # nose outside the eyes: profile
    assert sample_weight(bbox, profile) < sample_weight(bbox, frontal)
    assert sample_weight(bbox, profile) >= 0.25


def test_nms_keeps_highest_score_of_overlaps():
    boxes = np.array([[0, 0, 50, 50, 0.6], [2, 2, 52, 52, 0.9], [200, 200, 240, 240, 0.7]], dtype=np.float32)
    kps = np.zeros((3, 5, 2), dtype=np.float32)
    b, k = _nms(boxes, kps, 0.4)
    assert len(b) == 2 and float(b[0, 4]) == np.float32(0.9)


def test_collect_mode_never_writes_gallery_during_pass1():
    tr, reg = run_tracker([[(0, 100, 100)] for _ in range(8)])
    assert reg.persons == {}, "video pass 1 should not write an ID to the gallery"
    assert any(len(t.samples) for t in tr.archive.values())


def test_same_person_keeps_id_across_runs():
    import tempfile
    fd, db = tempfile.mkstemp(suffix=".json"); os.close(fd); os.remove(db)
    # run 1
    tr1 = FaceTracker(PersonRegistry(db, persist=True), FakeRecognizer(), iou_thresh=0.3, max_missed=0, collect=True)
    reg1 = tr1.registry
    for _ in range(8):
        b, k = det(100, 100, size=60, who=0); tr1.update(None, [(b[:4], k, 0.9)])
    pid1 = list(assign_ids(cluster_tracks(list(tr1.archive.values())), reg1).values())[0]
    reg1.save()
    # run 2 (new process, from gallery file)
    reg2 = PersonRegistry(db, persist=True)
    tr2 = FaceTracker(reg2, FakeRecognizer(), iou_thresh=0.3, max_missed=0, collect=True)
    for _ in range(8):
        b, k = det(300, 120, size=60, who=0); tr2.update(None, [(b[:4], k, 0.9)])
    pid2 = list(assign_ids(cluster_tracks(list(tr2.archive.values())), reg2).values())[0]
    os.remove(db)
    assert pid1 == pid2, "the same person should receive the same ID in the next run"


class _FakeDetector:
    """One face per tile; coordinates are inside the tile (center). Used to verify tile offsets."""

    def __init__(self, frame_shape):
        self.frame_shape = frame_shape
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        h, w = img.shape[:2]
        if self.calls == 1:                     # full frame: no detections
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        cx, cy = w // 2, h // 2                 # face at the tile center
        b = np.array([[cx - 10, cy - 10, cx + 10, cy + 10, 0.9]], np.float32)
        k = np.zeros((1, 5, 2), np.float32); k[0] = [[cx, cy]] * 5
        return b, k


def test_tiled_detection_maps_back_to_frame_coordinates():
    frame = np.zeros((400, 800, 3), np.uint8)
    fd = _FakeDetector(frame.shape)
    boxes, kpss = detect_tiled(fd, frame, grid=(2, 2), overlap=0.2)
    assert fd.calls == 5                        # full frame + 4 tiles
    assert len(boxes) == 4                      # 4 faces across 4 tiles (NMS removed nothing, locations differ)
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    # every face is inside its tile center frame, and tile offsets affect the locations
    assert all(0 <= cx <= 800 and 0 <= cy <= 400 for cx, cy in centers)
    assert len({(round(cx), round(cy)) for cx, cy in centers}) == 4


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)} tests passed")
