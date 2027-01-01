"""Unit tests: identity and tracker logic. Real models are not required.

  python -m pytest tests/        # or
  python tests/test_identity.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.identity import FaceTracker, PersonRegistry  # noqa: E402


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def rand_unit(rng, dim=512):
    return unit(rng.standard_normal(dim))


def tmp_db():
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.remove(path)          # no file is needed, only the path
    return path


# ---- gallery ---------------------------------------------------------------

def test_same_person_same_id_across_runs():
    rng = np.random.default_rng(0)
    db = tmp_db()
    a = rand_unit(rng)

    reg1 = PersonRegistry(db, threshold=0.4)
    pid1 = reg1.assign(a)
    reg1.save()

    reg2 = PersonRegistry(db, threshold=0.4)
    a2 = unit(a + 0.05 * rng.standard_normal(512))
    assert reg2.assign(a2) == pid1, "the next run should receive the same ID"
    os.remove(db)


def test_new_person_gets_new_id_and_counter_continues():
    rng = np.random.default_rng(1)
    db = tmp_db()
    reg = PersonRegistry(db, threshold=0.4)
    p1 = reg.assign(rand_unit(rng))
    p2 = reg.assign(rand_unit(rng))
    assert p1 != p2
    reg.save()

    reg2 = PersonRegistry(db, threshold=0.4)
    p3 = reg2.assign(rand_unit(rng))
    assert p3 not in (p1, p2)
    assert p3 == "P-003"
    os.remove(db)


def test_non_persist_mode_writes_nothing():
    rng = np.random.default_rng(2)
    db = tmp_db()
    reg = PersonRegistry(db, threshold=0.4, persist=False)
    reg.assign(rand_unit(rng))
    reg.save()
    assert not os.path.exists(db)


def test_legacy_flat_format_loads():
    rng = np.random.default_rng(3)
    db = tmp_db()
    a = rand_unit(rng).tolist()
    with open(db, "w") as f:
        json.dump({"P-ABCDEF12": [a]}, f)
    reg = PersonRegistry(db, threshold=0.4)
    assert "P-ABCDEF12" in reg.persons
    assert reg.assign(np.asarray(a, dtype=np.float32)) == "P-ABCDEF12"
    os.remove(db)


def test_reset_clears_gallery():
    rng = np.random.default_rng(4)
    db = tmp_db()
    reg = PersonRegistry(db, threshold=0.4)
    reg.assign(rand_unit(rng))
    reg.save()
    reg.reset()
    assert reg.persons == {} and not os.path.exists(db)


def test_gray_zone_does_not_create_new_id():
    rng = np.random.default_rng(5)
    reg = PersonRegistry(None, threshold=0.4, new_threshold=0.25, persist=False)
    base = rand_unit(rng)
    reg.enroll([base])
    # sim ~0.32: below match, above new-person threshold -> gray zone
    mid = unit(0.32 * base + np.sqrt(1 - 0.32 ** 2) * unit(rng.standard_normal(512)))
    pid, sim = reg.find(mid)
    assert pid is None and 0.25 < sim < 0.4
    assert len(reg.persons) == 1


# ---- tracker: FakeRecognizer ----------------------------------------------

class FakeRecognizer:
    """Select identity using kps[0][0]: one identity = one orthogonal vector."""

    def __init__(self, dim=512, n=8):
        rng = np.random.default_rng(7)
        self.vecs = [rand_unit(rng, dim) for _ in range(n)]
        self.rng = np.random.default_rng(8)

    def embed(self, frame, kps):
        idx = int(round(float(kps[0][0])))
        return unit(self.vecs[idx] + 0.02 * self.rng.standard_normal(len(self.vecs[idx])))


def det(x, y, size=60, who=0):
    bbox = np.array([x, y, x + size, y + size, 0.9], dtype=np.float32)
    kps = np.zeros((5, 2), dtype=np.float32)
    kps[0, 0] = who
    return bbox, kps


def test_id_appears_only_after_confirmation():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    first = tr.update(None, [(det(100, 100, who=0)[0][:4], det(100, 100, who=0)[1])])[0][1]
    assert first is None, "an ID should not be determined from one frame"


def test_tracker_keeps_id_while_face_moves():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    ids = []
    for step in range(12):
        b, k = det(100 + step * 3, 100 + step, who=0)
        ids.append(tr.update(None, [(b[:4], k)])[0][1])
    assert ids[3] is not None
    assert len(set(ids[3:])) == 1, "the ID should not change"


def test_id_stable_over_many_recheck_rounds():
    """The same ID remains after RECHECK_EVERY (recognition runs again)."""
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    ids = []
    for step in range(30):
        b, k = det(100, 100, who=6)
        ids.append(tr.update(None, [(b[:4], k)])[0][1])
    assert ids[5] is not None and len(set(ids[5:])) == 1
    assert len(reg.persons) == 1


def test_tracker_two_people_two_ids():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    p1 = p2 = None
    for step in range(8):
        d1 = det(50 + step, 50, who=0)
        d2 = det(300 + step, 50, who=1)
        res = tr.update(None, [(d1[0][:4], d1[1]), (d2[0][:4], d2[1])])
        if step == 3:
            p1, p2 = res[0][1], res[1][1]
        elif step > 3:
            assert res[0][1] == p1 and res[1][1] == p2
    assert p1 is not None and p2 is not None and p1 != p2


def test_fast_motion_keeps_id():
    """Even if frame-to-frame IoU drops below 0.3 (fast motion), the track/ID remains."""
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    ids = []
    for step in range(8):
        b, k = det(100 + step * 40, 100, who=4)
        ids.append(tr.update(None, [(b[:4], k)])[0][1])
    assert ids[3] is not None and len(set(ids[3:])) == 1
    assert len(reg.persons) == 1


def test_track_survives_one_missed_detection():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=5)
    pid = None
    for i in range(3):
        b, k = det(100 + i, 100, who=2)
        pid = tr.update(None, [(b[:4], k)])[0][1]
    assert pid is not None
    tr.update(None, [])                          # no face found in one round
    b2, k2 = det(105, 100, who=2)
    assert tr.update(None, [(b2[:4], k2)])[0][1] == pid
    assert len(reg.persons) == 1, "a new ID should not have been created"


def test_track_dies_after_max_missed():
    reg = PersonRegistry(None, threshold=0.4, persist=False)
    tr = FaceTracker(reg, FakeRecognizer(), iou_thresh=0.3, max_missed=2)
    b, k = det(100, 100, who=3)
    tr.update(None, [(b[:4], k)])
    for _ in range(3):
        tr.update(None, [])
    assert tr.tracks == []


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")
