"""Identity: persistent gallery + track-level voting. An ID does not change from one frame.

Rules:
  1. The gallery (PERSON_DB) stores multiple embeddings for each ID. The same ID appears in the next run.
  2. A track receives an ID when CONFIRM_VOTES good frames vote for the same ID.
  3. A new ID is created when ENROLL_CONFIRM good frames clearly indicate a "new face".
     The gray zone (NEW_THRESHOLD..MATCH_THRESHOLD) produces no decision, preventing duplicate IDs.
  4. A confirmed track's ID does not change until SWITCH_VOTES reach a majority.
  5. If fast motion lowers IoU, center distance is used to retain the same track.
  6. Blurry, profile, or small faces (quality gate) do not vote.
"""
import collections
import json
import os
import re
import itertools

import numpy as np

import config
from core.quality import assess, sample_weight
from core.recognizer import align_face

NEW = "__new__"          # vote token: "this face is not in the gallery"


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else None


def size_thresholds(size, match, new):
    """Adjust (match, new) thresholds based on face size. Small faces are stricter."""
    if size is None:
        return match, new
    if size <= config.SMALL_FACE_PX:
        t = 1.0
    elif size >= config.LARGE_FACE_PX:
        t = 0.0
    else:
        t = (config.LARGE_FACE_PX - size) / (config.LARGE_FACE_PX - config.SMALL_FACE_PX)
    m = match + t * (config.SMALL_MATCH_THRESHOLD - config.MATCH_THRESHOLD)
    n = new + t * (config.SMALL_NEW_THRESHOLD - config.NEW_THRESHOLD)
    return m, min(n, m)


class PersonRegistry:
    def __init__(self, db_path=config.PERSON_DB, threshold=config.MATCH_THRESHOLD, persist=True,
                 new_threshold=config.NEW_THRESHOLD):
        """persist=False: IDs remain in memory only (nothing is saved after the run)."""
        self.db_path = db_path if persist else None
        self.threshold = threshold
        self.new_threshold = min(new_threshold, threshold)
        self.persons = {}       # {"P-001": [emb, ...]}  (emb unit-normalized)
        self.next_num = 1
        self.dirty = False
        self._load()

    # ---- persistence -------------------------------------------------------
    def _load(self):
        if not self.db_path or not os.path.isfile(self.db_path):
            return
        with open(self.db_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "persons" in data:                       # new format
            raw = data["persons"]
            self.next_num = int(data.get("next_num", 1))
        else:                                       # legacy flat format {pid: [embs]}
            raw = data

        for pid, embs in raw.items():
            clean = [v for v in (unit(e) for e in embs) if v is not None]
            if clean:
                self.persons[pid] = clean

        nums = [int(m.group(1)) for pid in self.persons
                if (m := re.fullmatch(r"P-(\d{1,6})", pid))]
        if nums:
            self.next_num = max(self.next_num, max(nums) + 1)

    def save(self):
        if not self.db_path or not self.dirty:
            return
        data = {
            "next_num": self.next_num,
            "persons": {pid: [e.tolist() for e in embs] for pid, embs in self.persons.items()},
        }
        tmp = self.db_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.db_path)       # atomic: preserves the old file if a crash occurs
        self.dirty = False

    def reset(self):
        self.persons.clear()
        self.next_num = 1
        self.dirty = True
        if self.db_path and os.path.isfile(self.db_path):
            os.remove(self.db_path)
            self.dirty = False

    # ---- matching ----------------------------------------------------------
    def best(self, emb):
        """(best_pid, best_sim) in the gallery. Returns (None, -1) when empty."""
        best_id, best_sim = None, -1.0
        for pid, embs in self.persons.items():
            sims = [float(np.dot(emb, e)) for e in embs if e.shape == emb.shape]
            if sims and max(sims) > best_sim:
                best_id, best_sim = pid, max(sims)
        return best_id, best_sim

    def find(self, emb, size=None):
        """(pid, sim) if it exceeds the size-adjusted threshold; otherwise (None, sim)."""
        m, _ = size_thresholds(size, self.threshold, self.new_threshold)
        pid, sim = self.best(emb)
        if pid is not None and sim >= m:
            return pid, sim
        return None, sim

    def is_new(self, sim, size=None):
        """True if similarity is low enough that the face is absent from the gallery (size-adjusted)."""
        _, n = size_thresholds(size, self.threshold, self.new_threshold)
        return sim < n

    def enroll(self, embs):
        """Create a new ID. embs: one or more unit embeddings."""
        new_id = f"P-{self.next_num:03d}"
        self.next_num += 1
        self.persons[new_id] = [e for e in embs[:config.MAX_EMB_PER_PERSON]]
        self.dirty = True
        return new_id

    def add_sample(self, pid, emb):
        """Add a new angle to the gallery. When full, replace the most similar (redundant) sample."""
        embs = self.persons[pid]
        if len(embs) < config.MAX_EMB_PER_PERSON:
            embs.append(emb)
        else:
            sims = [float(np.dot(emb, e)) for e in embs]
            embs[int(np.argmax(sims))] = emb
        self.dirty = True

    def assign(self, emb):
        """Assign an ID directly for one embedding (simple use / tests). No track voting."""
        pid, sim = self.find(emb)
        if pid is not None:
            if sim < config.UPDATE_BELOW:
                self.add_sample(pid, emb)
            return pid
        return self.enroll([emb])


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _size(b):
    return max(b[2] - b[0], b[3] - b[1]) + 1e-6


class Track:
    def __init__(self, bbox, tid=0):
        self.tid = tid
        self.bbox = bbox
        self.size = None
        self.pid = None
        self.missed = 0
        self.last_rec = -10**9
        self.last_collect = -10**9
        self.votes = collections.deque(maxlen=config.VOTE_WINDOW)
        self.new_embs = collections.deque(maxlen=config.ENROLL_SAMPLES)
        self.samples = []       # [(unit_emb, weight)] for offline consolidation (video)
        self.rounds = set()     # Detection rounds in which this track appeared (co-occurrence; video only)
        self.sizes = collections.deque(maxlen=200)   # Face size (for median)
        self.scores = collections.deque(maxlen=200)   # detector score (false positive filter)

    def add_sample(self, emb, weight):
        if len(self.samples) < config.TRACK_MAX_SAMPLES:
            self.samples.append((emb, weight))
            return
        i = min(range(len(self.samples)), key=lambda k: self.samples[k][1])
        if weight > self.samples[i][1]:
            self.samples[i] = (emb, weight)


class FaceTracker:
    """Tracks faces across frames and determines IDs with track-level voting.

    collect=True (video): stores good embeddings for every track so offline
    consolidation at the end of the pipeline can determine the correct ID.
    """

    def __init__(self, registry, recognizer, iou_thresh=config.TRACK_IOU_THRESH,
                 max_missed=config.TRACK_MAX_MISSED, collect=False):
        self.registry = registry
        self.recognizer = recognizer
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.collect = collect
        self.tracks = []
        self.archive = {}       # tid -> Track (retained after the track ends for video consolidation)
        self.round = 0
        self.next_tid = 1
        self.last_tids = []

    @staticmethod
    def _unpack(d):
        bbox = np.asarray(d[0], dtype=np.float32)[:4]
        kps = np.asarray(d[1], dtype=np.float32).reshape(5, 2)
        score = float(d[2]) if len(d) > 2 else 1.0
        return bbox, kps, score

    # ---- association -------------------------------------------------------
    def _associate(self, dets):
        """Detection -> track mapping. Uses IoU first, then center distance (for fast motion)."""
        pairs = []
        for di, (bbox, _, _) in enumerate(dets):
            for ti, t in enumerate(self.tracks):
                s = iou(t.bbox, bbox)
                if s >= self.iou_thresh:
                    pairs.append((s, di, ti))
        pairs.sort(reverse=True)

        mapping, used = {}, set()
        for _, di, ti in pairs:
            if di in mapping or ti in used:
                continue
            mapping[di] = self.tracks[ti]
            used.add(ti)

        for di, (bbox, _, _) in enumerate(dets):
            if di in mapping:
                continue
            cx, cy = _center(bbox)
            best, best_d, best_ti = None, None, None
            for ti, t in enumerate(self.tracks):
                if ti in used:
                    continue
                tx, ty = _center(t.bbox)
                d = float(np.hypot(cx - tx, cy - ty))
                scale = max(_size(bbox), _size(t.bbox))
                ratio = _size(bbox) / _size(t.bbox)
                if d <= config.TRACK_CENTER_FRAC * scale and 0.5 <= ratio <= 2.0:
                    if best_d is None or d < best_d:
                        best, best_d, best_ti = t, d, ti
            if best is not None:
                mapping[di] = best
                used.add(best_ti)
        return mapping

    # ---- main --------------------------------------------------------------
    def update(self, frame, detections):
        """detections: [(bbox, kps)] or [(bbox, kps, score)]  ->  [(bbox, pid)] same order.

        Each detection's track tid is stored in self.last_tids in the same order.
        """
        self.round += 1
        dets = [self._unpack(d) for d in detections]
        mapping = self._associate(dets)

        touched, results, tids = set(), [], []
        for di, (bbox, kps, score) in enumerate(dets):
            t = mapping.get(di)
            if t is None:
                t = Track(bbox, self.next_tid)
                self.next_tid += 1
                self.tracks.append(t)
                if self.collect:                 # only for video consolidation (avoid memory growth on Pi)
                    self.archive[t.tid] = t
            t.bbox = bbox
            t.missed = 0
            touched.add(id(t))
            self._observe(frame, t, bbox, kps, score)
            results.append((bbox, t.pid))
            tids.append(t.tid)

        for t in self.tracks:
            if id(t) not in touched:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        self.last_tids = tids
        return results

    def _observe(self, frame, t, bbox, kps, score):
        """Create a vote/sample for this track from one frame (good-quality frames only)."""
        size = float(min(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        t.size = size
        t.sizes.append(size)
        t.scores.append(float(score))
        if self.collect:
            t.rounds.add(self.round)

        confirmed_fresh = t.pid is not None and self.round - t.last_rec < config.RECHECK_EVERY
        collect_due = self.collect and self.round - t.last_collect >= config.COLLECT_EVERY
        if confirmed_fresh and not collect_due:
            return                                   # confirmed track: do not run recognition on every frame

        match_ok, enroll_ok = True, True
        if frame is not None:                        # tests me frame=None, quality skip
            try:
                aligned = align_face(frame, kps)
            except ValueError:
                return
            yaw_max = config.YAW_MAX_COLLECT if self.collect else None
            match_ok, enroll_ok = assess(bbox, kps, score, aligned, yaw_max)
        if not match_ok:
            return

        try:
            emb = self.recognizer.embed(frame, kps)
        except ValueError:
            return
        weight = sample_weight(bbox, kps) if frame is not None else 1.0
        t.last_collect = self.round
        if self.collect:
            t.add_sample(emb, weight)
            return                                   # video: final ID comes from offline consolidation; do not update gallery live
        if confirmed_fresh:
            return
        t.last_rec = self.round

        pid, sim = self.registry.find(emb, size)
        if pid is not None:
            t.votes.append(pid)
            if pid == t.pid and sim < config.UPDATE_BELOW and enroll_ok:
                self.registry.add_sample(pid, emb)   # new angle: make the gallery richer
        elif enroll_ok and self.registry.is_new(sim, size):
            t.votes.append(NEW)
            t.new_embs.append(emb)
        # else: gray zone -> no vote (avoid wrong-ID risk)

        self._decide(t)

    def _decide(self, t):
        if not t.votes:
            return
        counts = collections.Counter(t.votes)
        top, n = counts.most_common(1)[0]

        if top == NEW:
            if t.pid is None and n >= config.ENROLL_CONFIRM and t.new_embs:
                emb = unit(np.mean(np.stack(list(t.new_embs)), axis=0))
                # A second track may already have enrolled this person; check again first
                pid, _ = self.registry.find(emb, t.size)
                if pid is None:
                    pid = self.registry.enroll(list(t.new_embs))
                t.pid = pid
                t.votes.clear()
                t.new_embs.clear()
            return

        if t.pid is None:
            if n >= config.CONFIRM_VOTES:
                t.pid = top
                t.votes.clear()
        elif top != t.pid and n >= config.SWITCH_VOTES:
            t.pid = top
            t.votes.clear()
