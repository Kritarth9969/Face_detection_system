"""Offline ID consolidation (video only). This corrects cases where one person receives multiple IDs.

The complete video is available, so at the end of pass 1 all track embeddings can be examined together.
Rules:
  0. Track filter: tracks with too few detection rounds or low detector scores (hands/chairs) are not persons.
  1. Compute each track's weighted-average embedding (profile/small faces have lower weight).
  2. Agglomerative merge: merge the most similar clusters while cosine >= CLUSTER_MERGE_THRESH.
  3. HARD RULE: clusters whose tracks appear together in any detection round are never merged
     (two different faces in one frame = two different people).
  4. Match each cluster against the gallery; create a new ID if unmatched. One gallery ID cannot represent two clusters in a run.
"""
import itertools

import numpy as np

import config
from core.identity import unit


def _is_person_track(t, min_samples):
    """Is this track a person candidate? Too few samples, rounds, or low score means no (hands, chairs, etc.)."""
    if len(t.samples) < min_samples or len(t.rounds) < config.CLUSTER_MIN_ROUNDS:
        return False
    return float(np.median(list(t.scores))) >= config.CLUSTER_MIN_FACE_SCORE if t.scores else False


def _build_candidates(tracks, min_samples):
    cands = []
    for t in tracks:
        if not _is_person_track(t, min_samples):
            continue
        vec = np.zeros_like(t.samples[0][0])
        w_sum = 0.0
        for emb, w in t.samples:
            vec += w * emb
            w_sum += w
        cands.append({
            "tids": [t.tid],
            "vec": vec,                       # Weighted sum (normalized before use)
            "rounds": set(t.rounds),
            "samples": list(t.samples),
            "w": w_sum,
            "size": float(np.median(t.sizes)) if t.sizes else None,
        })
    return cands


def cluster_tracks(tracks, merge_thresh=config.CLUSTER_MERGE_THRESH,
                   min_samples=config.CLUSTER_MIN_SAMPLES):
    """Groups tracks into persons. Returns a list of cluster dictionaries."""
    cands = _build_candidates(tracks, min_samples)
    while len(cands) > 1:
        V = np.stack([unit(c["vec"]) for c in cands])
        S = V @ V.T
        best, best_s = None, merge_thresh
        for i, j in itertools.combinations(range(len(cands)), 2):
            if S[i, j] < best_s:
                continue
            if cands[i]["rounds"] & cands[j]["rounds"]:
                continue                      # Both in the same frame = different people
            best, best_s = (i, j), S[i, j]
        if best is None:
            break
        i, j = best
        a, b = cands[i], cands[j]
        a["tids"] += b["tids"]
        a["vec"] = a["vec"] + b["vec"]
        a["rounds"] |= b["rounds"]
        a["samples"] += b["samples"]
        a["w"] += b["w"]
        if a["size"] is not None and b["size"] is not None:
            a["size"] = (a["size"] + b["size"]) / 2.0
        del cands[j]
    return cands


def assign_ids(clusters, registry):
    """Cluster -> gallery ID. Return: {tid: pid}."""
    tid_to_pid = {}
    used = set()
    for c in sorted(clusters, key=lambda c: -c["w"]):   # Larger (higher weight) clusters first
        emb = unit(c["vec"])
        pid, _ = registry.find(emb, c["size"])
        if pid is not None and pid in used:
            pid = None                         # One gallery ID cannot represent two clusters
        if pid is None:
            top = sorted(c["samples"], key=lambda s: -s[1])[:config.ENROLL_SAMPLES * 2]
            pid = registry.enroll([e for e, _ in top])
        else:
            for e, _ in sorted(c["samples"], key=lambda s: -s[1])[:2]:
                if float(np.dot(e, emb)) < config.UPDATE_BELOW:
                    registry.add_sample(pid, e)
        used.add(pid)
        for tid in c["tids"]:
            tid_to_pid[tid] = pid
    return tid_to_pid
