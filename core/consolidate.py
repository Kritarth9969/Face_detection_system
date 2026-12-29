"""Offline ID consolidation (sirf video ke liye). Ek hi insaan ko do ID milne ki galti yahan theek hoti hai.

Video poora pehle se available hai, isliye pass 1 ke end par saare tracks ke embeddings ek saath
dekh sakte hain. Rules:
  0. Track filter: kam detection rounds ya kam detector score (haath/kursi) wale tracks person nahi.
  1. Har track ka weighted average embedding (profile/chhote chehre kam weight).
  2. Agglomerative merge: sabse milte-julte do clusters tab tak jodo jab tak cosine >= CLUSTER_MERGE_THRESH.
  3. HARD RULE: jin do clusters ke tracks kisi bhi ek detection round me saath dikhe, wo kabhi nahi jude
     (ek frame me do alag chehre = do alag log).
  4. Har cluster ko gallery se match karo; match na ho to naya ID. Ek run me ek gallery ID do clusters ko nahi.
"""
import itertools

import numpy as np

import config
from core.identity import unit


def _is_person_track(t, min_samples):
    """Track ko person candidate maano? Kam samples, kam rounds ya kam score = nahi (haath, kursi, etc)."""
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
            "vec": vec,                       # weighted sum (normalize karke use karte hain)
            "rounds": set(t.rounds),
            "samples": list(t.samples),
            "w": w_sum,
            "size": float(np.median(t.sizes)) if t.sizes else None,
        })
    return cands


def cluster_tracks(tracks, merge_thresh=config.CLUSTER_MERGE_THRESH,
                   min_samples=config.CLUSTER_MIN_SAMPLES):
    """Tracks ko persons me group karta hai. Return: list of cluster dicts."""
    cands = _build_candidates(tracks, min_samples)
    while len(cands) > 1:
        V = np.stack([unit(c["vec"]) for c in cands])
        S = V @ V.T
        best, best_s = None, merge_thresh
        for i, j in itertools.combinations(range(len(cands)), 2):
            if S[i, j] < best_s:
                continue
            if cands[i]["rounds"] & cands[j]["rounds"]:
                continue                      # same frame me dono = alag log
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
    for c in sorted(clusters, key=lambda c: -c["w"]):   # bade (zyada weight) clusters pehle
        emb = unit(c["vec"])
        pid, _ = registry.find(emb, c["size"])
        if pid is not None and pid in used:
            pid = None                         # ek gallery ID do clusters ko nahi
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
