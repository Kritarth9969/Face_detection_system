"""Set thresholds for your camera and subjects.

Folder structure (3 or more different photos for each person):
  calib/
    rahul/  1.jpg 2.jpg 3.jpg
    priya/  1.jpg 2.jpg 3.jpg

  python -m tools.calibrate --dir calib

The output provides suggested MATCH_THRESHOLD and NEW_THRESHOLD values; add them to config.py.
"""
import argparse
import itertools
import os

import cv2
import numpy as np

import config
from core.detector import FaceDetector
from core.recognizer import Recognizer

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def embed_people(det, rec, root):
    people = {}
    for name in sorted(os.listdir(root)):
        pdir = os.path.join(root, name)
        if not os.path.isdir(pdir):
            continue
        embs = []
        for fn in sorted(os.listdir(pdir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            img = cv2.imread(os.path.join(pdir, fn))
            if img is None:
                print(f"skip (could not read): {name}/{fn}")
                continue
            boxes, kpss = det.detect(img)
            if len(boxes) == 0:
                print(f"no face found: {name}/{fn}")
                continue
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            try:
                embs.append(rec.embed(img, kpss[int(np.argmax(areas))]))
            except ValueError:
                print(f"invalid face: {name}/{fn}")
        if embs:
            people[name] = embs
    return people


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="calib folder (with one sub-folder per person)")
    args = parser.parse_args()

    det = FaceDetector(config.WEBCAM_MODEL, config.WEBCAM_INPUT_SIZE, 0.5, ctx_id=config.CTX_ID)
    rec = Recognizer()
    people = embed_people(det, rec, args.dir)
    names = list(people)

    same = [float(np.dot(a, b)) for n in names
            for a, b in itertools.combinations(people[n], 2)]
    diff = [float(np.dot(a, b)) for n1, n2 in itertools.combinations(names, 2)
            for a in people[n1] for b in people[n2]]
    if not same or not diff:
        print("At least 2 people are required, each with 2+ photos.")
        return

    s, d = np.array(same), np.array(diff)
    print(f"Same person : min {s.min():.3f}  p5 {np.percentile(s, 5):.3f}  median {np.median(s):.3f}")
    print(f"Different   : max {d.max():.3f}  p95 {np.percentile(d, 95):.3f}  median {np.median(d):.3f}")

    match = round(float(np.percentile(s, 5)) - 0.02, 2)
    new = round(float(np.percentile(d, 95)) + 0.02, 2)
    print(f"\nSuggested: MATCH_THRESHOLD = {match}   NEW_THRESHOLD = {new}")
    if new >= match:
        print("Warning: same-person and different-person similarities overlap. Use more/better photos.")


if __name__ == "__main__":
    main()
