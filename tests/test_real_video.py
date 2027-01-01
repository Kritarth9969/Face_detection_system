"""End-to-end test: real models + video. Checks:
  1) One face keeps the same ID throughout the video (left vs right is different)
  2) The next run (from the gallery file) receives the same IDs

  python tests/test_real_video.py --input path/to/two_faces.mp4

The test uses a temporary gallery file and does not modify your persons_edgeface_xxs.json.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from pc import video_detect  # noqa: E402


def run_once(video, out_base):
    """Run video_detect with --save. Skip playback."""
    video_detect.play_file = lambda *a, **k: None      # headless: no GUI needed
    video_detect.cv2.destroyAllWindows = lambda: None  # avoid this error in headless OpenCV
    argv = ["video_detect.py", "--input", video, "--save"]
    old = sys.argv
    sys.argv = argv
    try:
        video_detect.main()
    finally:
        sys.argv = old
    csv_path = os.path.join(config.OUTPUT_DIR, f"{out_base}_detections.csv")
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def split_ids(rows, split_x=500):
    """Separate left and right face IDs using bbox center x."""
    left, right = {}, {}
    for r in rows:
        if r["face_id"] == "?":
            continue
        cx = (float(r["x1"]) + float(r["x2"])) / 2
        (left if cx < split_x else right).setdefault(r["face_id"], 0)
        (left if cx < split_x else right)[r["face_id"]] += 1
    return left, right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    import tempfile
    fd, db = tempfile.mkstemp(suffix="_test_gallery.json")
    os.close(fd)
    os.remove(db)                       # path only
    config.PERSON_DB = db               # make_registry reads this attribute at call time
    base = os.path.splitext(os.path.basename(args.input))[0]

    try:
        rows1 = run_once(args.input, base)
        left1, right1 = split_ids(rows1)
        print("Run 1 left IDs:", left1)
        print("Run 1 right IDs:", right1)
        assert len(left1) == 1, f"left face has more than one ID: {left1}"
        assert len(right1) == 1, f"right face has more than one ID: {right1}"
        id_left, id_right = next(iter(left1)), next(iter(right1))
        assert id_left != id_right, "two different faces received the same ID"
        print("PASS: every face has a stable ID in run 1")

        rows2 = run_once(args.input, base)
        left2, right2 = split_ids(rows2)
        print("Run 2 left IDs:", left2)
        print("Run 2 right IDs:", right2)
        assert set(left2) == {id_left} and set(right2) == {id_right}, \
            "IDs changed in the second run (persistence failed)"
        print("PASS: the second run receives the same IDs (persistence OK)")
    finally:
        if os.path.exists(db):
            os.remove(db)
        for ext in ("_annotated.mp4", "_detections.csv"):
            p = os.path.join(config.OUTPUT_DIR, base + ext)
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
