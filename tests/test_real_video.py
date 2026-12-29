"""End-to-end test: real models + video. Ye check karta hai:
  1) Ek chehre ka ID poore video me same rehta hai (left vs right alag)
  2) Doosri run me (gallery file se) wahi IDs milti hain

  python tests/test_real_video.py --input path/to/two_faces.mp4

Test ek temporary gallery file use karta hai, aapki persons_edgeface_xxs.json ko nahi chhedta.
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
    """video_detect ko --save ke saath chalao. Playback skip."""
    video_detect.play_file = lambda *a, **k: None      # headless: GUI nahi chahiye
    video_detect.cv2.destroyAllWindows = lambda: None  # headless OpenCV par ye error deta hai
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
    """Left aur right chehre ke IDs (bbox center x se)."""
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
    os.remove(db)                       # sirf path chahiye
    config.PERSON_DB = db               # make_registry isi attribute ko call time par padhta hai
    base = os.path.splitext(os.path.basename(args.input))[0]

    try:
        rows1 = run_once(args.input, base)
        left1, right1 = split_ids(rows1)
        print("Run 1 left IDs:", left1)
        print("Run 1 right IDs:", right1)
        assert len(left1) == 1, f"left chehre ke ek se zyada ID: {left1}"
        assert len(right1) == 1, f"right chehre ke ek se zyada ID: {right1}"
        id_left, id_right = next(iter(left1)), next(iter(right1))
        assert id_left != id_right, "do alag chehron ko same ID mili"
        print("PASS: run 1 me har chehra ek hi ID pe stable hai")

        rows2 = run_once(args.input, base)
        left2, right2 = split_ids(rows2)
        print("Run 2 left IDs:", left2)
        print("Run 2 right IDs:", right2)
        assert set(left2) == {id_left} and set(right2) == {id_right}, \
            "doosri run me IDs badal gayin (persistence fail)"
        print("PASS: doosri run me wahi IDs milin (persistence OK)")
    finally:
        if os.path.exists(db):
            os.remove(db)
        for ext in ("_annotated.mp4", "_detections.csv"):
            p = os.path.join(config.OUTPUT_DIR, base + ext)
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
