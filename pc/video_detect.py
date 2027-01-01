"""Face detection + stable person ID on a recorded video.
Detection: SCRFD-2.5G (full frame + overlapping tiles for distant faces) | Recognition: EdgeFace XXS

Pass 1: detection + tracking. Good embeddings are collected for each track.
Consolidate: examine all tracks and determine unique persons (two faces appearing in the same frame
            can never be one person; hands and false positives are not treated as people).
Pass 2: render the same video with final IDs and CSV. Then play back the result (read + display).

  python video_detect.py                          # prompt for the path
  python video_detect.py --input "test.mp4"
  python video_detect.py --every 1                # Most accurate, slower
  python video_detect.py --tiles 1x1              # Disable tiles (legacy, faster, may miss distant faces)
  python video_detect.py --tiles 3x2              # More tiles for large frames
  python video_detect.py --save                   # Save annotated video and CSV under outputs/
  python video_detect.py --no_save                # Keep IDs only for this run
Press 'q' in the window to quit.
"""
import argparse
import csv
import os
import tempfile
import time

import cv2

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from core.detector import FaceDetector
from core.pipeline import FaceIDPipeline, draw_results, make_registry
from core.recognizer import Recognizer

WINDOW = "SCRFD-2.5G + EdgeFace XXS - Face ID"


def parse_grid(text):
    try:
        cols, rows = [int(x) for x in text.lower().split("x")]
    except ValueError:
        raise argparse.ArgumentTypeError("--tiles format: COLSxROWS, for example 2x2 or 1x1")
    if cols < 1 or rows < 1:
        raise argparse.ArgumentTypeError("--tiles values must be greater than 0")
    return cols, rows


def collect_pass(cap, pipeline, total):
    """Pass 1. Remember (bbox, tid, score) for each frame (for later drawing)."""
    frames = []                # [(detected_this_frame, [(bbox, tid, score)])]
    current, last_results = [], None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pipeline.process(frame)
        detected = pipeline.results is not last_results
        if detected:
            current = [(tuple(float(v) for v in bbox[:4]), tid, float(score))
                       for (bbox, _, score), tid in zip(pipeline.results, pipeline.tids)]
            last_results = pipeline.results
        frames.append((detected, current))
        idx += 1
        if idx % 30 == 0 or idx == total:
            pct = idx / total * 100 if total else 0
            print(f"\rPass 1: {idx}/{total} frames ({pct:.0f}%)", end="", flush=True)
    print()
    return frames


def render_pass(cap, frames, final_ids, writer, out_size, full_res, csv_writer):
    """Pass 2. Draw final IDs; write only detection frames to the CSV."""
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= len(frames):
            break
        detected, dets = frames[idx]
        results = [(list(bbox), final_ids.get(tid), score) for bbox, tid, score in dets]
        if csv_writer is not None and detected:
            for bbox, pid, score in results:
                csv_writer.writerow([idx, pid or "?",
                                     *[round(float(v), 2) for v in bbox[:4]], round(score, 3)])
        draw_results(frame, results)
        writer.write(frame if full_res else cv2.resize(frame, out_size))
        idx += 1


def play_file(path, fps):
    """Playback. Timing is controlled by waitKey, so frames do not burst."""
    cap = cv2.VideoCapture(path)
    period = 1.0 / fps
    next_t = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(WINDOW, frame)
        next_t += period
        now = time.perf_counter()
        if now - next_t > 0.5:
            next_t = now
        wait_ms = max(1, int((next_t - now) * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            break
    cap.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Video path (prompt if omitted)")
    parser.add_argument("--every", type=int, default=config.VIDEO_EVERY_N,
                        help="Run detection every N frames (1 = most accurate)")
    parser.add_argument("--input_size", type=int, default=config.VIDEO_INPUT_SIZE,
                        help="Detector input size: 320, 480, 640, 800")
    parser.add_argument("--tiles", type=parse_grid, default=config.VIDEO_TILE_GRID,
                        help="Tiled detection grid COLSxROWS (default 2x2; 1x1 = disabled)")
    parser.add_argument("--det_thresh", type=float, default=config.VIDEO_DET_THRESH)
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD,
                        help="Match threshold (lower = one person per ID; higher = stricter)")
    parser.add_argument("--merge_thresh", type=float, default=config.CLUSTER_MERGE_THRESH,
                        help="Consolidation: cosine threshold for merging two tracks into one person")
    parser.add_argument("--display_width", type=int, default=800, help="Playback width")
    parser.add_argument("--save", action="store_true", help="Save annotated video and CSV under outputs/")
    parser.add_argument("--no_save", action="store_true", help="Do not save the gallery")
    parser.add_argument("--reset_db", action="store_true", help="Clear the gallery and start fresh")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    args = parser.parse_args()

    input_path = args.input or input("Enter the path: ").strip().strip('"').strip("'")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Video not found: {input_path}")
    base = os.path.splitext(os.path.basename(input_path))[0]

    ctx = -1 if args.cpu else config.CTX_ID
    detector = FaceDetector(config.VIDEO_MODEL, args.input_size, args.det_thresh, ctx_id=ctx)
    recognizer = Recognizer(config.RECOGNITION_MODEL, config.RECOG_THREADS)
    registry = make_registry(args.threshold, persist=not args.no_save, reset=args.reset_db)
    print(f"Gallery: {len(registry.persons)} people previously | "
          f"{'will save' if not args.no_save else 'will not save'}")
    pipeline = FaceIDPipeline(detector, recognizer, registry, every=args.every,
                              collect=True, tile_grid=args.tiles)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    try:
        print("Pass 1: detection + tracking. Processing time depends on the video length.")
        frames = collect_pass(cap, pipeline, total)
    finally:
        cap.release()

    final_ids = pipeline.consolidate(args.merge_thresh)
    registry.save()
    unique = len(set(final_ids.values()))
    print(f"Consolidation: {len(pipeline.tracker.archive)} tracks -> {unique} unique persons")

    cap = cv2.VideoCapture(input_path)
    if args.save:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        out_video = os.path.join(config.OUTPUT_DIR, f"{base}_annotated.mp4")
        out_size, full_res = (w, h), True
    else:
        fd, out_video = tempfile.mkstemp(suffix="_play_tmp.mp4")
        os.close(fd)
        scale = min(1.0, args.display_width / w)
        out_size, full_res = (int(w * scale), int(h * scale)), False
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

    csv_file = csv_writer = out_csv = None
    if args.save:
        out_csv = os.path.join(config.OUTPUT_DIR, f"{base}_detections.csv")
        csv_file = open(out_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "face_id", "x1", "y1", "x2", "y2", "score"])

    try:
        print("Pass 2: render with final IDs.")
        render_pass(cap, frames, final_ids, writer, out_size, full_res, csv_writer)
    finally:
        cap.release()
        writer.release()
        if csv_file is not None:
            csv_file.close()

    print("Pass 3: playback. Press 'q' in the window to stop.")
    play_file(out_video, fps)
    cv2.destroyAllWindows()

    if args.save:
        print(f"Saved: {out_video}")
        print(f"Saved: {out_csv}")
    else:
        os.remove(out_video)

    print(f"Unique persons in this video: {unique}  |  Gallery total: {len(registry.persons)}")


if __name__ == "__main__":
    main()
