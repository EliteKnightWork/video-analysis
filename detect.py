"""Multi-person body-pose tracking in a video using YOLOX + RTMPose.

Reads an input video, finds every person with a YOLOX detector, estimates
17 COCO body keypoints per person with RTMPose (both served by rtmlib on
ONNX Runtime), keeps a stable per-person track ID (greedy IoU matching
with motion prediction to bridge occlusions), and writes an annotated copy
of the video with, per person:
  - the body skeleton (joints + limbs)
  - a bounding box labeled with a persistent track ID

Usage:
    python detect.py --input input/input.mp4 --output output/annotated.mp4
"""

import argparse
import os

import cv2
import numpy as np
from rtmlib import Body, draw_skeleton

# Distinct BGR colors cycled over track IDs
TRACK_COLORS = [
    (0, 220, 0), (255, 200, 0), (180, 0, 255), (0, 140, 255),
    (255, 0, 120), (0, 255, 255), (255, 120, 0), (120, 255, 120),
]


def keypoint_bbox(kpts, scores, kpt_thr, pad=0.10):
    """Bounding box (x0, y0, x1, y1) around confidently detected keypoints."""
    good = kpts[scores > kpt_thr]
    if len(good) < 2:
        return None
    x0, y0 = good.min(axis=0)
    x1, y1 = good.max(axis=0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return np.array([x0 - px, y0 - py, x1 + px, y1 + py], dtype=np.float64)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def center(bbox):
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


class PersonTracker:
    """Assign persistent IDs to per-frame person boxes.

    Two matching tiers, tried in order for every detection:
      1. Greedy IoU against each live track's *predicted* box. While a
         track is unmatched its box coasts along the last observed velocity
         instead of freezing, so someone who walks behind an occluder still
         overlaps their own track when they come out the other side.
      2. Center-distance re-capture of a recently lost live track (never an
         actively matched one, so identities can't be stolen).

    A person who fully leaves the scene for more than `max_misses` frames
    gets a fresh ID on return — matching identities across long absences
    needs a learned re-ID embedding, which this tracker deliberately does
    not attempt (color histograms proved non-discriminative in testing).

    update() must be called on every frame — including frames with no
    detections — so track ages advance.
    """

    def __init__(self, iou_thr=0.25, max_misses=30):
        self.iou_thr = iou_thr
        self.max_misses = max_misses
        self.tracks = {}  # id -> {"bbox", "vel", "misses"}
        self.next_id = 1

    def update(self, bboxes):
        """Match `bboxes` to tracks; returns one track ID per bbox."""
        ids = [None] * len(bboxes)

        # Tier 1: greedy IoU against predicted boxes
        pairs = sorted(
            (
                (iou(trk["bbox"], bbox), tid, i)
                for tid, trk in self.tracks.items()
                for i, bbox in enumerate(bboxes)
            ),
            reverse=True,
        )
        matched = set()
        for score, tid, i in pairs:
            if score < self.iou_thr:
                break
            if tid in matched or ids[i] is not None:
                continue
            ids[i] = tid
            matched.add(tid)

        # Tier 2: a lost live track whose predicted center is within one
        # box diagonal of an unmatched detection re-captures it
        for i, bbox in enumerate(bboxes):
            if ids[i] is not None:
                continue
            diag = np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
            cands = [
                (np.linalg.norm(center(trk["bbox"]) - center(bbox)), tid)
                for tid, trk in self.tracks.items()
                if tid not in matched and trk["misses"] > 0
            ]
            if cands:
                dist, tid = min(cands)
                if dist < diag:
                    ids[i] = tid
                    matched.add(tid)

        # Assign fresh IDs to what's left; refresh matched tracks
        for i, bbox in enumerate(bboxes):
            tid = ids[i]
            if tid is None:
                tid = ids[i] = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "bbox": np.asarray(bbox, dtype=np.float64),
                    "vel": np.zeros(2), "misses": 0,
                }
            else:
                trk = self.tracks[tid]
                trk["vel"] = 0.6 * trk["vel"] + 0.4 * (center(bbox) - center(trk["bbox"]))
                trk["bbox"] = np.asarray(bbox, dtype=np.float64)
                trk["misses"] = 0

        # Age unmatched tracks: coast, then expire
        for tid in list(self.tracks):
            if tid in ids:
                continue
            trk = self.tracks[tid]
            trk["misses"] += 1
            if trk["misses"] > self.max_misses:
                del self.tracks[tid]
            else:
                trk["bbox"] = trk["bbox"] + np.tile(trk["vel"], 2)
                trk["vel"] = trk["vel"] * 0.9
        return ids


def put_label(frame, text, x, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="input/input.mp4")
    parser.add_argument("--output", default="output/annotated.mp4")
    parser.add_argument("--mode", default="balanced",
                        choices=["lightweight", "balanced", "performance"],
                        help="rtmlib model pair: YOLOX-tiny/RTMPose-t, "
                             "YOLOX-m/RTMPose-m or YOLOX-l/RTMPose-l")
    parser.add_argument("--kpt-thr", type=float, default=0.4,
                        help="minimum keypoint confidence to draw (default 0.4)")
    parser.add_argument("--max-misses", type=int, default=30,
                        help="frames a lost track survives before its ID is "
                             "retired (default 30)")
    parser.add_argument("--track-log", default=None,
                        help="optional CSV path to log frame,id,cx,cy per "
                             "tracked person")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    body = Body(mode=args.mode, backend="onnxruntime", device="cpu")
    tracker = PersonTracker(max_misses=args.max_misses)
    track_log = open(args.track_log, "w") if args.track_log else None
    if track_log:
        track_log.write("frame,id,cx,cy\n")

    frame_idx = 0
    person_hits = 0
    print(f"Processing {args.input}: {w}x{h} @ {fps:.1f} fps, {total} frames "
          f"(mode={args.mode})")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # keypoints: (N, 17, 2) pixel coords; scores: (N, 17)
        keypoints, scores = body(frame)

        # Keep persons with at least a few confident keypoints
        persons = []
        for kpts, scr in zip(keypoints, scores):
            bbox = keypoint_bbox(kpts, scr, args.kpt_thr)
            if bbox is not None and (scr > args.kpt_thr).sum() >= 4:
                persons.append((kpts, scr, bbox))

        # Update the tracker on every frame (even person-less ones) so
        # lost tracks age out instead of freezing in place
        ids = tracker.update([p[2] for p in persons])

        if persons:
            person_hits += 1
            frame = draw_skeleton(
                frame,
                np.stack([p[0] for p in persons]),
                np.stack([p[1] for p in persons]),
                kpt_thr=args.kpt_thr,
            )
            for (kpts, scr, bbox), tid in zip(persons, ids):
                if track_log:
                    cx, cy = center(bbox)
                    track_log.write(f"{frame_idx},{tid},{cx:.0f},{cy:.0f}\n")
                color = TRACK_COLORS[(tid - 1) % len(TRACK_COLORS)]
                x0, y0, x1, y1 = bbox.astype(int)
                cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
                put_label(frame, f"person {tid}", max(2, x0),
                          max(20, y0 - 8), color=color, scale=0.6)

        put_label(frame, f"Persons: {len(persons)}", 10, 30)
        writer.write(frame)
        if frame_idx % 50 == 0:
            print(f"  frame {frame_idx}/{total}")

    cap.release()
    writer.release()
    if track_log:
        track_log.close()

    print(f"Done. {frame_idx} frames processed "
          f"(persons detected in {person_hits}, "
          f"{tracker.next_id - 1} track IDs assigned).")
    print(f"Annotated video written to {args.output}")


if __name__ == "__main__":
    main()
