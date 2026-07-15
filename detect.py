"""Detect faces, head pose and eye gaze in a video using MediaPipe.

Reads an input video, finds every face with the full-range FaceDetection
model, runs Face Mesh (478 landmarks, iris refinement) on a crop of each
face, then writes an annotated copy of the video with, per face:
  - rectangles around the face, both eyes and the mouth
  - an estimated gaze direction (left / right / up / down / center)
  - head pose angles (pitch / yaw) from solvePnP

Usage:
    python detect.py --input input/input.mp4 --output output/annotated.mp4
"""

import argparse
import os

import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection

# Face Mesh landmark indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE_CORNERS = (362, 263)   # inner, outer
RIGHT_EYE_CORNERS = (133, 33)   # inner, outer
LEFT_EYE_LIDS = (386, 374)      # top, bottom
RIGHT_EYE_LIDS = (159, 145)     # top, bottom

# Facial feature contours (Face Mesh landmark indices) for bounding boxes
FACE_FEATURES = {
    "left eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "right eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
}
FEATURE_COLORS = {
    "face": (0, 220, 0),
    "left eye": (255, 200, 0),
    "right eye": (255, 200, 0),
    "mouth": (180, 0, 255),
}

# Landmarks + generic 3D face model points for head-pose estimation
PNP_IDS = [1, 152, 263, 33, 287, 57]  # nose, chin, eye corners, mouth corners
PNP_MODEL = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, -330.0, -65.0),     # chin
    (-225.0, 170.0, -135.0),  # left eye outer corner
    (225.0, 170.0, -135.0),   # right eye outer corner
    (-150.0, -150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0),  # right mouth corner
], dtype=np.float64)


def landmark_px(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h])


def gaze_direction(landmarks, w, h):
    """Estimate gaze from iris position relative to the eye opening.

    Returns (label, horizontal_ratio, vertical_ratio) where ratios are in
    [0, 1]; 0.5 means the iris is centered.
    """
    h_ratios, v_ratios = [], []
    for iris_ids, corners, lids in (
        (LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LIDS),
        (RIGHT_IRIS, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS),
    ):
        iris = np.mean([landmark_px(landmarks, i, w, h) for i in iris_ids], axis=0)
        inner = landmark_px(landmarks, corners[0], w, h)
        outer = landmark_px(landmarks, corners[1], w, h)
        top = landmark_px(landmarks, lids[0], w, h)
        bottom = landmark_px(landmarks, lids[1], w, h)

        eye_width = np.linalg.norm(outer - inner)
        eye_height = np.linalg.norm(bottom - top)
        if eye_width < 1 or eye_height < 1:
            continue
        # Project iris onto the inner->outer axis for a horizontal ratio
        h_ratios.append(np.dot(iris - inner, outer - inner) / eye_width**2)
        v_ratios.append(np.dot(iris - top, bottom - top) / eye_height**2)

    if not h_ratios:
        return "unknown", 0.5, 0.5

    hr, vr = float(np.mean(h_ratios)), float(np.mean(v_ratios))
    horiz = "left" if hr < 0.42 else "right" if hr > 0.58 else ""
    vert = "up" if vr < 0.35 else "down" if vr > 0.65 else ""
    label = " ".join(filter(None, (vert, horiz))) or "center"
    return label, hr, vr


def head_pose(landmarks, w, h):
    """Return (pitch, yaw) in degrees via solvePnP, or None on failure."""
    image_pts = np.array(
        [landmark_px(landmarks, i, w, h) for i in PNP_IDS], dtype=np.float64
    )
    focal = w
    cam = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        PNP_MODEL, image_pts, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rot)[0]
    pitch, yaw = angles[0], angles[1]
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return pitch, yaw


def draw_box(frame, pts, name, pad=3, label=None):
    x, y, bw, bh = cv2.boundingRect(pts)
    color = FEATURE_COLORS[name]
    cv2.rectangle(frame, (x - pad, y - pad), (x + bw + pad, y + bh + pad), color, 2)
    cv2.putText(frame, label if label is not None else name, (x - pad, y - pad - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_face_boxes(frame, landmarks, w, h):
    """Draw labeled rectangles around the whole face, both eyes and the mouth.

    Returns the face bounding rect (x, y, w, h) so callers can anchor
    per-face text to it.
    """
    all_pts = np.array(
        [(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.int32
    )
    face_rect = cv2.boundingRect(all_pts)
    draw_box(frame, all_pts, "face", pad=8)
    for name, ids in FACE_FEATURES.items():
        pts = np.array(
            [landmark_px(landmarks, i, w, h) for i in ids], dtype=np.int32
        )
        draw_box(frame, pts, name, label="eye" if "eye" in name else None)
    return face_rect


def put_label(frame, text, x, y, scale=0.7):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


class FacePoint:
    """A landmark remapped from crop coordinates to full-frame coordinates."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def detect_faces(rgb, detector, mesh, max_faces):
    """Two-stage face landmark detection that also works for small faces.

    Face Mesh's built-in detector is short-range only (faces close to the
    camera). Instead, find faces anywhere in the frame with the full-range
    FaceDetection model, crop each face with a margin, run Face Mesh on the
    crop (where the face is proportionally large), and remap the landmarks
    back to full-frame normalized coordinates.

    Returns a list of 478-landmark lists.
    """
    h, w = rgb.shape[:2]
    det_res = detector.process(rgb)
    if not det_res.detections:
        return []

    faces = []
    for det in det_res.detections[:max_faces]:
        box = det.location_data.relative_bounding_box
        # Expand the box by 50% on each side so the whole head fits the crop
        mx, my = box.width * 0.5, box.height * 0.5
        x0 = max(0, int((box.xmin - mx) * w))
        y0 = max(0, int((box.ymin - my) * h))
        x1 = min(w, int((box.xmin + box.width + mx) * w))
        y1 = min(h, int((box.ymin + box.height + my) * h))
        cw, ch = x1 - x0, y1 - y0
        if cw < 20 or ch < 20:
            continue

        mesh_res = mesh.process(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
        if not mesh_res.multi_face_landmarks:
            continue
        faces.append([
            FacePoint((x0 + lm.x * cw) / w, (y0 + lm.y * ch) / h, lm.z)
            for lm in mesh_res.multi_face_landmarks[0].landmark
        ])
    return faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="input/input.mp4")
    parser.add_argument("--output", default="output/annotated.mp4")
    parser.add_argument("--max-faces", type=int, default=5,
                        help="maximum number of faces to track (default 5)")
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

    # Full-range detector finds faces anywhere in the frame (even small,
    # distant ones); Face Mesh then runs on a crop of each detected face.
    face_detector = mp_face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5
    )
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    frame_idx = 0
    face_hits = 0
    print(f"Processing {args.input}: {w}x{h} @ {fps:.1f} fps, {total} frames")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        faces = detect_faces(rgb, face_detector, face_mesh, args.max_faces)

        if faces:
            face_hits += 1
            put_label(frame, f"Faces: {len(faces)}", 10, 30)
            for lms in faces:
                fx, fy, fw, fh = draw_face_boxes(frame, lms, w, h)
                gaze, hr, vr = gaze_direction(lms, w, h)
                # Keep per-face labels inside the frame
                text_x = max(2, min(fx - 8, w - 190))
                text_y = min(fy + fh + 28, h - 30)
                put_label(frame, f"Gaze: {gaze}", text_x, text_y, scale=0.55)
                hp = head_pose(lms, w, h)
                if hp:
                    put_label(
                        frame,
                        f"pitch={hp[0]:+.0f} yaw={hp[1]:+.0f}",
                        text_x, text_y + 22, scale=0.55,
                    )
        else:
            put_label(frame, "Faces: 0", 10, 30)

        writer.write(frame)
        if frame_idx % 50 == 0:
            print(f"  frame {frame_idx}/{total}")

    cap.release()
    writer.release()
    face_detector.close()
    face_mesh.close()

    print(f"Done. {frame_idx} frames processed "
          f"(faces detected in {face_hits}).")
    print(f"Annotated video written to {args.output}")


if __name__ == "__main__":
    main()
