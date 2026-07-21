# Video Multi-Person Pose Tracking

Detects and tracks **multiple people** in a video and writes an annotated
copy showing, per person:

- the 17-keypoint COCO body skeleton (joints + limbs)
- a bounding box with a **persistent track ID** (`person 1`, `person 2`, …)
- a per-frame person count

## How it works

The pipeline uses the detector + pose-estimator combo popularized by
OpenMMLab, served through [rtmlib](https://github.com/Tau-J/rtmlib) on
ONNX Runtime (CPU, no GPU required):

1. **YOLOX** finds every person in the frame.
2. **RTMPose** estimates 17 body keypoints on each person crop. RTMPose is
   designed for real-time multi-person pose estimation, with better accuracy
   and occlusion handling than MediaPipe-style single-shot solutions.
3. A lightweight **tracker** keeps each person's ID stable through
   occlusions and detector flicker: IoU matching against motion-predicted
   boxes, plus distance-based re-capture of recently lost tracks (up to
   `--max-misses` frames, default 30). Someone who fully leaves the scene
   and returns later gets a new ID — persistent identity across absences
   would need a learned re-ID embedding (e.g. OSNet), not shipped here.

## Project layout

```
video-analysis/
├── detect.py         # detection + tracking script (runs inside the container)
├── Dockerfile
├── requirements.txt
├── run.sh            # build (if needed) + run helper
├── input/            # put your source video here
└── output/           # annotated video is written here
```

## Run it

Requires Docker. Place your video at `input/input.mp4`, then:

```bash
./run.sh                                  # processes input/input.mp4
./run.sh input/other.mp4 output/other.mp4 # custom input/output
./run.sh input/input.mp4 output/annotated.mp4 --mode lightweight
```

The first run builds the image (the ONNX checkpoints are downloaded at
build time, so the container needs no network access when it runs). Set
`REBUILD=1 ./run.sh` to force a rebuild after code changes.

Or manually:

```bash
docker build -t video-multi-pose .
docker run --rm -v "$(pwd):/app/data" video-multi-pose \
    --input /app/data/input/input.mp4 \
    --output /app/data/output/annotated.mp4
```

## Options (passed through to `detect.py`)

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `balanced` | Model pair: `lightweight` (YOLOX-tiny + RTMPose-t), `balanced` (YOLOX-m + RTMPose-m), `performance` (YOLOX-l + RTMPose-l) |
| `--kpt-thr` | `0.4` | Minimum keypoint confidence to draw / count |
| `--max-misses` | `30` | Frames a lost track survives before its ID is retired |
| `--track-log` | off | CSV path to log `frame,id,cx,cy` for every tracked person |

Only the `balanced` checkpoints are baked into the image; other modes
download their models on first use, which needs network access inside the
container and a writable model cache (`$HOME/.cache/rtmlib`).

## Tuning notes

- Raise `--kpt-thr` (e.g. `0.6`) to suppress low-confidence limbs on
  partially occluded people; lower it to keep more of the skeleton.
- For fast-moving subjects or low-fps video, lower `iou_thr` in
  `PersonTracker` (see `detect.py`) or raise `--max-misses`.
- Output is written with the `mp4v` codec; re-encode with ffmpeg if you
  need H.264 or browser playback.
