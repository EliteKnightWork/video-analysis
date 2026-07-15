# Video Face, Head-Pose & Eye-Gaze Detection

Simple Python project that detects **faces**, **head pose** and **eye gaze**
in a video using [MediaPipe](https://developers.google.com/mediapipe) and OpenCV.
It runs inside Docker, so no local Python setup is needed.

## What it does

For every frame of the input video it:

- Finds every face with the **full-range FaceDetection** model (works for
  small/distant faces too), then runs **Face Mesh** (478 landmarks with iris
  refinement) on a crop of each face
- Draws rectangles around each **face**, both **eyes** and the **mouth**
- Estimates **gaze direction** (left / right / up / down / center) from the
  iris position inside the eye opening
- Estimates **head pose** (pitch / yaw in degrees) with `cv2.solvePnP`
- Writes an annotated video to `output/`

## Project layout

```
video-analysis/
├── detect.py          # detection script
├── Dockerfile
├── requirements.txt
├── run.sh             # build + run helper
├── input/input.mp4    # the input video (fixed name)
└── output/            # annotated videos are written here
```

## Run it

Place your video at `input/input.mp4`, then:

```bash
./run.sh                                  # processes input/input.mp4
./run.sh input/other.mp4 output/other.mp4 # custom input/output
```

Or manually:

```bash
docker build -t video-pose-gaze .
docker run --rm -v "$(pwd):/app/data" video-pose-gaze \
    --input /app/data/input/input.mp4 \
    --output /app/data/output/annotated.mp4
```

## Notes

- Gaze thresholds (in `gaze_direction()` in `detect.py`) can be tuned:
  the horizontal/vertical ratios are 0.5 when the iris is centered.
- Up to 5 faces are tracked simultaneously, each with its own boxes and
  gaze/head-pose label (`--max-faces N` to change).
- Output is written with the `mp4v` codec; re-encode with ffmpeg if you
  need H.264.
