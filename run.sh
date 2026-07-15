#!/usr/bin/env bash
# Build the image and run detection on a video.
# Usage: ./run.sh [input_video] [output_video]
set -e

INPUT="${1:-input/input.mp4}"
OUTPUT="${2:-output/annotated.mp4}"

# Build only if the image is missing (or REBUILD=1 is set)
if [ -n "$REBUILD" ] || ! docker image inspect video-pose-gaze >/dev/null 2>&1; then
    docker build -t video-pose-gaze .
fi
mkdir -p output
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd):/app/data" video-pose-gaze \
    --input "/app/data/$INPUT" --output "/app/data/$OUTPUT"
