#!/usr/bin/env bash
# Build the image and run multi-person pose tracking on a video.
# Usage: ./run.sh [input_video] [output_video] [extra detect.py args...]
set -e

INPUT="${1:-input/input.mp4}"
OUTPUT="${2:-output/annotated.mp4}"

# Build only if the image is missing (or REBUILD=1 is set)
if [ -n "$REBUILD" ] || ! docker image inspect video-multi-pose >/dev/null 2>&1; then
    docker build -t video-multi-pose .
fi
mkdir -p output
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd):/app/data" video-multi-pose \
    --input "/app/data/$INPUT" --output "/app/data/$OUTPUT" "${@:3}"
