#!/bin/sh
# usage: scripts/run_demo.sh VIDEO.mp4 driving_vision.onnx [START_SECONDS]
cd "$(dirname "$0")/.." && python3 scripts/render_demo.py "$1" media/demo_rerun.mp4 --onnx "$2" --start "${3:-20}" --seconds 12
