#!/bin/sh
# Person detector for task/people.py: YOLO11n (COCO) from Ultralytics, exported to ONNX so the bed runs it with
# OpenCV DNN (no PyTorch in the ROS environment). The weights are Ultralytics' (AGPL-3.0) and are not part of this
# repository: this script downloads and converts them into models/ (git-ignored), in a throwaway Python venv.
set -e
cd "$(dirname "$0")/.."
mkdir -p models
[ -f models/yolo11n.onnx ] && { echo "models/yolo11n.onnx is there"; exit 0; }
python3 -m venv out/yolo_venv
out/yolo_venv/bin/pip install -q ultralytics onnx
cd models && ../out/yolo_venv/bin/yolo export model=yolo11n.pt format=onnx imgsz=640 opset=12 simplify=False
echo "models/yolo11n.onnx ready"
