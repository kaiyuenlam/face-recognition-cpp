#!/usr/bin/env bash
# Downloads the ONNX models used by the app into models/.
#
# These exact versions are pinned for OpenCV 4.6 compatibility: the newer
# 2023mar YuNet model requires OpenCV >= 4.8.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models

BASE="https://github.com/opencv/opencv_zoo/raw/7e062e54cf5410c09b795ff71b4a255e58498c79/models"

echo "Downloading YuNet face detection model..."
curl -L --fail -o models/face_detection_yunet_2022mar.onnx \
    "$BASE/face_detection_yunet/face_detection_yunet_2022mar.onnx"

echo "Downloading SFace face recognition model..."
curl -L --fail -o models/face_recognition_sface_2021dec.onnx \
    "$BASE/face_recognition_sface/face_recognition_sface_2021dec.onnx"

echo "Done. Models saved in models/."
