# Real-Time Face Recognition (C++ / OpenCV)

<!-- Record a short demo (enroll a face, show known vs unknown), save it as
     assets/demo.gif, then uncomment:
![Demo](assets/demo.gif)
-->

Real-time face detection and recognition from a webcam or video file, written in C++17 using OpenCV's DNN module. Faces are detected with **YuNet**, encoded into 128-dimensional embeddings with **SFace**, and matched against a gallery of enrolled identities using cosine similarity — all running live at interactive frame rates on CPU.

## Features

- Real-time face detection with 5-point facial landmarks (YuNet)
- Face recognition via SFace embeddings and cosine similarity matching
- Enroll multiple named identities live from the camera (press `E`)
- Gallery persisted to YAML and reloaded on startup
- Color-coded results: green = recognized, red = unknown, gray = nothing enrolled yet
- Measured FPS overlay and one-key screenshots
- Works with a laptop webcam, external USB camera, or a video file

## Requirements

- Linux (webcam capture uses V4L2)
- CMake ≥ 3.16 and a C++17 compiler
- OpenCV ≥ 4.5 with the `objdetect` and `dnn` modules

```bash
sudo apt install libopencv-dev cmake g++
```

## Quick start

```bash
# 1. Download the pretrained models (~39 MB total)
./scripts/download_models.sh

# 2. Build
cmake -S . -B build
cmake --build build -j

# 3. Run with the default webcam...
./build/face_recognition

# ...or with a video file
./build/face_recognition path/to/video.mp4
```

Face the camera and press `E`, then type a name in the terminal. From then on, that face is labeled with its name and similarity score; everyone else shows as `unknown`.

## Controls

| Key | Action |
|-----|--------|
| `E` | Enroll the largest visible face (asks for a name in the terminal) |
| `C` | Clear all enrolled identities |
| `S` | Save a screenshot to `assets/` |
| `Q` / `Esc` | Quit |

## Command-line options

| Option | Default | Description |
|--------|---------|-------------|
| `--camera` | `0` | Camera device index |
| `--models` | `models` | Directory containing the `.onnx` models |
| `--gallery` | `data/gallery.yml` | File where enrolled identities are stored |
| `--threshold` | `0.4` | Cosine similarity threshold for a positive match |

Example:

```bash
./build/face_recognition --camera=1 --threshold=0.45
```

## How it works

```
camera frame
    │
    ▼
YuNet face detector ──► bounding boxes + 5 landmarks per face
    │
    ▼
alignCrop ──► face image warped to a canonical 112x112 pose
    │
    ▼
SFace network ──► 128-dimensional feature embedding
    │
    ▼
cosine similarity vs. every enrolled embedding
    │
    ▼
best match ≥ threshold ? name : "unknown"
```

The key idea is that recognition is **metric learning**, not classification: the network is never retrained. Enrolling someone just stores one embedding; recognizing them is a nearest-neighbor search in embedding space. Raising `--threshold` reduces false accepts at the cost of more false rejects.

## Project structure

```
face-recognition/
├── CMakeLists.txt
├── README.md
├── scripts/
│   └── download_models.sh   # fetches the pinned ONNX models
├── src/
│   ├── main.cpp             # CLI, capture loop, UI and enrollment
│   ├── face_engine.hpp/.cpp # YuNet + SFace wrapper
│   └── gallery.hpp/.cpp     # named embeddings with YAML persistence
├── models/                  # downloaded ONNX models (git-ignored)
├── data/                    # saved gallery (git-ignored)
└── assets/                  # screenshots
```

## Notes

- The model versions are pinned for OpenCV 4.6: the `2023mar` YuNet release changed its architecture and requires OpenCV ≥ 4.8.
- `data/gallery.yml` contains biometric templates of real people, so it is git-ignored by design.
- On USB 2.0 webcams the capture is forced to MJPG; raw YUYV usually cannot sustain 640x480 @ 30 FPS.
