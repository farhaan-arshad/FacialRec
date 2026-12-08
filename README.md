# FacialRec

## Overview
FacialRec is a real-time facial recognition application built with Python and OpenCV, featuring a threaded capture/inference pipeline, SQLite embedding cache, blink-based liveness detection, attendance logging with CSV export, and a Tkinter desktop UI.

## Features
- **Threaded Capture & Inference Pipeline**: `RecognitionPipeline` uses a non-blocking `queue.Queue` with frame dropping so the UI stays smooth at ~30 FPS while recognition runs in a background thread.
- **SQLite Embedding Cache & Multi-Sample Registration**: `FaceDatabase` persists 128-d `float32` face embeddings in SQLite so startup is instant, and supports multiple reference samples per person.
- **Blink-Based Liveness Detection (Anti-Spoofing)**: `BlinkLivenessDetector` verifies live presence using Eye Aspect Ratio (EAR) when facial landmarks are available, with an OpenCV Haar eye-detection fallback.
- **Attendance Logging & CSV Export**: Cooldown-deduplicated recognition logs stored in SQLite and exportable to CSV from either the GUI or CLI.
- **User Management & Unknown Face Alerts**: Built-in GUI modal to rename or delete registered users, plus optional cooldown-throttled snapshot saving for unknown faces to `alerts/`.
- **Pluggable Backend**: Uses `face_recognition` / `dlib` when installed, with an automatic OpenCV Haar cascade + 128-d feature embedding fallback when `dlib` is unavailable (e.g. Python 3.13+).

## Installation
### Prerequisites
- Python 3.10+ (tested on Python 3.13 with the built-in OpenCV fallback)
- Webcam (for live `--gui` and `--video` modes)

Install dependencies:
```bash
pip install -r requirements.txt
```

> **Note:** `face_recognition>=1.3.0` is optional and commented out in `requirements.txt` because it requires `dlib` and CMake. Without it, FacialRec automatically falls back to its built-in OpenCV backend.

## Usage

### Launch the Desktop GUI (default)
```bash
python recognize.py --gui
# or simply:
python recognize.py
```

### Run Real-Time Recognition in an OpenCV Window
```bash
python recognize.py --video
```
Press `q` or `Esc` to quit.

### Run Recognition on a Single Image
```bash
python recognize.py --image path/to/image.jpg
# Optionally save the annotated output image:
python recognize.py --image path/to/image.jpg --output path/to/annotated.jpg
```

### Export Attendance Logs to CSV
```bash
python recognize.py --export-csv attendance.csv
```

### Additional CLI Options
- `--camera <index>`: Camera device index (default: `0`)
- `--db <path>`: SQLite database path (default: `data/facialrec.db`)
- `--images <dir>`: Directory of known face images (default: `images`)
- `--tolerance <float>`: Face matching distance tolerance (default: `0.5`)

## Testing
Run the test suite with `pytest`:
```bash
pytest
```

## Project Structure
```text
FacialRec/
├── recognize.py                 # Main CLI & GUI entry point
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── images/                      # Known face reference images
├── src/
│   └── facialrec/
│       ├── __init__.py          # Package exports
│       ├── app.py               # Tkinter desktop UI & user management modal
│       ├── liveness.py          # BlinkLivenessDetector (EAR / Haar fallback)
│       ├── pipeline.py          # Threaded RecognitionPipeline & annotation
│       ├── recognizer.py        # Pluggable FaceRecognizer (dlib / OpenCV)
│       └── storage.py           # SQLite FaceDatabase & CSV attendance export
└── tests/                       # Pytest test suite
```

## Contributing
Feel free to contribute! Fork the repo, make your changes, and submit a pull request.

## License
This project is licensed under the MIT License.

## Contact
For any queries, reach out via:
- **GitHub**: [farhaan-arshad](https://github.com/farhaan-arshad)
- **Email**: farhaanarshad15@gmail.com
