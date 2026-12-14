# Face Recognition & Webcam Effects

A Python desktop application for real-time webcam effects, face detection, and face recognition using OpenCV and Tkinter.

## Features

- **Dashboard (`dashboard.py`)**: Tkinter GUI with live webcam preview, visual effects (Normal, Grayscale, Edge, Blur), and face detection/recognition.
- **Webcam Test (`webcam_test.py`)**: Standalone OpenCV webcam window with effects, parameter controls, and face recognition.

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

Run the GUI dashboard:
```powershell
python dashboard.py
```
Or on Windows, double-click `run_dashboard.bat`.

Run the standalone webcam script:
```powershell
python webcam_test.py
```
Or on Windows, double-click `run_webcam_test.bat`.
