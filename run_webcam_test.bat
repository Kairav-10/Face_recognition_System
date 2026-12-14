@echo off
cd /d "%~dp0"
echo Starting Webcam Test App...
.venv\Scripts\python.exe webcam_test.py
pause
