@echo off
echo ========================================
echo Faster-Whisper CUDA Setup
echo ========================================
echo.

echo Installing Faster-Whisper with CUDA support...
pip install faster-whisper pyaudio numpy matplotlib

echo.
echo Installation complete!
echo.
echo Choose your version:
echo 1. python main_cuda.py        (OpenAI Whisper)
echo 2. python main_faster_whisper.py (Faster-Whisper - Recommended)
echo.
pause