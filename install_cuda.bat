@echo off
echo ========================================
echo CUDA Speech-to-Text Setup
echo ========================================
echo.

echo Installing PyTorch with CUDA support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo Installing Whisper and other dependencies...
pip install openai-whisper pyaudio numpy matplotlib

echo.
echo Installation complete!
echo Run: python main_cuda.py
pause