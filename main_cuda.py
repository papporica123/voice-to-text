"""
CUDA-Accelerated Speech-to-Text with Whisper
Utilizes NVIDIA RTX 5070 Ti for fast local transcription

============== DEPENDENCY SETUP ==============
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install openai-whisper pyaudio numpy matplotlib
==============================================
"""

import threading
import sys
import time
import torch
import whisper
import pyaudio
import numpy as np
import matplotlib.pyplot as plt
import wave
import tempfile
import os

# Check CUDA availability
def check_cuda():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🚀 CUDA Available! Using: {gpu_name}")
        print(f"🔥 CUDA Version: {torch.version.cuda}")
        return True
    else:
        print("⚠️  CUDA not available, falling back to CPU")
        return False

# Global variables
stop_event = threading.Event()
cuda_available = check_cuda()
device = "cuda" if cuda_available else "cpu"

# Load Whisper model (choose size based on your needs)
print("📥 Loading Whisper model...")
model = whisper.load_model("base", device=device)  # Options: tiny, base, small, medium, large
print(f"✅ Model loaded on {device}")

def wait_for_enter():
    input("\n🎤 Press Enter to stop recording...\n")
    stop_event.set()

def spinner():
    chars = '|/-\\'
    i = 0
    while not stop_event.is_set():
        device_indicator = "🚀" if cuda_available else "💻"
        sys.stdout.write(f'\r{device_indicator} Recording... {chars[i % 4]}')
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    print("\r✅ Recording complete!       ")

def record_audio():
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000,
                    input=True, frames_per_buffer=1024)
    frames = []

    threading.Thread(target=wait_for_enter, daemon=True).start()
    threading.Thread(target=spinner, daemon=True).start()

    while not stop_event.is_set():
        frames.append(stream.read(1024, exception_on_overflow=False))

    stream.stop_stream()
    stream.close()
    width = p.get_sample_size(pyaudio.paInt16)
    p.terminate()
    return b''.join(frames), 16000, width

def save_audio(data, rate, width, filename="recording.wav"):
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(data)
    print(f"💾 Saved: {filename}")
    return filename

def transcribe_with_whisper(audio_file):
    print(f" Transcribing with Whisper on {device.upper()}...")
    start_time = time.time()
    
    # Transcribe with Whisper
    result = model.transcribe(audio_file)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    text = result["text"].strip()
    language = result.get("language", "unknown")
    
    print(f" Transcription ({language}): {text}")
    print(f" Processing time: {processing_time:.2f} seconds")
    
    # Show detected segments with timestamps
    if "segments" in result:
        print("\n Detailed segments:")
        for segment in result["segments"]:
            start = segment["start"]
            end = segment["end"]
            text = segment["text"].strip()
            print(f"  [{start:.1f}s - {end:.1f}s]: {text}")
    
    return text

def plot_waveform(data, rate):
    samples = np.frombuffer(data, dtype=np.int16)
    time_axis = np.linspace(0, len(samples) / rate, len(samples))
    
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, samples, color='blue', alpha=0.7)
    plt.title(f"Voice Waveform - Processed on {device.upper()}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    
    # Add frequency spectrum
    plt.subplot(2, 1, 2)
    frequencies = np.fft.fftfreq(len(samples), 1/rate)
    fft = np.fft.fft(samples)
    plt.plot(frequencies[:len(frequencies)//2], np.abs(fft[:len(fft)//2]), color='red', alpha=0.7)
    plt.title("Frequency Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 4000)  # Focus on speech frequencies
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 50)
    print(" CUDA-ACCELERATED SPEECH-TO-TEXT")
    print("=" * 50)
    print(f" GPU: {'NVIDIA RTX 5070 Ti' if cuda_available else 'CPU Only'}")
    print(f" Model: Whisper Base on {device.upper()}")
    print("\nSpeak into your microphone...")

    # Record audio
    audio_data, rate, width = record_audio()
    
    # Save audio file
    audio_file = save_audio(audio_data, rate, width)
    
    # Transcribe with Whisper
    transcription = transcribe_with_whisper(audio_file)
    
    # Plot waveform
    plot_waveform(audio_data, rate)
    
    # Cleanup
    if os.path.exists(audio_file):
        os.remove(audio_file)
        print(f"🗑️  Cleaned up {audio_file}")

if __name__ == "__main__":
    main()