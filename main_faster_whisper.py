"""
Ultra-Fast CUDA Speech-to-Text with Faster-Whisper
Optimized for NVIDIA RTX 5070 Ti

============== DEPENDENCY SETUP ==============
pip install faster-whisper pyaudio numpy matplotlib
==============================================
"""

import threading
import sys
import time
import pyaudio
import numpy as np
import matplotlib.pyplot as plt
import wave
import tempfile
import os
from faster_whisper import WhisperModel

# Global variables
stop_event = threading.Event()

# Initialize Faster Whisper model
print("🚀 Initializing Faster-Whisper with CUDA...")
try:
    # Use GPU with compute type optimized for RTX 5070 Ti
    model = WhisperModel("base", device="cuda", compute_type="float16")
    print("✅ CUDA model loaded successfully!")
    device_name = "NVIDIA RTX 5070 Ti (CUDA)"
except Exception as e:
    print(f"⚠️  CUDA failed, using CPU: {e}")
    model = WhisperModel("base", device="cpu", compute_type="int8")
    device_name = "CPU"

def wait_for_enter():
    input("\n🎤 Press Enter to stop recording...\n")
    stop_event.set()

def spinner():
    chars = '|/-\\'
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f'\r🚀 Recording... {chars[i % 4]}')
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

def transcribe_with_faster_whisper(audio_file):
    print("⚡ Transcribing with Faster-Whisper...")
    start_time = time.time()
    
    # Transcribe with Faster Whisper
    segments, info = model.transcribe(audio_file, beam_size=5)
    
    # Collect all text
    full_text = ""
    segment_details = []
    
    for segment in segments:
        full_text += segment.text
        segment_details.append({
            'start': segment.start,
            'end': segment.end,
            'text': segment.text.strip()
        })
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"🎯 Transcription ({info.language}): {full_text.strip()}")
    print(f"⚡ Processing time: {processing_time:.2f} seconds")
    print(f"🎵 Audio duration: {info.duration:.2f} seconds")
    print(f"📊 Speed ratio: {info.duration/processing_time:.1f}x real-time")
    
    # Show detailed segments
    if segment_details:
        print("\n📝 Detailed segments:")
        for segment in segment_details:
            print(f"  [{segment['start']:.1f}s - {segment['end']:.1f}s]: {segment['text']}")
    
    return full_text.strip()

def plot_advanced_waveform(data, rate):
    samples = np.frombuffer(data, dtype=np.int16)
    time_axis = np.linspace(0, len(samples) / rate, len(samples))
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Advanced Audio Analysis - {device_name}', fontsize=16)
    
    # Waveform
    ax1.plot(time_axis, samples, color='blue', alpha=0.7, linewidth=0.5)
    ax1.set_title("Waveform")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    
    # Frequency spectrum
    frequencies = np.fft.fftfreq(len(samples), 1/rate)
    fft = np.fft.fft(samples)
    ax2.plot(frequencies[:len(frequencies)//2], np.abs(fft[:len(fft)//2]), color='red', alpha=0.7)
    ax2.set_title("Frequency Spectrum")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.set_xlim(0, 4000)
    ax2.grid(True, alpha=0.3)
    
    # Spectrogram
    ax3.specgram(samples, Fs=rate, cmap='viridis')
    ax3.set_title("Spectrogram")
    ax3.set_xlabel("Time (seconds)")
    ax3.set_ylabel("Frequency (Hz)")
    
    # Volume over time
    window_size = rate // 10  # 100ms windows
    volume = []
    time_windows = []
    for i in range(0, len(samples) - window_size, window_size):
        window = samples[i:i + window_size]
        volume.append(np.sqrt(np.mean(window**2)))
        time_windows.append(i / rate)
    
    ax4.plot(time_windows, volume, color='green', linewidth=2)
    ax4.set_title("Volume Over Time (RMS)")
    ax4.set_xlabel("Time (seconds)")
    ax4.set_ylabel("RMS Amplitude")
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 60)
    print("⚡ ULTRA-FAST CUDA SPEECH-TO-TEXT")
    print("=" * 60)
    print(f"🎮 Device: {device_name}")
    print(f"🧠 Model: Faster-Whisper Base")
    print(f"🔥 Compute: {'Float16 (GPU Optimized)' if 'CUDA' in device_name else 'Int8 (CPU)'}")
    print("\nSpeak into your microphone...")

    # Record audio
    audio_data, rate, width = record_audio()
    
    # Save audio file
    audio_file = save_audio(audio_data, rate, width)
    
    # Transcribe with Faster Whisper
    transcription = transcribe_with_faster_whisper(audio_file)
    
    # Plot advanced waveform analysis
    plot_advanced_waveform(audio_data, rate)
    
    # Cleanup
    if os.path.exists(audio_file):
        os.remove(audio_file)
        print(f"🗑️  Cleaned up {audio_file}")

if __name__ == "__main__":
    main()