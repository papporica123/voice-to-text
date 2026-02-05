import threading
import sys
import time
try:
import pyaudio
import numpy as np
import matplotlib.pyplot as plt
import wave
import speech_recognition as sr
from speech_recognition
import AudioData
excpet ImportError as e:
print(f"missing library:{e.name}")