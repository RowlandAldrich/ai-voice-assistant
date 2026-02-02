import sounddevice as sd
import numpy as np
import webrtcvad
import queue
import threading
import collections
import time
from faster_whisper import WhisperModel
import tempfile
import scipy.io.wavfile as wavfile
import os


SAMPLE_RATE = 16000
FRAME_DURATION = 30  # ms
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION / 1000)
VAD_MODE = 2  # 0-3, minél nagyobb, annál érzékenyebb
MODEL_SIZE = "medium"
LANGUAGE = "en"

# Global queue a beérkező audiókeretekhez 
audio_queue = queue.Queue()

# Hangrögzítő callback 
def audio_callback(indata, frames, time_, status):
    if status:
        print(status)
    # csak mono 16bit float  → 16bit int-re alakítás
    audio = (indata[:, 0] * 32767).astype(np.int16).tobytes()
    audio_queue.put(audio)

# Mikrofon stream indítása saját szálon 
def start_microphone_stream():
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32',
        callback=audio_callback,
        blocksize=FRAME_SIZE
    )
    stream.start()
    return stream

# VAD (Voice Activity Detection) + beszéd detektálása 
def vad_collector(vad, padding_ms=300, ratio=0.75):
    num_padding_frames = int(padding_ms / FRAME_DURATION)
    ring_buffer = collections.deque(maxlen=num_padding_frames)

    triggered = False
    voiced_frames = []

    while True:
        frame = audio_queue.get()
        is_speech = vad.is_speech(frame, SAMPLE_RATE)

        if not triggered:
            ring_buffer.append((frame, is_speech))
            num_voiced = len([f for f, speech in ring_buffer if speech])
            if num_voiced > ratio * ring_buffer.maxlen:
                triggered = True
                voiced_frames.extend(f for f, s in ring_buffer)
                ring_buffer.clear()
        else:
            voiced_frames.append(frame)
            ring_buffer.append((frame, is_speech))
            num_unvoiced = len([f for f, speech in ring_buffer if not speech])
            if num_unvoiced > ratio * ring_buffer.maxlen:
                yield b''.join(voiced_frames)
                triggered = False
                voiced_frames = []
                ring_buffer.clear()

# Whisper modell betöltése 
print("Loading Whisper model...")
model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
print("Whisper model loaded...")
# Mikrofon indítása
print("Listening to the microphone... (Ctrl+C to exit)")
vad = webrtcvad.Vad(VAD_MODE)
stream = start_microphone_stream()

try:
    for speech in vad_collector(vad):
        # ideiglenes fájl
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        # byte → numpy → wav
        audio_np = np.frombuffer(speech, dtype=np.int16)
        wavfile.write(wav_path, SAMPLE_RATE, audio_np)

        # Whisper transzkripció
        segments, info = model.transcribe(
            wav_path,
            language=LANGUAGE,
            beam_size=5
        )

        for segment in segments:
            print(f"{segment.text}")

        os.remove(wav_path)

except KeyboardInterrupt:
    print("\Stopped.")
    stream.stop()
    stream.close()
