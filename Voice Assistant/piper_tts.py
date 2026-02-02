import subprocess
import sounddevice as sd
import numpy as np

# === PIPER CONFIG ===
PIPER_EXE = "C:\\Program Files\\Piper\\piper\\piper.exe"
MODEL_PATH = "C:\\Program Files\\Piper\\piper\\models\\en_US-kusal-medium.onnx"
SAMPLE_RATE = 22050

print("Piper TTS ready!")
print("Type text and press Enter ('q' to quit)\n")

while True:
    text = input(">> ")

    if text.lower() == "q":
        print("Exiting...")
        break

    # Piper futtatása: stdin -> raw audio (int16)
    process = subprocess.Popen(
        [
            PIPER_EXE,
            "--model", MODEL_PATH,
            "--output-raw"
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )

    audio_bytes = process.communicate(text.encode("utf-8"))[0]

    # int16 -> numpy
    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    sd.play(audio, samplerate=SAMPLE_RATE)
    sd.wait()

print("Program stopped.")
