import os
import queue
import collections
import tempfile
import subprocess
import time
import json
import threading

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile
import webrtcvad
import requests

from faster_whisper import WhisperModel

# =========================
# CONFIG
# =========================

# --- ASR ---
ASR_SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
FRAME_SIZE = int(ASR_SAMPLE_RATE * FRAME_DURATION_MS / 1000)

VAD_MODE = 2
PADDING_MS = 300
RATIO = 0.75

ASR_MODEL_SIZE = "large-v2"
ASR_LANGUAGE = "en"

# --- LLM ---
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:8b-instruct-q4_K_M"

# --- PIPER ---
PIPER_EXE = r"C:\Program Files\Piper\piper\piper.exe"
PIPER_MODEL = r"C:\Program Files\Piper\piper\models\en_US-kusal-medium.onnx"
PIPER_SAMPLE_RATE = 22050

# --- Restaurant Greeting ---
RESTAURANT_NAME = "Gourmet Bistro"
ASSISTANT_NAME = "Kusal"

# --- Identity File ---
IDENTITY_PATH = "public/assistant_identity.txt"

# =========================
# GLOBAL STATE
# =========================
audio_queue: "queue.Queue[bytes]" = queue.Queue()
tts_queue: "queue.Queue[str]" = queue.Queue()

is_listening = True   # fél-duplex kapcsoló
IDENTITY_TEXT = ""


# =========================
# IDENTITY LOADING
# =========================

def load_identity():
    try:
        with open(IDENTITY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def build_prompt(user_text: str) -> str:
    return f"""{IDENTITY_TEXT}

User: {user_text}
Assistant:"""


# =========================
# MICROPHONE
# =========================
def audio_callback(indata, frames, time_, status):
    if not is_listening:
        return
    audio = (indata[:, 0] * 32767).astype(np.int16).tobytes()
    audio_queue.put(audio)


def start_microphone_stream():
    stream = sd.InputStream(
        samplerate=ASR_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
        blocksize=FRAME_SIZE,
    )
    stream.start()
    return stream


def flush_audio_queue():
    try:
        while True:
            audio_queue.get_nowait()
    except queue.Empty:
        pass


# =========================
# VAD
# =========================
def vad_collector(vad: webrtcvad.Vad):
    num_padding_frames = int(PADDING_MS / FRAME_DURATION_MS)
    ring_buffer = collections.deque(maxlen=num_padding_frames)

    triggered = False
    voiced_frames = []

    while True:
        frame = audio_queue.get()
        is_speech = vad.is_speech(frame, ASR_SAMPLE_RATE)

        if not triggered:
            ring_buffer.append((frame, is_speech))
            if sum(1 for _, s in ring_buffer if s) > RATIO * ring_buffer.maxlen:
                triggered = True
                voiced_frames.extend(f for f, _ in ring_buffer)
                ring_buffer.clear()
        else:
            voiced_frames.append(frame)
            ring_buffer.append((frame, is_speech))
            if sum(1 for _, s in ring_buffer if not s) > RATIO * ring_buffer.maxlen:
                yield b"".join(voiced_frames)
                triggered = False
                voiced_frames = []
                ring_buffer.clear()


# =========================
# PIPER TTS (LOW LEVEL)
# =========================
def speak_piper(text: str):
    global is_listening
    is_listening = False
    flush_audio_queue()

    try:
        process = subprocess.Popen(
            [PIPER_EXE, "--model", PIPER_MODEL, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        audio_bytes = process.communicate((text + "\n").encode("utf-8"))[0]
        if not audio_bytes:
            return

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # kis tail padding → ne vágja le
        #tail = np.zeros(int(PIPER_SAMPLE_RATE * 0.15), dtype=np.float32)
        #audio = np.concatenate([audio, tail])

        sd.play(audio, samplerate=PIPER_SAMPLE_RATE, blocking=True)
        time.sleep(0.05)

    finally:
        flush_audio_queue()
        is_listening = True


# =========================
# TTS WORKER (SINGLE THREAD!)
# =========================
def tts_worker():
    while True:
        text = tts_queue.get()
        if text is None:
            break
        speak_piper(text)
        tts_queue.task_done()


# =========================
# STREAMING LLM
# =========================
def llama_stream_and_queue(prompt: str):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        stream=True,
        timeout=120
    )

    buffer = ""

    for line in response.iter_lines():
        if not line:
            continue

        data = json.loads(line.decode("utf-8"))
        token = data.get("response", "")
        done = data.get("done", False)

        buffer += token

        # mondat-kész feltétel (nem túl agresszív)
        if len(buffer.split()) >= 4 and buffer.strip().endswith((".", "!", "?")):
            tts_queue.put(buffer.strip())
            buffer = ""

        if done:
            if buffer.strip():
                tts_queue.put(buffer.strip())
            break


# =========================
# MAIN
# =========================
def main():
    global IDENTITY_TEXT
    
    print("Loading Whisper...")
    asr = WhisperModel(ASR_MODEL_SIZE, device="cuda", compute_type="float16")
    print("Whisper ready.")

    vad = webrtcvad.Vad(VAD_MODE)
    IDENTITY_TEXT = load_identity()

    # TTS worker indítása
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    greeting = (
        f"Welcome! I am {ASSISTANT_NAME}. "
        f"You called the {RESTAURANT_NAME} restaurant. "
        "I can help with table reservations and order taking. "
        "How can I assist you?"
    )

    tts_queue.put(greeting)
    tts_queue.join()

    stream = start_microphone_stream()
    flush_audio_queue()
    print("\nSpeak to the assistant (Ctrl+C to exit)\n")

    try:
        for speech_bytes in vad_collector(vad):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name

            audio_np = np.frombuffer(speech_bytes, dtype=np.int16)
            wavfile.write(wav_path, ASR_SAMPLE_RATE, audio_np)

            try:
                segments, _ = asr.transcribe(
                    wav_path,
                    language=ASR_LANGUAGE,
                    beam_size=5
                )

                user_text = " ".join(seg.text.strip() for seg in segments).strip()
                if not user_text:
                    continue

                print(f"\nYou: {user_text}")
                print("AI:")
                
                prompt = build_prompt(user_text)
                llama_stream_and_queue(prompt)

            finally:
                os.remove(wav_path)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        tts_queue.put(None)
        stream.stop()
        stream.close()


if __name__ == "__main__":
    main()
