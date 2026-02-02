import queue
import subprocess
import time
import threading
import numpy as np
import sounddevice as sd

from config import PIPER_EXE, PIPER_MODEL, PIPER_SAMPLE_RATE

class TTS:
    def __init__(self, audio_input=None):
        self.queue: "queue.Queue[str|None]" = queue.Queue()
        self.audio_input = audio_input
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def speak(self, text: str):
        self.queue.put(text)

    def join(self):
        self.queue.join()

    def stop(self):
        self.queue.put(None)

    def _speak_piper(self, text: str):
        # fél-duplex: amíg beszél, ne hallgasson
        if self.audio_input:
            self.audio_input.is_listening = False
            self.audio_input.flush()

        try:
            process = subprocess.Popen(
                [PIPER_EXE, "--model", PIPER_MODEL, "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            audio_bytes = process.communicate((text + "\n").encode("utf-8"))[0]
            if not audio_bytes:
                return

            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            sd.play(audio, samplerate=PIPER_SAMPLE_RATE, blocking=True)
            time.sleep(0.05)
        finally:
            if self.audio_input:
                self.audio_input.flush()
                self.audio_input.is_listening = True

    def _worker(self):
        while True:
            text = self.queue.get()
            if text is None:
                self.queue.task_done()
                break
            self._speak_piper(text)
            self.queue.task_done()
