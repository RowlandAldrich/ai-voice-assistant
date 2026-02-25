"""
Text-to-Speech

Converts text into spoken audio using Piper TTS (a fast, local neural TTS engine).

Architecture:
  - A background worker thread reads sentences from a queue
  - For each sentence, Piper generates raw audio → played through speakers
  - Half-duplex: while speaking, microphone listening is paused to prevent
    the assistant from hearing its own voice

Flow:  text string -> TTS.speak() -> queue -> worker thread -> Piper -> speakers

The queue-based design allows the state engine to enqueue multiple sentences
without waiting, achieving low perceived latency (first sentence plays
while later sentences are still being generated).
"""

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
        """Enqueue a sentence to be spoken. Non-blocking — returns immediately. The worker thread will speak it."""
        self.queue.put(text)

    def join(self):
        """Block until all queued sentences have been spoken."""
        self.queue.join()

    def stop(self):
        """Stop the worker thread."""
        self.queue.put(None)

    def _speak_piper(self, text: str):
        """
        Generate and play audio for one sentence using Piper TTS.

        Process:
          1. Pause microphone listening (half-duplex)
          2. Launch Piper as a subprocess: text -> stdin, raw audio -> stdout
          3. Convert raw int16 audio to float32 and play through speakers
          4. Resume microphone listening
        """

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
        """
        Background worker thread.
        Continuously reads sentences from the queue and speaks them.
        Stops when it receives None.
        """
        while True:
            text = self.queue.get()
            if text is None:
                self.queue.task_done()
                break
            self._speak_piper(text)
            self.queue.task_done()