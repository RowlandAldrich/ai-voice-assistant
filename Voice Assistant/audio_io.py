"""
Handles microphone input capture using the sounddevice library.

This module provides a simple AudioInput class that:
  - Opens a microphone stream at 16kHz mono (what Whisper expects)
  - Puts raw audio frames into a thread-safe queue
  - Supports half-duplex: can pause listening (is_listening flag)
    while TTS is speaking to avoid feedback loops
  - Provides flush() to clear queued audio after TTS finishes

The audio_queue is consumed by the VAD (Voice Activity Detection)
module to detect when the user starts/stops speaking.
"""

import queue
import numpy as np
import sounddevice as sd

from config import ASR_SAMPLE_RATE, FRAME_SIZE

class AudioInput:
    def __init__(self):
        self.audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self.is_listening = True
        self.stream = None

    def _callback(self, indata, frames, time_, status):
        """Called by sounddevice for every audio frame captured from the microphone."""

        if not self.is_listening:
            return
        audio = (indata[:, 0] * 32767).astype(np.int16).tobytes()
        self.audio_queue.put(audio)

    def start(self):
        """Open the microphone stream and start capturing audio."""
        self.stream = sd.InputStream(
            samplerate=ASR_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
            blocksize=FRAME_SIZE,
        )
        self.stream.start()
        return self.stream

    def stop(self):
        """Stop and close the microphone stream."""
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def flush(self):
        """Discard all queued audio frames"""
        try:
            while True:
                self.audio_queue.get_nowait()
        except queue.Empty:
            pass
