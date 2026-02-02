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
        if not self.is_listening:
            return
        audio = (indata[:, 0] * 32767).astype(np.int16).tobytes()
        self.audio_queue.put(audio)

    def start(self):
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
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def flush(self):
        try:
            while True:
                self.audio_queue.get_nowait()
        except queue.Empty:
            pass
