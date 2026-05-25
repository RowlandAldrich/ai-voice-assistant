"""
Automatic Speech Recognition

Converts raw audio bytes (speech) into text using OpenAI's Whisper model
via the faster-whisper library (CTranslate2 backend for GPU acceleration).

Flow: speech_bytes (from VAD) -> ASR.transcribe_bytes() -> text string

The transcribed text is then passed to the state machine for processing.
"""

import os
import tempfile
import numpy as np
import scipy.io.wavfile as wavfile

from faster_whisper import WhisperModel
from config import ASR_MODEL_SIZE, ASR_LANGUAGE, ASR_SAMPLE_RATE

class ASR:
    def __init__(self):
        # Load the Whisper model onto GPU with float16 precision for speed
        self.model = WhisperModel(ASR_MODEL_SIZE, device="cuda", compute_type="float16")

    def transcribe_bytes(self, speech_bytes: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        try:
            audio_np = np.frombuffer(speech_bytes, dtype=np.int16)
            wavfile.write(wav_path, ASR_SAMPLE_RATE, audio_np)

            segments, _ = self.model.transcribe(wav_path, language=ASR_LANGUAGE, beam_size=5)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return text
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass
