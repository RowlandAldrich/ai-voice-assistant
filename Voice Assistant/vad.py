"""
Voice Activity Detection

Determines when the user starts and stops speaking by analyzing audio frames from the microphone queue.
Flow:  audio_queue (from AudioInput) → vad_collector → yields speech_bytes → ASR
"""

import collections
import webrtcvad

from config import PADDING_MS, FRAME_DURATION_MS, RATIO, ASR_SAMPLE_RATE

def vad_collector(audio_queue, vad: webrtcvad.Vad):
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
