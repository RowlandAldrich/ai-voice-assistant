from dotenv import load_dotenv
load_dotenv()

import webrtcvad
from config import VAD_MODE, RESTAURANT_NAME, ASSISTANT_NAME
from audio_io import AudioInput
from vad import vad_collector
from asr_final import ASR
from tts_final import TTS
from llm_streamer import stream_and_collect
from memory import create_memory, add_user, add_assistant, memory_to_prompt
from identity import load_identity, build_prompt

from conversation_state import ConversationContext, State
from state_engine import process_turn

def main():
    print("Loading Whisper...")
    asr = ASR()
    print("Whisper ready")

    audio_in = AudioInput()
    tts = TTS(audio_input=audio_in)

    ctx = ConversationContext()

    greeting = (f"Welcome! I am {ASSISTANT_NAME}. You called the {RESTAURANT_NAME} restaurant. I can help with table reservations. How can I assist you?")

    tts.speak(greeting)
    tts.join()

    vad = webrtcvad.Vad(VAD_MODE)

    audio_in.start()
    audio_in.flush()
    print("\nSpeak to the assistant (Ctrl+C to exit)\n")

    try:
        for speech_bytes in vad_collector(audio_in.audio_queue, vad):
            user_text = asr.transcribe_bytes(speech_bytes)
            if not user_text:
                continue

            print(f"\nYou: {user_text}")
            print(f"[State: {ctx.state.value}]")
            print("AI:")

            full_response = process_turn(ctx, user_text, on_sentence=tts.speak)

            print(full_response)

            tts.join()

            if ctx.state == State.DONE:
                print("\n--- Converstaion ended, resetting ---\n")
                ctx = ConversationContext()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        tts.stop()
        audio_in.stop()

if __name__ == "__main__":
    main()
