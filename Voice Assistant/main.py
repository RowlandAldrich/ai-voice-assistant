from dotenv import load_dotenv
load_dotenv()

import webrtcvad
from config import VAD_MODE, RESTAURANT_NAME, ASSISTANT_NAME, MEMORY_MAX_MESSAGES, USE_TOOLS
from identity import load_identity, build_prompt
from audio_io import AudioInput
from vad import vad_collector
from asr_final import ASR
from tts_final import TTS
from llm_streamer import stream_and_collect
from memory import create_memory, add_user, add_assistant, memory_to_prompt

def main():
    print("Loading Whisper...")
    asr = ASR()
    print("Whisper ready")

    identity_text = load_identity()

    audio_in = AudioInput()
    tts = TTS(audio_input=audio_in)

    memory = create_memory(max_messages=MEMORY_MAX_MESSAGES)

    greeting = (
        f"Welcome! I am {ASSISTANT_NAME}. "
        f"You called the {RESTAURANT_NAME} restaurant. "
        "I can help with table reservations and order taking. "
        "How can I assist you?"
    )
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
            print("AI:")

            history_block = memory_to_prompt(memory)

            add_user(memory, user_text)

            prompt = build_prompt(identity_text, user_text, history_block, use_tools=USE_TOOLS)

            full_response = stream_and_collect(prompt, on_sentence=tts.speak, use_tools=USE_TOOLS)

            add_assistant(memory, full_response)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        tts.stop()
        audio_in.stop()

if __name__ == "__main__":
    main()
