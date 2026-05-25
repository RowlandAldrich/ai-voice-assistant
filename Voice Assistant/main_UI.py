"""
Application Entry Point (with Desktop UI)

Same as the original main.py, but routes all output to a Tkinter
chat window instead of the terminal.

Key change: the VAD/ASR loop runs in a background thread because
Tkinter's mainloop must own the main thread.
"""

from dotenv import load_dotenv
load_dotenv()

import threading
import webrtcvad
from config import VAD_MODE, RESTAURANT_NAME, ASSISTANT_NAME
from audio_io import AudioInput
from vad import vad_collector
from asr import ASR
from tts import TTS

from conversation_state import ConversationContext, State
from state_engine import process_turn
from ui import ChatUI


def main():
    ui = ChatUI()

    def assistant_loop():
        """Runs in a background thread — handles ASR, state engine, TTS."""

        asr = ASR()
        audio_in = AudioInput()
        tts = TTS(audio_input=audio_in)

        ctx = ConversationContext()

        greeting = (
            f"Welcome! I am {ASSISTANT_NAME}. You called the {RESTAURANT_NAME} "
            f"restaurant. I can help with table reservations. How can I assist you?"
        )

        ui.add_message("assistant", greeting)
        tts.speak(greeting)
        tts.join()

        vad = webrtcvad.Vad(VAD_MODE)

        audio_in.start()
        audio_in.flush()
        ui.set_status("Listening...")

        try:
            for speech_bytes in vad_collector(audio_in.audio_queue, vad):
                ui.set_status("Transcribing...")

                user_text = asr.transcribe_bytes(speech_bytes)
                if not user_text:
                    ui.set_status("Listening...")
                    continue

                # Show user message and current state
                ui.add_message("user", user_text)
                ui.add_state(ctx.state.value)

                ui.set_status("Thinking...")

                full_response = process_turn(ctx, user_text, on_sentence=tts.speak)

                # Show assistant response
                if full_response:
                    ui.add_message("assistant", full_response)

                ui.set_status("Speaking...")
                tts.join()

                if ctx.state == State.DONE:
                    ui.add_message("system", "Conversation ended — ready for next caller.")
                    ctx = ConversationContext()

                ui.set_status("Listening...")

        except Exception as e:
            ui.add_message("system", f"Error: {e}")
            ui.set_status("Error — see above")
        finally:
            tts.stop()
            audio_in.stop()

    # Start the assistant loop in a daemon thread
    worker = threading.Thread(target=assistant_loop, daemon=True)
    worker.start()

    # Tkinter mainloop runs on the main thread (required)
    ui.run()


if __name__ == "__main__":
    main()