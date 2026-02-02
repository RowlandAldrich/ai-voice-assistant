from TTS.api import TTS
import sounddevice as sd
import numpy as np

model_name = "tts_models/multilingual/multi-dataset/xtts_v2"

print("Loading TTS model ...")
tts = TTS(model_name)

print("Ready. Type text and press Enter!")
print("To exit: 'q'\n")

while True:
    text = input(">> ")

    if text.lower() in ["q"]:
        print("Exiting...")
        break

    print("Reading text...")

    # TTS generálás (numpy float32 audiót ad vissza)
    audio = tts.tts(text=text, speaker_wav="public/voice_assistant.wav", language="hu")

    # Lejátszás sounddevice segítségével
    sd.play(audio, samplerate=tts.synthesizer.output_sample_rate)
    sd.wait()

print("Program stopped.")