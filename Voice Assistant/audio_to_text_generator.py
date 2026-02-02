from faster_whisper import WhisperModel

def transcribe(audio_path, model_size, device):
    model = WhisperModel(model_size, device=device, compute_type="float16")
    segments, info = model.transcribe(audio_path, beam_size=5)
    #print(f"Language: {info.language}, confidence: {info.language_probability:.2f}")

    full_text = " ".join([seg.text.strip() for seg in segments])
    with open("public/hypothesis.txt", "w", encoding="utf-8") as f:
        f.write(full_text)
    print("Saved: hypothesis.txt")

if __name__ == "__main__":
    transcribe("public/audio3_ted.mp3", model_size="large-v2", device="cuda")
