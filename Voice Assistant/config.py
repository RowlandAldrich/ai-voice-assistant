#Central configuration file for the entire voice assistant system.


import os

# --- ASR (Automatic Speech Recognition) - Whisper Settings ---
ASR_SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
FRAME_SIZE = int(ASR_SAMPLE_RATE * FRAME_DURATION_MS / 1000)

VAD_MODE = 2
PADDING_MS = 1100
RATIO = 0.75

ASR_MODEL_SIZE = "large-v2"
ASR_LANGUAGE = "en"

# --- PIPER TTS (Text To Speech) ---
PIPER_EXE = r"C:\Program Files\Piper\piper\piper.exe"
PIPER_MODEL = r"C:\Program Files\Piper\piper\models\en_US-kusal-medium.onnx" #voice model
PIPER_SAMPLE_RATE = 22050

# --- LLM ---
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:8b-instruct-q4_K_M"

# --- Tool Calling ---
USE_TOOLS = True

# --- Restaurant ---
RESTAURANT_NAME = "Gourmet Bistro"
ASSISTANT_NAME = "Bob"

# --- Identity File ---
IDENTITY_PATH = "public/assistant_identity.txt"

# --- Memory ---
MEMORY_MAX_MESSAGES = 12
