import json
import requests
from config import OLLAMA_URL, OLLAMA_MODEL

def stream_response(prompt):
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": True}
    r = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120)
    r.raise_for_status()

    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line.decode("utf-8"))
        yield data.get("response", ""), data.get("done", False)

def call_once(prompt):
    """
    Non-streaming single call — returns the full response as a string.
    Used during tool-calling rounds where we need to inspect the complete
    output before deciding whether to execute a tool or speak to the user.
    """
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "").strip()