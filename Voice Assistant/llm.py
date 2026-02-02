import json
import requests
from config import OLLAMA_URL, OLLAMA_MODEL

def stream_response(prompt: str):
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": True}
    r = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120)
    r.raise_for_status()

    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line.decode("utf-8"))
        yield data.get("response", ""), data.get("done", False)
