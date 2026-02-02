from typing import Callable
from llm import stream_response

def stream_and_collect(prompt, on_sentence):
    buffer = ""
    full = ""

    for token, done in stream_response(prompt):
        full += token
        buffer += token

        if len(buffer.split()) >= 4 and buffer.strip().endswith((".", "!", "?")):
            on_sentence(buffer.strip())
            buffer = ""

        if done:
            if buffer.strip():
                on_sentence(buffer.strip())
            break

    return full.strip()