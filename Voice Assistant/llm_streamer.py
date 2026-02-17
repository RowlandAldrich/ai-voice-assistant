from typing import Callable
from llm import stream_response, call_once
from tool_handler import run_with_tools

def stream_and_collect(prompt, on_sentence: Callable[[str], None],
                       use_tools = True):
    """
    Main entry point called from main.py.

    If use_tools=True, runs the full tool-calling loop via tool_handler.
    If use_tools=False, falls back to the original streaming behaviour.
    """
    if use_tools:
        return run_with_tools(
            prompt=prompt,
            llm_call_fn=call_once,
            llm_stream_fn=_stream_and_collect_plain,
            on_sentence=on_sentence,
        )
    else:
        return _stream_and_collect_plain(prompt, on_sentence)


def _stream_and_collect_plain(prompt, on_sentence: Callable[[str], None]):
    """Original streaming logic, unchanged."""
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