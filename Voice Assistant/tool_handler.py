"""
tool_handler.py

Handles the tool-calling loop:
  1. Detects a TOOL_CALL line in the LLM's output
  2. Parses and dispatches it to the real DB function
  3. Injects the TOOL_RESULT back into the prompt
  4. Re-calls the LLM to get the final natural language response
"""

import json
import re
from typing import Callable

from tools import dispatch_tool

TOOL_CALL_PATTERN = re.compile(r"TOOL_CALL:\s*(\{.*\})", re.DOTALL)
MAX_TOOL_ROUNDS = 4   # prevent infinite loops


def extract_tool_call(text):
    """
    Returns (tool_name, args_dict) if a TOOL_CALL is found, else (None, None).
    """
    match = TOOL_CALL_PATTERN.search(text)
    if not match:
        return None, None

    try:
        payload = json.loads(match.group(1))
        return payload.get("tool"), payload.get("args", {})
    except json.JSONDecodeError:
        return None, None


def strip_tool_call(text):
    """Remove the TOOL_CALL line from text so it doesn't get spoken aloud."""
    return TOOL_CALL_PATTERN.sub("", text).strip()


def run_with_tools(prompt, llm_call_fn: Callable[[str], str], llm_stream_fn: Callable[[str, Callable], str], on_sentence: Callable[[str], None]):
    """
    Main tool-calling loop.

    - llm_call_fn(prompt) -> full response string (non-streaming, for tool rounds)
    - llm_stream_fn(prompt, on_sentence) -> full response string (streaming, for final answer)
    - on_sentence(text) -> called with each sentence chunk for TTS

    Returns the final full response text.
    """
    current_prompt = prompt

    for round_num in range(MAX_TOOL_ROUNDS):
        # First round(s): non-streaming so we can inspect the full output for tool calls
        # before sending anything to TTS
        raw_response = llm_call_fn(current_prompt)

        tool_name, args = extract_tool_call(raw_response)

        if tool_name is None:
            # No tool call — this is a plain text response.
            # If it's the very first round we prefer streaming for lower latency,
            # but since we already have the full text here, just pipe it sentence by sentence.
            _pipe_to_tts(raw_response, on_sentence)
            return raw_response.strip()

        # Execute the tool
        print(f"\n[TOOL] {tool_name}({json.dumps(args)})")
        result = dispatch_tool(tool_name, args)
        print(f"[TOOL RESULT] {result}\n")

        # Build the next prompt with tool result injected
        clean_response = strip_tool_call(raw_response)
        current_prompt = (
            f"{current_prompt}\n"
            f"Assistant: {clean_response}\n"
            f"TOOL_CALL: {{\"tool\": \"{tool_name}\", \"args\": {json.dumps(args)}}}\n"
            f"TOOL_RESULT: {result}\n"
            f"Assistant:"
        )

    # Fallback if we somehow exhaust rounds without a clean answer
    fallback = "I'm sorry, I had trouble processing that request. Could you please try again?"
    on_sentence(fallback)
    return fallback


def _pipe_to_tts(text, on_sentence: Callable[[str], None]):
    """
    Split a complete text response into sentence chunks and send to TTS.
    Mirrors the logic in llm_streamer.py but works on already-complete text.
    """
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence:
            on_sentence(sentence)