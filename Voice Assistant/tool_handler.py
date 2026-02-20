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
from typing import Callable, Optional, Tuple

from tools import dispatch_tool

TOOL_CALL_PATTERN = re.compile(r"TOOL_CALL:\s*(\{.*\})", re.DOTALL)
MAX_TOOL_ROUNDS = 4   # prevent infinite loops

_last_tool_call: Optional[Tuple[str, dict]] = None
_last_tool_result: Optional[str] = None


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
    """Remove TOOL_CALL lines, TOOL_RESULT lines, and any technical artifacts from text."""
    # Remove TOOL_CALL JSON blocks
    text = TOOL_CALL_PATTERN.sub("", text)
    # Remove TOOL_RESULT and everything after it on the same line
    text = re.sub(r"TOOL_RESULT:.*", "", text)
    # Remove any stray JSON objects that look like tool payloads
    text = re.sub(r"\{.*?\"tool\".*?\}", "", text, flags=re.DOTALL)

    # Line-by-line cleanup
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that look technical
        if stripped.startswith(("{", "}", "\"tool\"", "\"args\"")):
            continue
        if "TOOL_CALL" in stripped or "TOOL_RESULT" in stripped:
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines).strip()


def run_with_tools(prompt, llm_call_fn: Callable[[str], str],
                   llm_stream_fn: Callable[[str, Callable], str],
                   on_sentence: Callable[[str], None]):
    """
    Main tool-calling loop.

    - llm_call_fn(prompt) -> full response string (non-streaming, for tool rounds)
    - llm_stream_fn(prompt, on_sentence) -> full response string (streaming, for final answer)
    - on_sentence(text) -> called with each sentence chunk for TTS

    Returns the final full response text.
    """
    global _last_tool_call, _last_tool_result
    _last_tool_call = None
    _last_tool_result = None

    current_prompt = prompt

    for round_num in range(MAX_TOOL_ROUNDS):
        # Non-streaming so we can inspect the full output for tool calls
        # before sending anything to TTS
        raw_response = llm_call_fn(current_prompt)

        tool_name, args = extract_tool_call(raw_response)

        if tool_name is None:
            # No tool call - plain text response, clean and send to TTS
            clean = strip_tool_call(raw_response)
            if clean:
                _pipe_to_tts(clean, on_sentence)
            return clean

        if _last_tool_call == (tool_name, json.dumps(args, sort_keys=True)):
            print(f"\n[TOOL CACHE HIT] {tool_name}({json.dumps(args)})")
            result = _last_tool_result
        else:
            print(f"\n[TOOL] {tool_name}({json.dumps(args)})")
            result = dispatch_tool(tool_name, args)

            # Cache the result
            _last_tool_call = (tool_name, json.dumps(args, sort_keys=True))
            _last_tool_result = result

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
    Filters out any remaining technical content before sending.
    """
    # Extra safety: strip anything technical that might have slipped through
    text = re.sub(r"TOOL_CALL.*", "", text, flags=re.DOTALL)
    text = re.sub(r"TOOL_RESULT.*", "", text, flags=re.DOTALL)
    text = re.sub(r"\{.*?\"tool\".*?\}", "", text, flags=re.DOTALL)

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence) > 1:
            on_sentence(sentence)