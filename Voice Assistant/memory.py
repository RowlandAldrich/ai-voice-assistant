from collections import deque

def create_memory(max_messages = 12):
    return deque(maxlen=max_messages)

def add_user(memory, text):
    text = (text or "").strip()
    if text:
        memory.append({"role": "user", "content": text})

def add_assistant(memory, text):
    text = (text or "").strip()
    if text:
        memory.append({"role": "assistant", "content": text})

def clear_memory(memory):
    memory.clear()

def memory_to_prompt(memory):
    """
    User: ...
    Assistant: ...
    """
    lines = []
    for msg in memory:
        prefix = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {msg['content']}")
    return "\n".join(lines)
