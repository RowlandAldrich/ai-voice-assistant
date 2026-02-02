from config import IDENTITY_PATH

def load_identity() -> str:
    try:
        with open(IDENTITY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

def build_prompt(identity_text, user_text, history_block = ""):
    history = ""
    if history_block.strip():
        history = f"\nConversation so far:\n{history_block}\n"

    return f"""{identity_text}{history}
User: {user_text}
Assistant:"""
