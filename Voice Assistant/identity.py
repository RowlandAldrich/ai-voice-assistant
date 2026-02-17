from config import IDENTITY_PATH
from tools import TOOLS_SCHEMA

def load_identity() -> str:
    try:
        with open(IDENTITY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

def build_prompt(identity_text: str, user_text: str, history_block: str = "",
                 use_tools: bool = True) -> str:
    """
    Builds the full prompt sent to the LLM.

    When use_tools=True the tool schema is appended to the identity block
    so the model knows what tools are available and how to call them.
    """
    tool_block = TOOLS_SCHEMA if use_tools else ""

    history = ""
    if history_block.strip():
        history = f"\nConversation so far:\n{history_block}\n"

    return f"""{identity_text}
{tool_block}{history}
User: {user_text}
Assistant:"""
