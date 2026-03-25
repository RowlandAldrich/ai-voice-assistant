"""
Hybrid state machine for restaurant reservation conversations.
The state machine controls WHAT happens (logic, tool calls, data collection).
The LLM only controls HOW things are said (natural language phrasing).
"""

from enum import Enum
from typing import Optional, Dict, Any


class State(Enum):
    """All possible conversation states."""

    GREETING = "greeting"
    IDENTIFY_INTENT = "identify_intent"
    # --- New reservation flow ---
    ASK_NAME = "ask_name"
    ASK_PHONE = "ask_phone"
    ASK_DATE = "ask_date"
    ASK_TIME = "ask_time"
    ASK_GUESTS = "ask_guests"
    CONFIRM_RESERVATION = "confirm_reservation" # All data collected, confirm with customer
    EXECUTE_RESERVATION = "execute_reservation" # Customer confirmed, call the DB tool

    # --- Modify flow ---
    MODIFY_ASK_PHONE = "modify_ask_phone"
    MODIFY_ASK_CHANGES = "modify_ask_changes"
    MODIFY_ASK_NEW_DATE = "modify_ask_new_date"
    MODIFY_ASK_NEW_TIME = "modify_ask_new_time"
    MODIFY_ASK_NEW_GUESTS = "modify_ask_new_guests"
    CONFIRM_MODIFY = "confirm_modify"
    EXECUTE_MODIFY = "execute_modify"

    # --- Cancel flow ---
    CANCEL_ASK_PHONE = "cancel_ask_phone"
    CONFIRM_CANCEL = "confirm_cancel"
    EXECUTE_CANCEL = "execute_cancel"

    # --- Lookup flow ---
    LOOKUP_ASK_PHONE = "lookup_ask_phone"
    EXECUTE_LOOKUP = "execute_lookup"

    # --- Common ---
    DONE = "done"
    ANYTHING_ELSE = "anything_else"


class ConversationContext:
    """Holds all collected data for the current conversation flow."""

    def __init__(self):
        self.state: State = State.GREETING
        self.intent: Optional[str] = None  # "book", "modify", "cancel", "lookup"

        # Reservation data
        self.name: Optional[str] = None
        self.phone: Optional[str] = None
        self.date: Optional[str] = None
        self.time: Optional[str] = None
        self.guests: Optional[int] = None

        # Modify data
        self.new_date: Optional[str] = None
        self.new_time: Optional[str] = None
        self.new_guests: Optional[int] = None
        self.modify_fields: list = [] #which fields the user wants to change: "date", "time" etc.

        # Results
        self.last_tool_result: Optional[str] = None
        self.confirmed: bool = False

    def reset_flow(self):
        """Reset flow-specific data but keep state at ANYTHING_ELSE."""
        self.intent = None
        self.name = None
        self.phone = None
        self.date = None
        self.time = None
        self.guests = None
        self.new_date = None
        self.new_time = None
        self.new_guests = None
        self.modify_fields = []
        self.last_tool_result = None
        self.confirmed = False

    def collected_summary(self) -> str:
        """Return a summary of what we've collected so far."""
        parts = []
        if self.name:
            parts.append(f"Name: {self.name}")
        if self.phone:
            parts.append(f"Phone: {self.phone}")
        if self.date:
            parts.append(f"Date: {self.date}")
        if self.time:
            parts.append(f"Time: {self.time}")
        if self.guests:
            parts.append(f"Guests: {self.guests}")
        return ", ".join(parts) if parts else "Nothing yet"


def get_state_instruction(ctx: ConversationContext) -> Dict[str, Any]:
    """
    Given the current state, returns:
      - "action": what type of action to take ("ask", "tool_call", "respond")
      - "llm_task": instruction for the LLM (what to say / how to phrase it)
      - "tool": tool name to call (if action is "tool_call")
      - "tool_args": tool arguments (if action is "tool_call")
    """

    state = ctx.state

    if state == State.GREETING:
        return {
            "action": "respond",
            "llm_task": (
                f"Greet the customer warmly. You are Bob from Gourmet Bistro. "
                f"Ask how you can help them today. Keep it short and friendly."
            ),
        }

    elif state == State.IDENTIFY_INTENT:
        return {
            "action": "extract",
            "extract_field": "intent",
            "llm_task": (
                "The customer just said something. Determine their intent. "
                "Reply with EXACTLY one of these words: book, modify, cancel, lookup, unknown. "
                "Nothing else."
            ),
        }

    # --- New reservation flow ---
    elif state == State.ASK_NAME:
        return {
            "action": "ask",
            "llm_task": "Ask the customer for their full name. Be brief and friendly.",
        }

    elif state == State.ASK_PHONE:
        return {
            "action": "ask",
            "llm_task": f"You already know the customer's name is {ctx.name}. Now ask for their phone number. Be brief.",
        }

    elif state == State.ASK_DATE:
        return {
            "action": "ask",
            "llm_task": f"Ask the customer what date they'd like to reserve. Be brief.",
        }

    elif state == State.ASK_TIME:
        return {
            "action": "ask",
            "llm_task": f"Ask the customer what time they'd like on {ctx.date}. Be brief.",
        }

    elif state == State.ASK_GUESTS:
        return {
            "action": "ask",
            "llm_task": "Ask the customer how many guests will be dining. Do NOT assume or guess the number. Just ask.",
        }

    elif state == State.CONFIRM_RESERVATION:
        return {
            "action": "ask",
            "llm_task": (
                f"Confirm the reservation details with the customer:\n"
                f"  Name: {ctx.name}\n"
                f"  Date: {ctx.date}\n"
                f"  Time: {ctx.time}\n"
                f"  Guests: {ctx.guests}\n"
                f"Ask if everything is correct. Be brief."
            ),
        }

    elif state == State.EXECUTE_RESERVATION:
        # Split full name into first/last for the database
        name_parts = (ctx.name or "").strip().split(None, 1)
        first_name = name_parts[0] if len(name_parts) >= 1 else ""
        last_name = name_parts[1] if len(name_parts) >= 2 else ""
        return {
            "action": "tool_call",
            "tool": "make_reservation",
            "tool_args": {
                "first_name": first_name,
                "last_name": last_name,
                "phone": ctx.phone,
                "date": ctx.date,
                "time": ctx.time,
                "guests": ctx.guests,
            },
        }

    # --- Modify flow ---
    elif state == State.MODIFY_ASK_PHONE:
        return {
            "action": "ask",
            "llm_task": "Ask the customer for the phone number associated with their reservation. Be brief.",
        }

    elif state == State.MODIFY_ASK_CHANGES:
        return {
            "action": "ask",
            "llm_task": (
                "Ask the customer what they'd like to change about their reservation. "
                "They can change the date, time, or number of guests. Be brief."
                "They can also tell you the new value directly (e.g. 'change the time to 7 PM', 'I want to change the date to July 28th')."
            ),
        }

    elif state == State.MODIFY_ASK_NEW_DATE:
        return {
            "action": "ask",
            "llm_task": "Ask the customer what new date they'd like for their reservation. Be brief.",
        }

    elif state == State.MODIFY_ASK_NEW_TIME:
        return {
            "action": "ask",
            "llm_task": "Ask the customer what new time they'd like for their reservation. Be brief.",
        }


    elif state == State.MODIFY_ASK_NEW_GUESTS:
        return {
            "action": "ask",
            "llm_task": "Ask the customer how many guests the reservation should be changed to. Be brief.",
        }

    elif state == State.CONFIRM_MODIFY:
        changes = []
        if ctx.new_date:
            changes.append(f"Date → {ctx.new_date}")
        if ctx.new_time:
            changes.append(f"Time → {ctx.new_time}")
        if ctx.new_guests:
            changes.append(f"Guests → {ctx.new_guests}")
        changes_str = ", ".join(changes) if changes else "No changes detected"
        return {
            "action": "ask",
            "llm_task": (
                f"Confirm the following changes to the reservation (phone: {ctx.phone}):\n"
                f"  {changes_str}\n"
                f"Ask the customer if this is correct. Be brief."
            ),
        }

    elif state == State.EXECUTE_MODIFY:
        args = {"phone": ctx.phone}
        if ctx.new_date:
            args["date"] = ctx.new_date
        if ctx.new_time:
            args["time"] = ctx.new_time
        if ctx.new_guests:
            args["guests"] = ctx.new_guests
        return {
            "action": "tool_call",
            "tool": "update_reservation",
            "tool_args": args,
        }

    # --- Cancel flow ---
    elif state == State.CANCEL_ASK_PHONE:
        return {
            "action": "ask",
            "llm_task": "Ask the customer for the phone number associated with the reservation they want to cancel. Be brief.",
        }

    elif state == State.CONFIRM_CANCEL:
        return {
            "action": "ask",
            "llm_task": (
                f"Confirm that the customer wants to cancel the reservation "
                f"associated with phone number {ctx.phone}. Ask 'Are you sure?' Be brief."
            ),
        }

    elif state == State.EXECUTE_CANCEL:
        return {
            "action": "tool_call",
            "tool": "cancel_reservation",
            "tool_args": {"phone": ctx.phone},
        }

    # --- Lookup flow ---
    elif state == State.LOOKUP_ASK_PHONE:
        return {
            "action": "ask",
            "llm_task": "Ask the customer for the phone number to look up their reservation. Be brief.",
        }

    elif state == State.EXECUTE_LOOKUP:
        return {
            "action": "tool_call",
            "tool": "get_reservation_by_phone",
            "tool_args": {"phone": ctx.phone},
        }

    # --- Common ---
    elif state == State.ANYTHING_ELSE:
        return {
            "action": "ask",
            "llm_task": "Ask the customer if there's anything else you can help with. Be brief and warm.",
        }

    elif state == State.DONE:
        return {
            "action": "respond",
            "llm_task": "Say goodbye warmly. Thank them for calling Gourmet Bistro.",
        }

    return {"action": "respond", "llm_task": "Something went wrong. Apologize and ask the customer to try again."}