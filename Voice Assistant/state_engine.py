"""
state_engine.py — The Core Conversation Engine

This is the heart of the hybrid architecture. It processes each user turn by:

  1. PARSE: Extract structured data from the user's natural language input
     using rule-based parsers (regex + heuristics, NO LLM involvement)

  2. TRANSITION: Advance the state machine based on what was parsed
     (deterministic logic, NO LLM involvement)

  3. ACT: Execute the current state's action:
     - "ask" → Use LLM to phrase a question naturally, send to TTS
     - "tool_call" → Call the database tool, use LLM to phrase the result
     - "respond" → Use LLM to phrase a statement (greeting, goodbye)

KEY DESIGN PRINCIPLE:
  The LLM is a "speech writer" — it makes things sound nice.
  The state machine is the "manager" — it decides what to do.
  The parsers are "ears" — they extract structured data from speech.

  This separation prevents:
  - LLM hallucinating tool calls or data
  - LLM skipping steps or asking wrong questions
  - LLM forgetting what was already collected
  - LLM leaking technical details to the customer
"""

import re
from typing import Callable, Optional
from datetime import datetime, timedelta

from conversation_state import State, ConversationContext, get_state_instruction
from tools import dispatch_tool
from parsers import parse_date, parse_time, parse_guests, parse_phone, parse_name
from classifiers import is_affirmative, is_negative, detect_intent, detect_modify_fields
from llm import call_once
from config import IDENTITY_PATH


# =============================================================================
# IDENTITY — Load the assistant's personality from file (once at startup)
#
# This defines WHO the LLM pretends to be. Loaded from assistant_identity.txt
# =============================================================================

def _load_identity() -> str:
    """Load the assistant identity text from file. Returns empty string if not found."""
    try:
        with open(IDENTITY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

_IDENTITY_TEXT = _load_identity()

# =============================================================================
# LLM PHRASING
#
# This is the ONLY place where the LLM is used. It receives a plain English
# instruction (e.g., "Ask the customer for their name") and must produce
# ONLY the spoken text. No decisions, no logic, no tool calls.
# =============================================================================

def _llm_phrase(task: str, user_text: str = "", context_info: str = "") -> str:
    """
    Use the LLM solely to phrase a response naturally.

    The LLM receives:
      - The identity text (from assistant_identity.txt) defining personality
      - Strict rules to prevent going off-script
      - A specific instruction (what to say)
      - Optionally, what the customer just said and extra context

    Args:
        task: What to say (e.g., "Ask the customer for their phone number")
        user_text: What the customer just said (for conversational flow)
        context_info: Extra context (only for tool results, not for questions)

    Returns:
        Natural language response string ready for TTS
    """
    context_line = f"\nAdditional context: {context_info}" if context_info else ""

    # Build the prompt using the identity file + strict guardrails
    prompt = f"""{_IDENTITY_TEXT}

Instruction: {task}
{f'Customer just said: {user_text}' if user_text else ''}{context_line}
Bob:"""

    # Call the LLM (non-streaming, single response)
    response = call_once(prompt)

    # Safety filter: strip any technical content that might have leaked through
    response = re.sub(r"TOOL_CALL.*", "", response, flags=re.DOTALL)
    response = re.sub(r"TOOL_RESULT.*", "", response, flags=re.DOTALL)
    response = re.sub(r"\{.*?\"tool\".*?\}", "", response, flags=re.DOTALL)
    return response.strip()


# =============================================================================
# MAIN ENGINE — process_turn()
#
# This is called once per user turn. It runs in two phases:
#
# PHASE 1 — PARSE & TRANSITION:
#   Based on the current state, extract the expected data from user input
#   using the rule-based parsers, then advance to the next state.
#
# PHASE 2 — ACT:
#   Execute the new state's action (ask a question, call a tool, etc.)
#   using the LLM for natural language phrasing.
# =============================================================================


def process_turn(ctx: ConversationContext, user_text: str,
                 on_sentence: Callable[[str], None]) -> str:
    """
    Process one turn of the conversation.

    Args:
        ctx: Current conversation state and collected data
        user_text: What the user just said (transcribed by Whisper)
        on_sentence: Callback to send each sentence to TTS

    Returns:
        The full response text (for logging)
    """

    # =====================================================================
    # PHASE 1: Parse user input and transition to next state
    # =====================================================================

    if ctx.state == State.GREETING:
        # First user turn after greeting — try to detect intent
        intent = detect_intent(user_text)
        if intent != "unknown":
            ctx.intent = intent
            # User might have given extra info upfront (e.g., "book for 4 tomorrow")
            _extract_inline_data(ctx, user_text)
            # Jump to the first state that still needs data
            ctx.state = _next_state_for_intent(ctx)
        else:
            # Couldn't understand intent — will ask them to clarify
            ctx.state = State.IDENTIFY_INTENT

    elif ctx.state == State.IDENTIFY_INTENT:
        # Second attempt to detect intent
        intent = detect_intent(user_text)
        if intent != "unknown":
            ctx.intent = intent
            _extract_inline_data(ctx, user_text)
            ctx.state = _next_state_for_intent(ctx)
        else:
            # Still can't understand — ask again
            response = _llm_phrase(
                "You didn't understand what the customer wants. "
                "Politely ask if they'd like to make a reservation, modify one, or cancel one.",
                user_text
            )
            _speak(response, on_sentence)
            return response

    # --- BOOKING FLOW: Parse each piece of data ---

    elif ctx.state == State.ASK_NAME:
        name = parse_name(user_text)
        if name:
            ctx.name = name
            _extract_inline_data(ctx, user_text)  # Check for bonus data in same sentence
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the name. Politely ask again for their full name.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_PHONE:
        phone = parse_phone(user_text)
        if phone:
            ctx.phone = phone
            # Do NOT extract other data here — digits are phone digits, not guest counts!
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the phone number. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_DATE:
        date = parse_date(user_text)
        if date:
            ctx.date = date
            # User might say "tomorrow at 7pm" — extract time too
            if not ctx.time:
                ctx.time = parse_time(user_text)
            if not ctx.guests:
                ctx.guests = parse_guests(user_text)
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the date. Politely ask again for the date.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_TIME:
        time_str = parse_time(user_text)
        if time_str:
            ctx.time = time_str
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the time. Politely ask again for the time.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_GUESTS:
        guests = parse_guests(user_text)
        if guests:
            ctx.guests = guests
            ctx.state = State.CONFIRM_RESERVATION
        else:
            response = _llm_phrase("You didn't catch the number of guests. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    # --- CONFIRMATION: Customer says yes/no or corrects details ---

    elif ctx.state == State.CONFIRM_RESERVATION:
        if is_affirmative(user_text):
            # Customer confirmed — proceed to execute
            ctx.state = State.EXECUTE_RESERVATION
        else:
            # Customer wants to correct something — try to extract what
            corrected = False

            new_guests = parse_guests(user_text)
            if new_guests:
                ctx.guests = new_guests
                corrected = True

            new_date = parse_date(user_text)
            if new_date:
                ctx.date = new_date
                corrected = True

            new_time = parse_time(user_text)
            if new_time:
                ctx.time = new_time
                corrected = True

            new_name = parse_name(user_text)
            if new_name and not new_guests and not new_date and not new_time:
                ctx.name = new_name
                corrected = True

            if corrected:
                # Re-confirm with updated details
                ctx.state = State.CONFIRM_RESERVATION
            else:
                # Couldn't parse the correction — ask what to change
                response = _llm_phrase(
                    "The customer wants to change something about the reservation but you're not sure what. "
                    "Ask them specifically what they'd like to correct: the name, date, time, or number of guests?",
                    user_text,
                    ctx.collected_summary()
                )
                _speak(response, on_sentence)
                return response

    # --- MODIFY / CANCEL / LOOKUP FLOWS ---

    elif ctx.state in (State.MODIFY_ASK_PHONE, State.CANCEL_ASK_PHONE, State.LOOKUP_ASK_PHONE):
        phone = parse_phone(user_text)
        if phone:
            ctx.phone = phone
            # Advance to the next state for each flow
            if ctx.state == State.MODIFY_ASK_PHONE:
                ctx.state = State.MODIFY_ASK_CHANGES
            elif ctx.state == State.CANCEL_ASK_PHONE:
                ctx.state = State.CONFIRM_CANCEL
            elif ctx.state == State.LOOKUP_ASK_PHONE:
                ctx.state = State.EXECUTE_LOOKUP
        else:
            response = _llm_phrase("You didn't catch the phone number. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.MODIFY_ASK_CHANGES:
        # Extract what the customer wants to change
        new_date = parse_date(user_text)
        new_time = parse_time(user_text)
        new_guests = parse_guests(user_text)
        if new_date or new_time or new_guests:
            ctx.new_date = new_date
            ctx.new_time = new_time
            ctx.new_guests = new_guests
            ctx.state = State.CONFIRM_MODIFY
        else:

            fields = detect_modify_fields(user_text)
            if fields:
                ctx.modify_fields = fields
                ctx.state = _next_modify_field_state(ctx)
            else:
                response = _llm_phrase(
                    "You didn't understand what they want to change. "
                    "Ask again: would they like to change the date, time, or number of guests?",
                    user_text
                )
                _speak(response, on_sentence)
                return response
    

    elif ctx.state == State.MODIFY_ASK_NEW_DATE:
        new_date = parse_date(user_text)
        if new_date:
            ctx.new_date = new_date
            # Check if there are more fields to change
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the date. Politely ask again for the new date.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.MODIFY_ASK_NEW_TIME:
        new_time = parse_time(user_text)
        if new_time:
            ctx.new_time = new_time
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the time. Politely ask again for the new time.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.MODIFY_ASK_NEW_GUESTS:
        new_guests = parse_guests(user_text)
        if new_guests:
            ctx.new_guests = new_guests
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the number of guests. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.CONFIRM_MODIFY:
        if is_affirmative(user_text):
            ctx.state = State.EXECUTE_MODIFY
        else:
            # Customer wants to correct — try to parse new values from their response
            corrected = False
            new_date = parse_date(user_text)
            new_time = parse_time(user_text)
            new_guests = parse_guests(user_text)
 
            if new_date:
                ctx.new_date = new_date
                corrected = True
            if new_time:
                ctx.new_time = new_time
                corrected = True
            if new_guests:
                ctx.new_guests = new_guests
                corrected = True
 
            if corrected:
                # Re-confirm with corrected values
                ctx.state = State.CONFIRM_MODIFY
            else:
                # Couldn't parse correction — ask what they want to change
                response = _llm_phrase(
                    "The customer wants to correct something about the modification but you're not sure what. "
                    "Ask them what they'd like to change: the date, time, or number of guests?",
                    user_text
                )
                _speak(response, on_sentence)
                return response


    elif ctx.state == State.CONFIRM_CANCEL:
        if is_affirmative(user_text):
            ctx.state = State.EXECUTE_CANCEL
        else:
            response = _llm_phrase(
                "The customer decided not to cancel. Say that's fine and ask if there's anything else.",
                user_text
            )
            _speak(response, on_sentence)
            ctx.state = State.ANYTHING_ELSE
            return response

    # --- ANYTHING_ELSE: After completing an operation ---

    elif ctx.state == State.ANYTHING_ELSE:
        if is_negative(user_text):
            ctx.state = State.DONE  # Customer is done, say goodbye
        else:
            # They want something else — detect new intent
            intent = detect_intent(user_text)
            if intent != "unknown":
                ctx.reset_flow()  # Clear all previous data
                ctx.intent = intent
                _extract_inline_data(ctx, user_text)
                ctx.state = _next_state_for_intent(ctx)
            else:
                response = _llm_phrase(
                    "The customer said something but you're not sure what they need. "
                    "Politely ask if they'd like to make, modify, or cancel a reservation.",
                    user_text
                )
                _speak(response, on_sentence)
                return response

    # =====================================================================
    # PHASE 2: Execute the current state's action
    # =====================================================================

    # Get the instruction for the current state (what action to take)
    instruction = get_state_instruction(ctx)
    action = instruction["action"]

    if action == "tool_call":
        # === Call a database tool ===
        tool_name = instruction["tool"]
        tool_args = instruction["tool_args"]

        print(f"\n[TOOL] {tool_name}({tool_args})")
        result = dispatch_tool(tool_name, tool_args)
        print(f"[TOOL RESULT] {result}\n")

        ctx.last_tool_result = result

        # Check if the tool call succeeded or failed
        if result.startswith("ERROR") or result.startswith("INCOMPLETE"):
            # Tool failed — tell customer in a friendly way
            response = _llm_phrase(
                f"Something went wrong with the reservation. Tell the customer in a friendly way: {result}",
                context_info=ctx.collected_summary()
            )
            _speak(response, on_sentence)
            return response
        else:
            # Tool succeeded — tell customer the good news
            response = _llm_phrase(
                f"The operation was successful. Tell the customer the good news based on this result: {result}. "
                f"Then ask if there's anything else you can help with.",
                context_info=ctx.collected_summary()
            )
            _speak(response, on_sentence)
            ctx.state = State.ANYTHING_ELSE  # After success, ask if they need more
            return response

    elif action == "ask" or action == "respond":
        # === Use LLM to phrase a question or statement ===
        response = _llm_phrase(instruction["llm_task"], user_text)
        _speak(response, on_sentence)

        if ctx.state == State.DONE:
            pass  # Conversation is over, main.py will reset

        return response

    elif action == "extract":
        # Fallback for extract action (shouldn't normally reach here)
        response = _llm_phrase("Ask the customer how you can help them today.", user_text)
        _speak(response, on_sentence)
        return response

    return ""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def _extract_inline_data(ctx: ConversationContext, text: str):
    """
    Try to extract ALL reservation data from a single user message.

    Called when the user might give multiple pieces of info at once,
    e.g., "Book a table for 4 people tomorrow at 7pm"

    Only fills fields that are still None (doesn't overwrite).
    """
    if not ctx.name:
        ctx.name = parse_name(text)
    if not ctx.phone:
        ctx.phone = parse_phone(text)
    if not ctx.date:
        ctx.date = parse_date(text)
    if not ctx.time:
        ctx.time = parse_time(text)
    if not ctx.guests:
        ctx.guests = parse_guests(text)


def _next_state_for_intent(ctx: ConversationContext) -> State:
    """
    Given the detected intent, determine the first state to go to.

    For booking: goes to the first missing field.
    For modify/cancel/lookup: goes to phone collection (or skips if already known).
    """
    if ctx.intent == "book":
        return _advance_booking_state(ctx)
    elif ctx.intent == "modify":
        if ctx.phone:
            return State.MODIFY_ASK_CHANGES
        return State.MODIFY_ASK_PHONE
    elif ctx.intent == "cancel":
        if ctx.phone:
            return State.CONFIRM_CANCEL
        return State.CANCEL_ASK_PHONE
    elif ctx.intent == "lookup":
        if ctx.phone:
            return State.EXECUTE_LOOKUP
        return State.LOOKUP_ASK_PHONE
    return State.IDENTIFY_INTENT


def _advance_booking_state(ctx: ConversationContext) -> State:
    """
    Determine the next missing field in the booking flow.

    Checks fields in order: name → phone → date → time → guests.
    Returns the first state whose data is still missing.
    If all fields are filled, returns CONFIRM_RESERVATION.
    """
    if not ctx.name:
        return State.ASK_NAME
    if not ctx.phone:
        return State.ASK_PHONE
    if not ctx.date:
        return State.ASK_DATE
    if not ctx.time:
        return State.ASK_TIME
    if not ctx.guests:
        return State.ASK_GUESTS
    return State.CONFIRM_RESERVATION


def _next_modify_field_state(ctx: ConversationContext) -> State:
    """
    Determine the next state in the modify flow based on which fields
    still need new values.
 
    Walks through ctx.modify_fields in order (date → time → guests).
    If a field is in the list but doesn't have a new value yet, returns
    the corresponding ASK_NEW state.
    If all requested fields have values, goes to EXECUTE_MODIFY.
    """
    for field in ctx.modify_fields:
        if field == "date" and not ctx.new_date:
            return State.MODIFY_ASK_NEW_DATE
        if field == "time" and not ctx.new_time:
            return State.MODIFY_ASK_NEW_TIME
        if field == "guests" and not ctx.new_guests:
            return State.MODIFY_ASK_NEW_GUESTS
 
    # All requested fields have values — confirm
    return State.CONFIRM_MODIFY


def _speak(text: str, on_sentence: Callable[[str], None]):
    """
    Split text into sentences and send each to TTS.

    The TTS system works sentence-by-sentence for lower latency
    (first sentence plays while the rest are being processed).
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence) > 1:
            on_sentence(sentence)