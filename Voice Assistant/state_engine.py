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
# RULE-BASED PARSERS
#
# These extract structured data from natural language WITHOUT using the LLM.
# They use regex patterns and heuristics. This is intentional:
#   - Deterministic: same input always gives same output
#   - Fast: no LLM call needed
#   - Reliable: no hallucination possible
#   - Debuggable: easy to see why a parse failed
#
# Each parser returns the extracted value or None if it couldn't parse.
# =============================================================================


def _parse_date_from_text(text: str) -> Optional[str]:
    """
    Extract a date from natural language and return as YYYY-MM-DD string.

    Handles:
      - Direct format: "2026-06-15"
      - Relative: "today", "tomorrow"
      - Day names: "Friday", "next Monday"
      - Month + day: "June 6", "6th of June", "June 6th"

    Returns None if no date pattern is found.
    """
    text_lower = text.lower().strip()

    # === Direct YYYY-MM-DD format ===
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if match:
        return match.group(1)

    today = datetime.now()

    # === Relative dates ===
    if "today" in text_lower:
        return today.strftime("%Y-%m-%d")

    if "tomorrow" in text_lower:
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")

    # === Day names: "Monday", "Friday", etc. ===
    # Always resolves to the NEXT occurrence of that day
    day_names = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6
    }
    for day_name, day_num in day_names.items():
        if day_name in text_lower:
            days_ahead = day_num - today.weekday()
            if days_ahead <= 0:       # If that day already passed this week
                days_ahead += 7       # Jump to next week
            return (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    # === Month + Day format ===
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12
    }
    for month_name, month_num in months.items():
        # Pattern: "June 6" or "June 6th"
        pattern = rf"{month_name}\s+(\d{{1,2}})"
        m = re.search(pattern, text_lower)
        if m:
            day = int(m.group(1))
            year = today.year
            try:
                d = datetime(year, month_num, day)
                if d < today:                    # If date is in the past
                    d = datetime(year + 1, month_num, day)  # Assume next year
                return d.strftime("%Y-%m-%d")
            except ValueError:
                pass  # Invalid date (e.g., Feb 30)

        # Pattern: "6th of June" or "6 June"
        pattern = rf"(\d{{1,2}})\s*(?:st|nd|rd|th)?\s*(?:of\s+)?{month_name}"
        m = re.search(pattern, text_lower)
        if m:
            day = int(m.group(1))
            year = today.year
            try:
                d = datetime(year, month_num, day)
                if d < today:
                    d = datetime(year + 1, month_num, day)
                return d.strftime("%Y-%m-%d")
            except ValueError:
                pass

    return None


def _parse_time_from_text(text: str) -> Optional[str]:
    """
    Extract a time from natural language and return as HH:MM (24h) string.

    Handles:
      - Direct: "7:30", "7:30 PM"
      - Hour + period: "3 pm", "3pm", "3 p.m."
      - Words: "noon", "midnight"
      - Contextual: "at 7" (assumes PM for restaurant context)

    Returns None if no time pattern is found.
    """
    text_lower = text.lower().strip()

    # === HH:MM format (with optional AM/PM after) ===
    match = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    if match:
        h, m = int(match.group(1)), int(match.group(2))
        # Check for AM/PM after the time
        after = text_lower[match.end():]
        if "pm" in after or "p.m" in after:
            if h < 12:
                h += 12    # 3:30 PM → 15:30
        elif "am" in after or "a.m" in after:
            if h == 12:
                h = 0      # 12:00 AM → 00:00
        return f"{h:02d}:{m:02d}"

    # === Hour + AM/PM: "3 pm", "3pm", "3 p.m." ===
    match = re.search(r"\b(\d{1,2})\s*(?:o'?clock)?\s*(am|pm|a\.m\.?|p\.m\.?)", text_lower)
    if match:
        h = int(match.group(1))
        period = match.group(2)
        if "p" in period and h < 12:
            h += 12      # 3 PM → 15:00
        elif "a" in period and h == 12:
            h = 0        # 12 AM → 00:00
        return f"{h:02d}:00"

    # === Special words ===
    if "noon" in text_lower:
        return "12:00"
    if "midnight" in text_lower:
        return "00:00"

    # === "at 7", "at 8" — bare number after "at", assume PM for restaurant ===
    match = re.search(r"\bat\s+(\d{1,2})\b", text_lower)
    if match:
        h = int(match.group(1))
        if 1 <= h <= 11:     # Dinner hours — assume PM
            h += 12
        return f"{h:02d}:00"

    return None


def _parse_guests_from_text(text: str) -> Optional[int]:
    """
    Extract the number of guests from natural language.

    Handles:
      - "4 people", "4 guests", "4 persons"
      - "table for 4", "party of 4"
      - "guest number is 3" (but NOT "phone number is 3")
      - Word numbers: "two", "three", "four" (with word boundaries)
      - Bare short input: "4", "just 2"

    Returns None if no guest count is found.
    """
    text_lower = text.lower().strip()

    # Remove leading filler words that don't carry meaning
    text_lower = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right|no|not|nope)[,.\s!]*",
        "", text_lower
    ).strip()

    # === Pattern: "4 people", "4 guests", "4 persons" ===
    match = re.search(r"\b(\d{1,2})\s*(?:people|guests|persons|diners)", text_lower)
    if match:
        return int(match.group(1))

    # === Pattern: "for 4", "of 4" (as in "table for 4", "party of 4") ===
    match = re.search(r"(?:for|of)\s+(\d{1,2})\b", text_lower)
    if match:
        return int(match.group(1))

    # === Pattern: "guest number is 3", "will be 3", etc. ===
    # IMPORTANT: Exclude "phone number is X" to prevent phone digits
    # from being parsed as guest count
    if not re.search(r"\bphone\b", text_lower):
        match = re.search(
            r"(?:guest|guests|number|party|will be|should be|it's|is)\s+(?:is\s+|of\s+|:?\s*)(\d{1,2})\b",
            text_lower
        )
        if match:
            return int(match.group(1))

    # === Word numbers: "two", "three", etc. ===
    # Uses \b word boundary to prevent "phone" matching "one"
    word_nums = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12
    }
    for word, num in word_nums.items():
        if re.search(rf"\b{word}\b", text_lower):
            return num

    # === Bare number (only for very short inputs like "4" or "just 2") ===
    # Do NOT match in longer sentences (could be phone, date, etc.)
    words = text_lower.split()
    if len(words) <= 3:
        match = re.search(r"\b(\d{1,2})\b", text_lower)
        if match:
            val = int(match.group(1))
            if 1 <= val <= 20:  # Reasonable guest count range
                return val

    return None


def _parse_phone_from_text(text: str) -> Optional[str]:
    """
    Extract a phone number from natural language.

    Strips filler words, then looks for the longest sequence of digits
    (with optional separators like dashes, spaces, parentheses).
    Requires at least 3 digits to be considered a valid phone number.

    Returns the phone number string or None.
    """
    # Remove leading filler words
    cleaned = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right)[,.\s!]*",
        "", text, flags=re.IGNORECASE
    ).strip()

    # Remove common phone-introduction phrases
    cleaned = re.sub(r"(?i)\b(my|phone|number|is|it's|its|it|the)\b", "", cleaned).strip()

    # Find all digit sequences (may include separators)
    digits = re.findall(r"[\d\-\s\+\(\)]+", cleaned)
    if digits:
        # Take the longest sequence (most likely the full phone number)
        longest = max(digits, key=len).strip()
        # Require at least 3 actual digits
        if len(re.sub(r"\D", "", longest)) >= 3:
            return longest

    return None


def _parse_name_from_text(text: str) -> Optional[str]:
    """
    Extract a person's name from natural language.

    Three-step process:
      1. Strip filler words ("yes", "well", "ok", etc.)
      2. Strip name-introduction prefixes ("my name is", "I'm", etc.)
      3. Check if remaining text looks like a name (1-4 words, no reservation keywords)

    Returns the name string or None.
    """
    text = text.strip()

    # Step 1: Remove leading filler words (yes, yeah, sure, so, well, ok, etc.)
    text = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right|hi|hello|hey)"
        r"[,.\s!]*",
        "", text, flags=re.IGNORECASE
    ).strip()

    # Step 2: Remove common name-introduction prefixes (longest first to avoid partial matches)
    for prefix in [
        "my full name is", "my name is", "the name is",
        "that's correct it's", "it is indeed", "it's indeed",
        "it is", "it's", "its",
        "i'm", "i am",
        "this is", "call me",
        "indeed",
    ]:
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
            break

    # Step 3: Remove trailing punctuation
    text = text.rstrip(".,!?")

    # Step 4: Validate — a name should be 1-4 words and NOT contain reservation keywords
    words = text.split()
    if 1 <= len(words) <= 4:
        # Reject if it looks like a reservation request, not a name
        reject_words = {"table", "book", "reserve", "reservation", "cancel", "modify",
                        "please", "thanks", "thank", "for", "at", "on", "tomorrow",
                        "tonight", "today", "people", "guests", "persons"}
        if any(w.lower() in reject_words for w in words):
            return None
        return text.strip()

    return None


# =============================================================================
# SIMPLE CLASSIFIERS
# These determine yes/no responses and user intent without LLM.
# =============================================================================


def _is_affirmative(text: str) -> bool:
    """Check if user response is affirmative (yes, correct, sure, etc.)."""
    affirm = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "absolutely",
              "that's right", "that's correct", "sounds good", "perfect", "ok", "okay",
              "confirmed", "confirm", "go ahead", "do it", "please", "yes please"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in affirm or text_lower.startswith("yes")


def _is_negative(text: str) -> bool:
    """Check if user response is negative (no, nope, goodbye, etc.)."""
    neg = {"no", "nope", "nah", "wrong", "incorrect", "not right", "cancel",
           "no thanks", "no thank you", "that's all", "nothing", "i'm good",
           "nothing else", "that's it", "goodbye", "bye"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in neg or text_lower.startswith("no")


def _detect_intent(text: str) -> str:
    """
    Detect user intent from keywords. Returns: book, modify, cancel, lookup, unknown.

    Uses keyword matching (not LLM) for reliability and speed.
    Cancel is checked first because "cancel my reservation" contains "reservation"
    which would also match booking keywords.
    """
    text_lower = text.lower()

    book_keywords = ["book", "reserve", "reservation", "table for", "make a reservation",
                     "new reservation", "i'd like to book", "i want to book",
                     "i would like to book", "i'd like a table", "book a table"]
    modify_keywords = ["change", "modify", "update", "move", "reschedule",
                       "different time", "different date", "change my reservation"]
    cancel_keywords = ["cancel", "delete", "remove", "cancel my reservation"]
    lookup_keywords = ["check", "look up", "find", "what time", "when is",
                       "do i have", "my reservation", "check my reservation"]

    # Check cancel FIRST (contains "reservation" which would match book)
    for kw in cancel_keywords:
        if kw in text_lower:
            return "cancel"
    for kw in modify_keywords:
        if kw in text_lower:
            return "modify"
    for kw in lookup_keywords:
        if kw in text_lower:
            return "lookup"
    for kw in book_keywords:
        if kw in text_lower:
            return "book"

    return "unknown"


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
        intent = _detect_intent(user_text)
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
        intent = _detect_intent(user_text)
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
        name = _parse_name_from_text(user_text)
        if name:
            ctx.name = name
            _extract_inline_data(ctx, user_text)  # Check for bonus data in same sentence
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the name. Politely ask again for their full name.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_PHONE:
        phone = _parse_phone_from_text(user_text)
        if phone:
            ctx.phone = phone
            # Do NOT extract other data here — digits are phone digits, not guest counts!
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the phone number. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_DATE:
        date = _parse_date_from_text(user_text)
        if date:
            ctx.date = date
            # User might say "tomorrow at 7pm" — extract time too
            if not ctx.time:
                ctx.time = _parse_time_from_text(user_text)
            if not ctx.guests:
                ctx.guests = _parse_guests_from_text(user_text)
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the date. Politely ask again for the date.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_TIME:
        time_str = _parse_time_from_text(user_text)
        if time_str:
            ctx.time = time_str
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the time. Politely ask again for the time.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_GUESTS:
        guests = _parse_guests_from_text(user_text)
        if guests:
            ctx.guests = guests
            ctx.state = State.CONFIRM_RESERVATION
        else:
            response = _llm_phrase("You didn't catch the number of guests. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    # --- CONFIRMATION: Customer says yes/no or corrects details ---

    elif ctx.state == State.CONFIRM_RESERVATION:
        if _is_affirmative(user_text):
            # Customer confirmed — proceed to execute
            ctx.state = State.EXECUTE_RESERVATION
        else:
            # Customer wants to correct something — try to extract what
            corrected = False

            new_guests = _parse_guests_from_text(user_text)
            if new_guests:
                ctx.guests = new_guests
                corrected = True

            new_date = _parse_date_from_text(user_text)
            if new_date:
                ctx.date = new_date
                corrected = True

            new_time = _parse_time_from_text(user_text)
            if new_time:
                ctx.time = new_time
                corrected = True

            new_name = _parse_name_from_text(user_text)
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
        phone = _parse_phone_from_text(user_text)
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
        new_date = _parse_date_from_text(user_text)
        new_time = _parse_time_from_text(user_text)
        new_guests = _parse_guests_from_text(user_text)
        if new_date or new_time or new_guests:
            ctx.new_date = new_date
            ctx.new_time = new_time
            ctx.new_guests = new_guests
            ctx.state = State.CONFIRM_MODIFY
        else:

            fields = _detect_modify_fields(user_text)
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
        new_date = _parse_date_from_text(user_text)
        if new_date:
            ctx.new_date = new_date
            # Check if there are more fields to change
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the date. Politely ask again for the new date.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.MODIFY_ASK_NEW_TIME:
        new_time = _parse_time_from_text(user_text)
        if new_time:
            ctx.new_time = new_time
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't understand the time. Politely ask again for the new time.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.MODIFY_ASK_NEW_GUESTS:
        new_guests = _parse_guests_from_text(user_text)
        if new_guests:
            ctx.new_guests = new_guests
            ctx.state = _next_modify_field_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the number of guests. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response


    elif ctx.state == State.CONFIRM_MODIFY:
        if _is_affirmative(user_text):
            ctx.state = State.EXECUTE_MODIFY
        else:
            # Customer wants to correct — try to parse new values from their response
            corrected = False
            new_date = _parse_date_from_text(user_text)
            new_time = _parse_time_from_text(user_text)
            new_guests = _parse_guests_from_text(user_text)
 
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
        if _is_affirmative(user_text):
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
        if _is_negative(user_text):
            ctx.state = State.DONE  # Customer is done, say goodbye
        else:
            # They want something else — detect new intent
            intent = _detect_intent(user_text)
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
        ctx.name = _parse_name_from_text(text)
    if not ctx.phone:
        ctx.phone = _parse_phone_from_text(text)
    if not ctx.date:
        ctx.date = _parse_date_from_text(text)
    if not ctx.time:
        ctx.time = _parse_time_from_text(text)
    if not ctx.guests:
        ctx.guests = _parse_guests_from_text(text)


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


def _detect_modify_fields(text: str) -> list:
    """
    Detect WHICH fields the user wants to modify from their message.
 
    Looks for keywords like "time", "date", "guests"/"people"/"party size".
    Returns a list like ["time"], ["date", "guests"], etc.
    Returns empty list if nothing recognized.
    """
    text_lower = text.lower()
    fields = []
 
    if any(kw in text_lower for kw in ["date", "day", "when"]):
        fields.append("date")
    if any(kw in text_lower for kw in ["time", "hour", "oclock", "o'clock", "earlier", "later"]):
        fields.append("time")
    if any(kw in text_lower for kw in ["guest", "people", "person", "persons", "party size", "seats", "how many"]):
        fields.append("guests")
 
    return fields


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