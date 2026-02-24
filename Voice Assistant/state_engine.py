"""
state_engine.py

The core engine that:
1. Takes user input
2. Uses the state machine to decide what to do
3. Extracts data from user input via LLM
4. Calls tools when the state machine says so
5. Uses LLM to phrase responses naturally
6. Advances the state

The LLM NEVER decides logic — it only phrases text and extracts data.
"""

import re
from typing import Callable, Optional
from datetime import datetime, timedelta

from conversation_state import State, ConversationContext, get_state_instruction
from tools import dispatch_tool
from llm import call_once


# ---------------------------------------------------------------------------
# DATE / TIME PARSING (rule-based, no LLM needed for common patterns)
# ---------------------------------------------------------------------------

def _parse_date_from_text(text: str) -> Optional[str]:
    """Try to extract a YYYY-MM-DD date from user text. Returns None if not found."""
    text_lower = text.lower().strip()

    # Direct YYYY-MM-DD
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if match:
        return match.group(1)

    today = datetime.now()

    # "today"
    if "today" in text_lower:
        return today.strftime("%Y-%m-%d")

    # "tomorrow"
    if "tomorrow" in text_lower:
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")

    # Day names
    day_names = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6
    }
    for day_name, day_num in day_names.items():
        if day_name in text_lower:
            days_ahead = day_num - today.weekday()
            if days_ahead <= 0:
                days_ahead += 7
            return (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    # Month Day format: "June 6", "June 6th", "6th of June"
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12
    }
    for month_name, month_num in months.items():
        # "June 6" or "June 6th"
        pattern = rf"{month_name}\s+(\d{{1,2}})"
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

        # "6th of June" or "6 June"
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
    """Try to extract HH:MM (24h) time from user text. Returns None if not found."""
    text_lower = text.lower().strip()

    # Direct HH:MM
    match = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    if match:
        h, m = int(match.group(1)), int(match.group(2))
        # Check for PM after the time
        after = text_lower[match.end():]
        if "pm" in after or "p.m" in after:
            if h < 12:
                h += 12
        elif "am" in after or "a.m" in after:
            if h == 12:
                h = 0
        return f"{h:02d}:{m:02d}"

    # "3 pm", "3pm", "3 p.m.", "3 o'clock"
    match = re.search(r"\b(\d{1,2})\s*(?:o'?clock)?\s*(am|pm|a\.m\.?|p\.m\.?)", text_lower)
    if match:
        h = int(match.group(1))
        period = match.group(2)
        if "p" in period and h < 12:
            h += 12
        elif "a" in period and h == 12:
            h = 0
        return f"{h:02d}:00"

    # "noon"
    if "noon" in text_lower:
        return "12:00"

    # "midnight"
    if "midnight" in text_lower:
        return "00:00"

    # Bare number like "at 8" or "at 7" - assume PM for dinner hours
    match = re.search(r"\bat\s+(\d{1,2})\b", text_lower)
    if match:
        h = int(match.group(1))
        if 1 <= h <= 11:  # assume PM for restaurant
            h += 12
        return f"{h:02d}:00"

    return None


def _parse_guests_from_text(text: str) -> Optional[int]:
    """Try to extract guest count from user text."""
    text_lower = text.lower().strip()

    # Remove filler words
    text_lower = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right|no|not|nope)[,.\s!]*",
        "", text_lower
    ).strip()

    # "4 people", "4 guests", "4 persons"
    match = re.search(r"\b(\d{1,2})\s*(?:people|guests|persons|diners)", text_lower)
    if match:
        return int(match.group(1))

    # "for 4", "of 4", "table for 4"
    match = re.search(r"(?:for|of)\s+(\d{1,2})\b", text_lower)
    if match:
        return int(match.group(1))

    # "guest number is 3", "number of guests is 3", "guests: 3", "will be 3", "should be 3"
    # But NOT "phone number is X" - exclude phone context
    if not re.search(r"\bphone\b", text_lower):
        match = re.search(r"(?:guest|guests|number|party|will be|should be|it's|is)\s+(?:is\s+|of\s+|:?\s*)(\d{1,2})\b", text_lower)
        if match:
            return int(match.group(1))

    # Word numbers with word boundary: "two people", "three guests", "for two"
    word_nums = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12
    }
    for word, num in word_nums.items():
        # Use word boundary to prevent "phone" matching "one"
        if re.search(rf"\b{word}\b", text_lower):
            return num

    # ONLY match bare numbers if the sentence is very short (user just says "4" or "just 2")
    words = text_lower.split()
    if len(words) <= 3:
        match = re.search(r"\b(\d{1,2})\b", text_lower)
        if match:
            val = int(match.group(1))
            if 1 <= val <= 20:  # reasonable guest count
                return val

    return None


def _parse_phone_from_text(text: str) -> Optional[str]:
    """Extract phone number from text."""
    # Remove leading filler words
    cleaned = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right)[,.\s!]*",
        "", text, flags=re.IGNORECASE
    ).strip()
    # Remove common filler phrases
    cleaned = re.sub(r"(?i)\b(my|phone|number|is|it's|its|it|the)\b", "", cleaned).strip()
    # Find digits (with optional separators)
    digits = re.findall(r"[\d\-\s\+\(\)]+", cleaned)
    if digits:
        # Take the longest match
        longest = max(digits, key=len).strip()
        if len(re.sub(r"\D", "", longest)) >= 3:  # at least 3 digits
            return longest
    return None


def _parse_name_from_text(text: str) -> Optional[str]:
    """Extract name from text. Uses simple heuristics."""
    text = text.strip()

    # Step 1: Remove leading filler words (yes, yeah, sure, so, well, ok, etc.)
    text = re.sub(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|so|well|right|hi|hello|hey)"
        r"[,.\s!]*",
        "", text, flags=re.IGNORECASE
    ).strip()

    # Step 2: Remove common name-introduction prefixes (order matters — longest first)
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

    # Step 4: If what remains looks like a name (1-4 words), return it
    words = text.split()
    if 1 <= len(words) <= 4:
        # Basic check: at least one word should start with uppercase or be short enough
        return text.strip()

    return None


def _is_affirmative(text: str) -> bool:
    """Check if user response is affirmative (yes, correct, sure, etc.)."""
    affirm = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "absolutely",
              "that's right", "that's correct", "sounds good", "perfect", "ok", "okay",
              "confirmed", "confirm", "go ahead", "do it", "please", "yes please"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in affirm or text_lower.startswith("yes")


def _is_negative(text: str) -> bool:
    """Check if user response is negative."""
    neg = {"no", "nope", "nah", "wrong", "incorrect", "not right", "cancel",
           "no thanks", "no thank you", "that's all", "nothing", "i'm good",
           "nothing else", "that's it", "goodbye", "bye"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in neg or text_lower.startswith("no")


# ---------------------------------------------------------------------------
# INTENT DETECTION (rule-based first, LLM fallback)
# ---------------------------------------------------------------------------

def _detect_intent(text: str) -> str:
    """Detect user intent from text. Returns: book, modify, cancel, lookup, unknown."""
    text_lower = text.lower()

    book_keywords = ["book", "reserve", "reservation", "table for", "make a reservation",
                     "new reservation", "i'd like to book", "i want to book",
                     "i would like to book", "i'd like a table", "book a table"]
    modify_keywords = ["change", "modify", "update", "move", "reschedule",
                       "different time", "different date", "change my reservation"]
    cancel_keywords = ["cancel", "delete", "remove", "cancel my reservation"]
    lookup_keywords = ["check", "look up", "find", "what time", "when is",
                       "do i have", "my reservation", "check my reservation"]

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


# ---------------------------------------------------------------------------
# LLM PHRASING (the ONLY thing the LLM does)
# ---------------------------------------------------------------------------

def _llm_phrase(task: str, user_text: str = "", context_info: str = "") -> str:
    """
    Use the LLM solely to phrase a response naturally.
    The LLM gets a specific task and must produce ONLY the spoken text.
    """
    context_line = f"\nAdditional context: {context_info}" if context_info else ""
    prompt = f"""You are Bob, a friendly phone receptionist at Gourmet Bistro restaurant.
Your ONLY job is to say EXACTLY what the instruction tells you to say. Nothing more.
STRICT RULES:
- Do NOT mention any technical details, tools, systems, or internal processes.
- Do NOT ask for information that the instruction does NOT tell you to ask for.
- Do NOT summarize or confirm details that the instruction does NOT tell you to confirm.
- Do NOT invent, assume, or guess any data (like guest count, dates, times).
- Keep it to 1-2 short sentences maximum.
- Respond with ONLY the spoken text — nothing else.

Instruction: {task}
{f'Customer just said: {user_text}' if user_text else ''}{context_line}
Bob:"""

    response = call_once(prompt)

    # Safety: strip any technical leakage
    response = re.sub(r"TOOL_CALL.*", "", response, flags=re.DOTALL)
    response = re.sub(r"TOOL_RESULT.*", "", response, flags=re.DOTALL)
    response = re.sub(r"\{.*?\"tool\".*?\}", "", response, flags=re.DOTALL)
    return response.strip()


# ---------------------------------------------------------------------------
# MAIN ENGINE
# ---------------------------------------------------------------------------

def process_turn(ctx: ConversationContext, user_text: str,
                 on_sentence: Callable[[str], None]) -> str:
    """
    Process one turn of the conversation.

    1. Uses the state machine to decide what to do
    2. Extracts data from user_text if needed
    3. Calls tools if the state machine says so
    4. Uses LLM to phrase the response
    5. Advances the state
    6. Returns the full response text

    on_sentence is called with each sentence chunk for TTS.
    """

    # =====================================================================
    # PHASE 1: Extract data from user input based on current state
    # =====================================================================

    if ctx.state == State.GREETING:
        # First turn — check if user already stated intent + some data
        intent = _detect_intent(user_text)
        if intent != "unknown":
            ctx.intent = intent
            # Try to extract any data they might have given upfront
            _extract_inline_data(ctx, user_text)
            ctx.state = _next_state_for_intent(ctx)
        else:
            ctx.state = State.IDENTIFY_INTENT

    elif ctx.state == State.IDENTIFY_INTENT:
        intent = _detect_intent(user_text)
        if intent != "unknown":
            ctx.intent = intent
            _extract_inline_data(ctx, user_text)
            ctx.state = _next_state_for_intent(ctx)
        else:
            # Ask again
            response = _llm_phrase(
                "You didn't understand what the customer wants. "
                "Politely ask if they'd like to make a reservation, modify one, or cancel one.",
                user_text
            )
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_NAME:
        name = _parse_name_from_text(user_text)
        if name:
            ctx.name = name
            # Check if they gave extra data in the same sentence
            _extract_inline_data(ctx, user_text)
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the name. Politely ask again for their full name.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_PHONE:
        phone = _parse_phone_from_text(user_text)
        if phone:
            ctx.phone = phone
            # Do NOT call _extract_inline_data here - numbers in this context are phone digits, not guest counts
            ctx.state = _advance_booking_state(ctx)
        else:
            response = _llm_phrase("You didn't catch the phone number. Politely ask again.", user_text)
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.ASK_DATE:
        date = _parse_date_from_text(user_text)
        if date:
            ctx.date = date
            # Also extract time and guests if mentioned in the same sentence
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

    elif ctx.state == State.CONFIRM_RESERVATION:
        if _is_affirmative(user_text):
            ctx.state = State.EXECUTE_RESERVATION
        else:
            # Customer might be correcting a specific field rather than saying "no"
            # Try to extract any corrections from their response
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
                # Only update name if nothing else was parsed (to avoid misinterpreting)
                ctx.name = new_name
                corrected = True

            if corrected:
                # Re-confirm with updated details
                ctx.state = State.CONFIRM_RESERVATION
            else:
                # Couldn't understand the correction — ask what to change
                response = _llm_phrase(
                    "The customer wants to change something about the reservation but you're not sure what. "
                    "Ask them specifically what they'd like to correct: the name, date, time, or number of guests?",
                    user_text,
                    ctx.collected_summary()
                )
                _speak(response, on_sentence)
                return response

    elif ctx.state in (State.MODIFY_ASK_PHONE, State.CANCEL_ASK_PHONE, State.LOOKUP_ASK_PHONE):
        phone = _parse_phone_from_text(user_text)
        if phone:
            ctx.phone = phone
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
        # Try to extract what they want to change
        new_date = _parse_date_from_text(user_text)
        new_time = _parse_time_from_text(user_text)
        new_guests = _parse_guests_from_text(user_text)
        if new_date or new_time or new_guests:
            ctx.new_date = new_date
            ctx.new_time = new_time
            ctx.new_guests = new_guests
            ctx.state = State.EXECUTE_MODIFY
        else:
            response = _llm_phrase(
                "You didn't understand what they want to change. "
                "Ask again: would they like to change the date, time, or number of guests?",
                user_text
            )
            _speak(response, on_sentence)
            return response

    elif ctx.state == State.CONFIRM_CANCEL:
        if _is_affirmative(user_text):
            ctx.state = State.EXECUTE_CANCEL
        else:
            response = _llm_phrase("The customer decided not to cancel. Say that's fine and ask if there's anything else.", user_text)
            _speak(response, on_sentence)
            ctx.state = State.ANYTHING_ELSE
            return response

    elif ctx.state == State.ANYTHING_ELSE:
        if _is_negative(user_text):
            ctx.state = State.DONE
        else:
            # They want something else — detect intent
            intent = _detect_intent(user_text)
            if intent != "unknown":
                ctx.reset_flow()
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

    instruction = get_state_instruction(ctx)
    action = instruction["action"]

    if action == "tool_call":
        tool_name = instruction["tool"]
        tool_args = instruction["tool_args"]

        print(f"\n[TOOL] {tool_name}({tool_args})")
        result = dispatch_tool(tool_name, tool_args)
        print(f"[TOOL RESULT] {result}\n")

        ctx.last_tool_result = result

        # Check if tool succeeded
        if result.startswith("ERROR") or result.startswith("INCOMPLETE"):
            response = _llm_phrase(
                f"Something went wrong with the reservation. Tell the customer in a friendly way: {result}",
                context_info=ctx.collected_summary()
            )
            _speak(response, on_sentence)
            return response
        else:
            # Success — phrase the result naturally
            response = _llm_phrase(
                f"The operation was successful. Tell the customer the good news based on this result: {result}. "
                f"Then ask if there's anything else you can help with.",
                context_info=ctx.collected_summary()
            )
            _speak(response, on_sentence)
            ctx.state = State.ANYTHING_ELSE
            return response

    elif action == "ask" or action == "respond":
        response = _llm_phrase(instruction["llm_task"], user_text)
        _speak(response, on_sentence)

        # If this is DONE state, we're finished
        if ctx.state == State.DONE:
            pass  # conversation over

        return response

    elif action == "extract":
        # This shouldn't normally be reached as we handle extraction in Phase 1
        response = _llm_phrase("Ask the customer how you can help them today.", user_text)
        _speak(response, on_sentence)
        return response

    return ""


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _extract_inline_data(ctx: ConversationContext, text: str):
    """Try to extract any reservation data mentioned in the text."""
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
    """Given the intent, determine the first state to go to."""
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
    """Determine the next missing field in the booking flow."""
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


def _speak(text: str, on_sentence: Callable[[str], None]):
    """Split text into sentences and send to TTS."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and len(sentence) > 1:
            on_sentence(sentence)