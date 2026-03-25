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

import re
from typing import Optional
from datetime import datetime, timedelta


def parse_date(text: str) -> Optional[str]:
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



def parse_time(text: str) -> Optional[str]:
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



def parse_guests(text: str) -> Optional[int]:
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



def parse_phone(text: str) -> Optional[str]:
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



def parse_name(text: str) -> Optional[str]:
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
