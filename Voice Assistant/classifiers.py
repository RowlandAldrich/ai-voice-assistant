# =============================================================================
# SIMPLE CLASSIFIERS
# These determine yes/no responses and user intent without LLM.
# =============================================================================


def is_affirmative(text: str) -> bool:
    """Check if user response is affirmative (yes, correct, sure, etc.)."""
    affirm = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "absolutely",
              "that's right", "that's correct", "sounds good", "perfect", "ok", "okay",
              "confirmed", "confirm", "go ahead", "do it", "please", "yes please"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in affirm or text_lower.startswith("yes")


def is_negative(text: str) -> bool:
    """Check if user response is negative (no, nope, goodbye, etc.)."""
    neg = {"no", "nope", "nah", "wrong", "incorrect", "not right", "cancel",
           "no thanks", "no thank you", "that's all", "nothing", "i'm good",
           "nothing else", "that's it", "goodbye", "bye"}
    text_lower = text.lower().strip().rstrip(".,!?")
    return text_lower in neg or text_lower.startswith("no")

def detect_intent(text: str) -> str:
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

def detect_modify_fields(text: str) -> list:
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