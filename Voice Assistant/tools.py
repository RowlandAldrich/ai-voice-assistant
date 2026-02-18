import json
import re
from datetime import datetime, timedelta
from db.connection import get_conn
from db.tables import find_available_table
from db.customers import get_or_create_customer, get_customer_by_phone
from db.reservations import create_reservation_draft, confirm_reservation, update_reservation, cancel_reservation
from db.orders import create_order, add_order_item, update_order_status

# ---------------------------------------------------------------------------
# TOOL SCHEMA  (injected into the system prompt so the LLM knows what exists)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA = """
You have access to the following tools to help customers. When you need to use a tool, output EXACTLY this format on its own line and nothing else:
TOOL_CALL: {"tool": "<tool_name>", "args": {<args as JSON>}}

Wait for the TOOL_RESULT before continuing your response.

Available tools:

1. parse_date
   - Description: Convert natural language date phrases to YYYY-MM-DD format. Use this FIRST when customer says "tomorrow", "friday", "next monday", etc.
   - Args:
       phrase (str): The date phrase from the customer (e.g., "tomorrow", "friday", "next monday")

2. parse_time
   - Description: Convert natural language time to HH:MM format. Use this FIRST when customer says "8pm", "8 o'clock", "noon", etc.
   - Args:
       phrase (str): The time phrase from the customer (e.g., "8pm", "8 o'clock", "noon")

3. check_availability
   - Description: Check if a table is available for a given date, time and party size.
   - Args:
       date (str): Date in YYYY-MM-DD format (use parse_date first if needed)
       time (str): Time in HH:MM format 24h (use parse_time first if needed)
       guests (int): Number of guests

4. make_reservation
   - Description: Create and confirm a table reservation for a customer.
   - Args:
       first_name (str): Customer first name
       last_name (str): Customer last name
       phone (str): Customer phone number
       date (str): Date in YYYY-MM-DD format (use parse_date first if needed)
       time (str): Time in HH:MM format 24h (use parse_time first if needed)
       guests (int): Number of guests

5. get_reservation_by_phone
   - Description: Look up an existing reservation by customer phone number.
   - Args:
       phone (str): Customer phone number

6. update_reservation
   - Description: Modify an existing reservation's date, time, or guest count. Use the customer's phone number.
   - Args:
       phone (str): Customer phone number
       date (str): New date in YYYY-MM-DD format (optional, omit to keep current date)
       time (str): New time in HH:MM format 24h (optional, omit to keep current time)
       guests (int): New number of guests (optional, omit to keep current guest count)

7. cancel_reservation
   - Description: Cancel an existing reservation. Use the customer's phone number.
   - Args:
       phone (str): Customer phone number

8. place_order
   - Description: Place a food/drink order for a customer.
   - Args:
       first_name (str): Customer first name
       last_name (str): Customer last name
       phone (str): Customer phone number
       order_type (str): "dine_in" or "takeaway"
       items (list): List of objects with keys: item_name (str), quantity (int), special_instructions (str)

9. get_menu
   - Description: Retrieve the current restaurant menu.
   - Args: (none required — pass empty object {})
"""

# ---------------------------------------------------------------------------
# TOOL DISPATCHER
# ---------------------------------------------------------------------------

def dispatch_tool(tool_name, args):
    """
    Execute the requested tool and return a plain-text result string
    that gets injected back into the LLM prompt as TOOL_RESULT.
    """
    try:
        if tool_name == "parse_date":
            return _parse_natural_date(**args)
        elif tool_name == "parse_time":
            return _parse_natural_time(**args)
        elif tool_name == "check_availability":
            return _check_availability(**args)
        elif tool_name == "make_reservation":
            return _make_reservation(**args)
        elif tool_name == "get_reservation_by_phone":
            return _get_reservation_by_phone(**args)
        elif tool_name == "update_reservation":
            return _update_reservation(**args)
        elif tool_name == "cancel_reservation":
            return _cancel_reservation(**args)
        elif tool_name == "place_order":
            return _place_order(**args)
        else:
            return f"ERROR: Unknown tool '{tool_name}'"
    except TypeError as e:
        return f"ERROR: Missing or invalid arguments for tool '{tool_name}': {e}"
    except Exception as e:
        return f"ERROR: Tool '{tool_name}' failed: {e}"


# ---------------------------------------------------------------------------
# TOOL IMPLEMENTATIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DATETIME PARSING TOOLS
# ---------------------------------------------------------------------------

def _parse_natural_date(phrase):
    """
    Convert natural language date phrases to YYYY-MM-DD format.
    Examples: "tomorrow", "friday", "next monday"
    """

    phrase = phrase.strip()

    try:
        datetime.strptime(phrase, "%Y-%m-%d")
        return phrase
    except ValueError:
        pass

    phrase = phrase.lower().strip()
    today = datetime.now()
    
    # Handle "today"
    if phrase == "today":
        return today.strftime("%Y-%m-%d")
    
    # Handle "tomorrow"
    if phrase == "tomorrow":
        return (today + timedelta(days=1)).strftime("%Y-%m-%d")
    
    # Handle "day after tomorrow"
    if "day after tomorrow" in phrase:
        return (today + timedelta(days=2)).strftime("%Y-%m-%d")
    
    # Handle day names: "monday", "tuesday", etc.
    weekdays = {
        "monday": 0, "mon": 0,
        "tuesday": 1, "tue": 1, "tues": 1,
        "wednesday": 2, "wed": 2,
        "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
        "friday": 4, "fri": 4,
        "saturday": 5, "sat": 5,
        "sunday": 6, "sun": 6
    }
    
    for day_name, target_weekday in weekdays.items():
        if day_name in phrase:
            current_weekday = today.weekday()
            days_ahead = target_weekday - current_weekday
            
            # If the day already passed this week, go to next week
            if days_ahead <= 0:
                days_ahead += 7
            
            # Handle "next [day]" explicitly
            if "next" in phrase:
                days_ahead += 7
            
            target_date = today + timedelta(days=days_ahead)
            return target_date.strftime("%Y-%m-%d")
    
    # If we can't parse it, return an error message
    return f"ERROR: Could not parse date from '{phrase}'. Please ask the customer for a specific date."


def _parse_natural_time(phrase):
    """
    Convert natural language time to HH:MM format.
    Examples: "8pm", "8 o'clock", "8:30pm", "20:00", "noon", "midnight"
    """

    phrase = phrase.strip()
    try:
        datetime.strptime(phrase, "%H:%M")
        return phrase
    except ValueError:
        pass

    phrase = phrase.lower().strip()
    
    # Handle special cases
    if "noon" in phrase or phrase == "12":
        return "12:00"
    if "midnight" in phrase:
        return "00:00"
    
    # Pattern 1: HH:MM format (24-hour or with am/pm)
    match = re.search(r'(\d{1,2}):(\d{2})\s*(am|pm)?', phrase)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        period = match.group(3)
        
        if period == "pm" and hour < 12:
            hour += 12
        elif period == "am" and hour == 12:
            hour = 0
        
        return f"{hour:02d}:{minute:02d}"
    
    # Pattern 2: Just hour with am/pm (e.g., "8pm", "8 pm", "8 o'clock pm")
    match = re.search(r'(\d{1,2})\s*(?:o\'?clock)?\s*(am|pm)', phrase)
    if match:
        hour = int(match.group(1))
        period = match.group(2)
        
        if period == "pm" and hour < 12:
            hour += 12
        elif period == "am" and hour == 12:
            hour = 0
        
        return f"{hour:02d}:00"
    
    # Pattern 3: Just a number without am/pm - assume evening (17:00-23:00) if < 12
    match = re.search(r'(\d{1,2})', phrase)
    if match:
        hour = int(match.group(1))
        
        # Heuristic: 5-11 without am/pm likely means PM for dinner reservations
        if 5 <= hour <= 11:
            hour += 12
        
        if 0 <= hour <= 23:
            return f"{hour:02d}:00"
    
    return f"ERROR: Could not parse time from '{phrase}'. Please ask the customer to specify AM or PM."

# ---------------------------------------------------------------------------
# DATETIME PARSING TOOLS
# ---------------------------------------------------------------------------

def _check_availability(date, time, guests):
    try:
        start_at = datetime.fromisoformat(f"{date}T{time}:00")
    except ValueError:
        return "ERROR: Invalid date or time format. Use YYYY-MM-DD and HH:MM."

    end_at = start_at + timedelta(hours=2)
    table = find_available_table(start_at, end_at, int(guests))

    if table:
        return (
            f"AVAILABLE: Table #{table['table_number']} is available on {date} at {time} "
            f"for up to {table['capacity']} guests."
        )
    else:
        return f"UNAVAILABLE: No tables available on {date} at {time} for {guests} guests."


def _make_reservation(first_name, last_name, phone, date, time, guests):
    try:
        start_at = datetime.fromisoformat(f"{date}T{time}:00")
    except ValueError:
        return "ERROR: Invalid date or time format. Use YYYY-MM-DD and HH:MM."

    customer = get_or_create_customer(first_name, last_name, phone)

    try:
        reservation = create_reservation_draft(
            customer_id=customer["id"],
            start_at=start_at,
            end_at=None,   # defaults to +2h in reservations.py
            guests=int(guests)
        )
    except ValueError:
        return f"UNAVAILABLE: No tables available on {date} at {time} for {guests} guests."

    confirmed = confirm_reservation(reservation["id"])

    return (
        f"CONFIRMED: Reservation #{confirmed['id']} for {first_name} {last_name}, "
        f"party of {guests}, on {date} at {time}. "
        f"Table #{confirmed.get('table_id', '?')} assigned."
    )


def _get_reservation_by_phone(phone):
    customer = get_customer_by_phone(phone)
    if not customer:
        return f"NOT FOUND: No customer found with phone {phone}."

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.*, t.table_number
            FROM reservations r
            LEFT JOIN tables t ON t.id = r.table_id
            WHERE r.customer_id = %s
              AND r.status NOT IN ('cancelled', 'no_show', 'completed')
            ORDER BY r.start_at ASC
            LIMIT 5
            """,
            (customer["id"],)
        )
        rows = cur.fetchall()

    if not rows:
        return f"NOT FOUND: No active reservations for {customer['first_name']} {customer['last_name']}."

    lines = [f"Reservations for {customer['first_name']} {customer['last_name']}:"]
    for r in rows:
        lines.append(
            f"  - #{r['id']}: {r['start_at'].strftime('%Y-%m-%d %H:%M')}, "
            f"{r['number_of_guests']} guests, table #{r['table_number']}, status: {r['status']}"
        )
    return "\n".join(lines)


def _update_reservation(phone, date=None, time=None, guests=None):
    """Update an existing reservation by phone number."""
    from datetime import timedelta
    
    # Look up the customer and their reservation
    customer = get_customer_by_phone(phone)
    if not customer:
        return f"ERROR: No customer found with phone {phone}."
    
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT * FROM reservations 
               WHERE customer_id = %s 
               AND status NOT IN ('cancelled', 'no_show', 'completed')
               ORDER BY start_at ASC 
               LIMIT 1""",
            (customer["id"],)
        )
        reservation = cur.fetchone()
    
    if not reservation:
        return f"ERROR: No active reservation found for {customer['first_name']} {customer['last_name']}."
    
    # Build datetime objects if date/time provided
    start_at = None
    end_at = None
    
    if date or time:
        # Use provided values or keep existing ones
        use_date = date if date else reservation["start_at"].strftime("%Y-%m-%d")
        use_time = time if time else reservation["start_at"].strftime("%H:%M")
        
        try:
            start_at = datetime.fromisoformat(f"{use_date}T{use_time}:00")
            end_at = start_at + timedelta(hours=2)
        except ValueError:
            return "ERROR: Invalid date or time format. Use YYYY-MM-DD and HH:MM."
    
    try:
        updated = update_reservation(
            reservation_id=reservation["id"],
            start_at=start_at,
            end_at=end_at,
            guests=int(guests) if guests else None
        )
        
        # Look up table number for confirmation
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT table_number FROM tables WHERE id = %s", (updated["table_id"],))
            tbl = cur.fetchone()
        table_number = tbl["table_number"] if tbl else updated["table_id"]
        
        return (
            f"UPDATED: Reservation #{updated['id']} has been updated. "
            f"New details: {updated['start_at'].strftime('%Y-%m-%d %H:%M')}, "
            f"{updated['number_of_guests']} guests, table #{table_number}."
        )
    except ValueError as e:
        return f"ERROR: {str(e)}"


def _cancel_reservation(phone):
    """Cancel an existing reservation by phone number."""
    # Look up the customer and their reservation
    customer = get_customer_by_phone(phone)
    if not customer:
        return f"ERROR: No customer found with phone {phone}."
    
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT * FROM reservations 
               WHERE customer_id = %s 
               AND status NOT IN ('cancelled', 'no_show', 'completed')
               ORDER BY start_at ASC 
               LIMIT 1""",
            (customer["id"],)
        )
        reservation = cur.fetchone()
    
    if not reservation:
        return f"ERROR: No active reservation found for {customer['first_name']} {customer['last_name']}."
    
    try:
        cancelled = cancel_reservation(reservation["id"])
        return (
            f"CANCELLED: Reservation #{cancelled['id']} for {customer['first_name']} {customer['last_name']} "
            f"on {cancelled['start_at'].strftime('%Y-%m-%d %H:%M')} has been cancelled."
        )
    except ValueError as e:
        return f"ERROR: {str(e)}"
    

def _place_order(first_name, last_name, phone, order_type, items):
    customer = get_or_create_customer(first_name, last_name, phone)
    order = create_order(customer_id=customer["id"], order_type=order_type, status="draft")

    item_lines = []
    for item in items:
        add_order_item(
            order_id=order["id"],
            item_name=item.get("item_name", ""),
            quantity=int(item.get("quantity", 1)),
            special_instructions=item.get("special_instructions", "")
        )
        item_lines.append(f"{item.get('quantity', 1)}x {item.get('item_name', '')}")

    update_order_status(order["id"], "confirmed")

    return (
        f"ORDER PLACED: Order #{order['id']} for {first_name} {last_name} ({order_type}). "
        f"Items: {', '.join(item_lines)}."
    )