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
You have access to the following tools to help customers. When you need to use a tool, output EXACTLY this format on its own line and NOTHING ELSE:
TOOL_CALL: {"tool": "<tool_name>", "args": {<args as JSON>}}

IMPORTANT RULES:
- Wait for the TOOL_RESULT before continuing your response.
- You MUST NOT invent or create new tools. ONLY use the 5 tools listed below.
- Do NOT call a tool until you have ALL required information from the customer.
- If you still need to ask the customer for information (name, phone, date, time, guests), just ask — do NOT call any tool yet.
- Convert natural language dates/times yourself (e.g. "tomorrow" → "2026-02-19", "8 PM" → "20:00") before passing them to tools.

Available tools:

1. check_availability
   - Check if a table is available for a given date, time and party size.
   - Args:
       date (str): Date in YYYY-MM-DD format
       time (str): Time in HH:MM format (24h)
       guests (int): Number of guests

2. make_reservation
   - Create and confirm a table reservation. Use ONLY when you have ALL details.
   - Args:
       name (str): Customer full name (e.g. "James Potter")
       phone (str): Customer phone number
       date (str): Date in YYYY-MM-DD format
       time (str): Time in HH:MM format (24h)
       guests (int): Number of guests

3. get_reservation_by_phone
   - Look up an existing reservation by customer phone number.
   - Args:
       phone (str): Customer phone number

4. update_reservation
   - Modify an existing reservation's date, time, or guest count.
   - Args:
       phone (str): Customer phone number
       date (str): New date in YYYY-MM-DD format (optional, omit to keep current)
       time (str): New time in HH:MM format (optional, omit to keep current)
       guests (int): New number of guests (optional, omit to keep current)

5. cancel_reservation
   - Cancel an existing reservation.
   - Args:
       phone (str): Customer phone number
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
        if tool_name == "check_availability":
            return _check_availability(**args)
        elif tool_name == "make_reservation":
            return _make_reservation(**args)
        elif tool_name == "get_reservation_by_phone":
            return _get_reservation_by_phone(**args)
        elif tool_name == "update_reservation":
            return _update_reservation(**args)
        elif tool_name == "cancel_reservation":
            return _cancel_reservation(**args)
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

def _check_availability(date, time, guests):
    if not date or not date.strip():
        return "INCOMPLETE: Date is missing. Ask the customer what date they want."
    if not time or not time.strip():
        return "INCOMPLETE: Time is missing. Ask the customer what time they want."
    if not guests:
        return "INCOMPLETE: Number of guests is missing. Ask the customer how many guests."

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


def _make_reservation(name=None, first_name=None, last_name=None, phone=None, date=None, time=None, guests=None):
    # Handle name splitting: accept either "name" or "first_name"/"last_name"
    if name and not first_name:
        parts = name.strip().split(None, 1)
        first_name = parts[0] if len(parts) >= 1 else ""
        last_name = parts[1] if len(parts) >= 2 else ""
    
    # Validate all required fields are present
    if not first_name or not first_name.strip():
        return "INCOMPLETE: Customer name is missing. Ask the customer for their full name."
    if not last_name:
        last_name = ""  # Allow empty last name rather than blocking
    if not phone or not phone.strip():
        return "INCOMPLETE: Phone number is missing. Ask the customer for their phone number."
    if not date or not date.strip():
        return "INCOMPLETE: Date is missing. Ask the customer what date they want."
    if not time or not time.strip():
        return "INCOMPLETE: Time is missing. Ask the customer what time they want."
    if not guests:
        return "INCOMPLETE: Number of guests is missing. Ask the customer how many guests."

    try:
        start_at = datetime.fromisoformat(f"{date}T{time}:00")
    except ValueError:
        return "ERROR: Invalid date or time format. Use YYYY-MM-DD and HH:MM."

    today = datetime.now()
    if start_at.year < today.year:
        return f"ERROR: Year {start_at.year} is in the past. Please use the correct year ({today.year} or later)."
    if start_at < today:
        return f"ERROR: Cannot make reservations in the past. Please choose a future date."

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