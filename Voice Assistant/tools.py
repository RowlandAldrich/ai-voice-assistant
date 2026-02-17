import json
from datetime import datetime, timedelta
from db.connection import get_conn
from db.tables import find_available_table
from db.customers import get_or_create_customer, get_customer_by_phone
from db.reservations import create_reservation_draft, confirm_reservation
from db.orders import create_order, add_order_item, update_order_status

# ---------------------------------------------------------------------------
# TOOL SCHEMA  (injected into the system prompt so the LLM knows what exists)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA = """
You have access to the following tools to help customers. When you need to use a tool, output EXACTLY this format on its own line and nothing else:
TOOL_CALL: {"tool": "<tool_name>", "args": {<args as JSON>}}

Wait for the TOOL_RESULT before continuing your response.

Available tools:

1. check_availability
   - Description: Check if a table is available for a given date, time and party size.
   - Args:
       date (str): Date in YYYY-MM-DD format
       time (str): Time in HH:MM format (24h)
       guests (int): Number of guests

2. make_reservation
   - Description: Create and confirm a table reservation for a customer.
   - Args:
       first_name (str): Customer first name
       last_name (str): Customer last name
       phone (str): Customer phone number
       email (str): Customer email address (use empty string if not provided)
       date (str): Date in YYYY-MM-DD format
       time (str): Time in HH:MM format (24h)
       guests (int): Number of guests

3. get_reservation_by_phone
   - Description: Look up an existing reservation by customer phone number.
   - Args:
       phone (str): Customer phone number

4. place_order
   - Description: Place a food/drink order for a customer.
   - Args:
       first_name (str): Customer first name
       last_name (str): Customer last name
       phone (str): Customer phone number
       order_type (str): "dine_in" or "takeaway"
       items (list): List of objects with keys: item_name (str), quantity (int), special_instructions (str)

5. get_menu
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
        if tool_name == "check_availability":
            return _check_availability(**args)
        elif tool_name == "make_reservation":
            return _make_reservation(**args)
        elif tool_name == "get_reservation_by_phone":
            return _get_reservation_by_phone(**args)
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


def _make_reservation(first_name, last_name, phone, email, date, time, guests):
    try:
        start_at = datetime.fromisoformat(f"{date}T{time}:00")
    except ValueError:
        return "ERROR: Invalid date or time format. Use YYYY-MM-DD and HH:MM."

    customer = get_or_create_customer(first_name, last_name, phone, email or "")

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


def _place_order(first_name, last_name, phone, order_type, items):
    customer = get_or_create_customer(first_name, last_name, phone, "")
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