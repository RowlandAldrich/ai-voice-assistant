from typing import Optional, Dict
from datetime import datetime
from .connection import get_conn
from .tables import find_available_table

def create_reservation_draft(customer_id, start_at, end_at, guests):
    table = find_available_table(start_at, end_at, guests)
    if not table:
        raise ValueError("No available table")

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO reservations (start_at, end_at, number_of_guests, status, customer_id, table_id) VALUES (%s, %s, %s, 'draft', %s, %s) RETURNING *",
                    (start_at, end_at, guests, customer_id, table["id"]))
        row = cur.fetchone()
        conn.commit()
        return row

def confirm_reservation(reservation_id):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("UPDATE reservations SET status = 'confirmed' WHERE id = %s RETURNING *", (reservation_id,))
        row = cur.fetchone()
        if not row:
            raise ValueError("Reservation not found")
        conn.commit()
        return row

def update_reservation(reservation_id, start_at: Optional[datetime] = None, end_at: Optional[datetime] = None, guests: Optional[int] = None):
    """Update an existing reservation's time or guest count."""
    with get_conn() as conn, conn.cursor() as cur:
        # First get the current reservation
        cur.execute("SELECT * FROM reservations WHERE id = %s", (reservation_id,))
        current = cur.fetchone()
        if not current:
            raise ValueError("Reservation not found")
        
        # Use new values or keep existing ones
        new_start = start_at if start_at else current["start_at"]
        new_end = end_at if end_at else current["end_at"]
        new_guests = guests if guests else current["number_of_guests"]
        
        # Check if a new table is needed (if time or guest count changed)
        if start_at or guests:
            # Find a new available table
            new_table = find_available_table(new_start, new_end, new_guests)
            if not new_table:
                raise ValueError("No available table for the new time/guest count")
            table_id = new_table["id"]
        else:
            table_id = current["table_id"]
        
        # Update the reservation
        cur.execute(
            """UPDATE reservations 
               SET start_at = %s, end_at = %s, number_of_guests = %s, table_id = %s 
               WHERE id = %s 
               RETURNING *""",
            (new_start, new_end, new_guests, table_id, reservation_id)
        )
        row = cur.fetchone()
        conn.commit()
        return row

def cancel_reservation(reservation_id):
    """Cancel an existing reservation."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("UPDATE reservations SET status = 'cancelled' WHERE id = %s RETURNING *", (reservation_id,))
        row = cur.fetchone()
        if not row:
            raise ValueError("Reservation not found")
        conn.commit()
        return row