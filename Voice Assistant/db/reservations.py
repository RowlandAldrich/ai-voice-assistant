from typing import Optional, Dict
from datetime import datetime
from .connection import get_conn
from .tables import find_available_table

def create_reservation_draft(customer_id: int, start_at: datetime, end_at: Optional[datetime], guests: int) -> Dict:
    table = find_available_table(start_at, end_at, guests)
    if not table:
        raise ValueError("No available table")

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO reservations (start_at, end_at, number_of_guests, status, customer_id, table_id) VALUES (%s, %s, %s, 'draft', %s, %s) RETURNING *",
                    (start_at, end_at, guests, customer_id, table["id"]))
        row = cur.fetchone()
        conn.commit()
        return row

def confirm_reservation(reservation_id: int) -> Dict:
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("UPDATE reservations SET status = 'confirmed' WHERE id = %s RETURNING *", (reservation_id))
        row = cur.fetchone()
        if not row:
            raise ValueError("Reservation not found")
        conn.commit()
        return row
