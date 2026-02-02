from typing import Optional, Any, Dict, List
from datetime import datetime, timedelta
from .connection import get_conn

def list_tables(active_only):
    with get_conn() as conn, conn.cursor() as cur:
        if active_only:
            cur.execute("SELECT * FROM tables WHERE is_active = TRUE ORDER BY table_number")
        else:
            cur.execute("SELECT * FROM tables ORDER BY table_number")
        return list(cur.fetchall())

def find_available_table(start_at, end_at, guests):
    if end_at is None:
        end_at = start_at + timedelta(hours=2)

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.*
            FROM tables t
            WHERE t.is_active = TRUE
              AND t.capacity >= %s
              AND NOT EXISTS (
                  SELECT 1
                  FROM reservations r
                  WHERE r.table_id = t.id
                    AND r.status NOT IN ('cancelled', 'no_show', 'completed')
                    AND r.start_at < %s
                    AND COALESCE(r.end_at, r.start_at + interval '2 hours') > %s
              )
            ORDER BY t.capacity ASC, t.table_number ASC
            LIMIT 1
            """, (guests, end_at, start_at))
        return cur.fetchone()
