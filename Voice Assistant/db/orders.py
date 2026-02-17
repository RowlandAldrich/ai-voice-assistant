from typing import Optional, Any, Dict
from .connection import get_conn

def create_order(customer_id, order_type = "dine_in", status = "draft"):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO orders (order_type, status, customer_id) VALUES (%s, %s, %s) RETURNING *", (order_type, status, customer_id))
        row = cur.fetchone()
        conn.commit()
        return row

def add_order_item(order_id, item_name, quantity, special_instructions):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO order_items (item_name, quantity, special_instructions, order_id) VALUES (%s, %s, %s, %s) RETURNING *", 
                    (item_name, quantity, special_instructions, order_id))
        row = cur.fetchone()
        conn.commit()
        return row

def update_order_status(order_id, status):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("UPDATE orders SET status=%s WHERE id=%s RETURNING *", (status, order_id))
        row = cur.fetchone()
        if not row:
            raise ValueError("Order not found")
        conn.commit()
        return row

def get_order_with_items(order_id):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM orders WHERE id=%s", (order_id,))
        order = cur.fetchone()
        if not order:
            raise ValueError("Order not found")

        cur.execute("SELECT * FROM order_items WHERE order_id=%s ORDER BY id ASC", (order_id,))
        items = list(cur.fetchall())

    return {"order": order, "items": items}
