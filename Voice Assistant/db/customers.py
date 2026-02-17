from typing import Optional, Any, Dict
from .connection import get_conn


def create_customer(first_name, last_name, phone, email):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO customers (first_name, last_name, phone, email) VALUES (%s, %s, %s, %s) RETURNING *", (first_name, last_name, phone, email))
        row = cur.fetchone()
        conn.commit()
        return row

def get_customer_by_phone(phone):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM customers WHERE phone = %s", (phone,))
        return cur.fetchone()

def get_or_create_customer(first_name, last_name, phone, email):
    existing = get_customer_by_phone(phone)
    if existing:
        return existing
    return create_customer(first_name, last_name, phone, email)
