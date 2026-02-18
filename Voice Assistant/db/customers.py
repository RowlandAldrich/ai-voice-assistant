from .connection import get_conn
import re

def normalize_phone(phone):
    """
    Remove all non-digit characters from phone number.
    ex.: "07-36-71-58-33" -> "0736715833"
    """
    return re.sub(r'\D', '', phone)

def create_customer(first_name, last_name, phone):
    phone = normalize_phone(phone)
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO customers (first_name, last_name, phone) VALUES (%s, %s, %s) RETURNING *", (first_name, last_name, phone))
        row = cur.fetchone()
        conn.commit()
        return row

def get_customer_by_phone(phone):
    phone = normalize_phone(phone)
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM customers WHERE phone = %s", (phone,))
        return cur.fetchone()

def get_or_create_customer(first_name, last_name, phone):
    existing = get_customer_by_phone(phone)
    if existing:
        return existing
    return create_customer(first_name, last_name, phone)
