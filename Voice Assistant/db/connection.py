import os
from datetime import datetime
import psycopg
from psycopg.rows import dict_row

def get_conn():
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("Missing env variable: DATABASE_URL")
    return psycopg.connect(dsn, row_factory=dict_row)

def parse_dt(value):
    return datetime.fromisoformat(value.replace("Z", ""))
