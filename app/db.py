import sqlite3
from pathlib import Path
DB_PATH=Path(__file__).resolve().parent.parent/"recoverai.db"

def connect():
    c=sqlite3.connect(DB_PATH)
    c.row_factory=sqlite3.Row
    return c

def init_db():
    c=connect()
    c.executescript('''
    CREATE TABLE IF NOT EXISTS transactions(
      id TEXT PRIMARY KEY, customer_id TEXT, amount REAL, payment_method TEXT,
      failure_code TEXT, failure_reason TEXT, previous_attempts INTEGER,
      previous_success_rate REAL, customer_tenure_days INTEGER, retry_count INTEGER,
      status TEXT, recovered_amount REAL, created_at TEXT, metadata_json TEXT);
    CREATE TABLE IF NOT EXISTS audit(
      id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, event_type TEXT,
      actor TEXT, payload_json TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS evaluation_runs(
      id INTEGER PRIMARY KEY AUTOINCREMENT, metrics_json TEXT, created_at TEXT);
    ''')
    c.commit(); c.close()
