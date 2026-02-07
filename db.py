import sqlite3
from pathlib import Path

DB_PATH = Path("mobile_usage.db")

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS usage_records (
        usage_id TEXT PRIMARY KEY,
        user_id TEXT,
        plan_id TEXT,
        usage_date TEXT,
        time_block TEXT,
        call_minutes REAL,
        sms_count INTEGER,
        network_type TEXT,
        device_type TEXT,
        location_city TEXT,
        location_state TEXT,
        location_country TEXT,
        is_roaming INTEGER,
        data_used_mb REAL
    )
    """)
    conn.commit()
    conn.close()

def seed_from_csv(df):
    """Seed db if empty."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM usage_records")
    count = cur.fetchone()[0]
    if count > 0:
        conn.close()
        return

    rows = []
    for _, r in df.iterrows():
        rows.append((
            str(r["usage_id"]),
            str(r["user_id"]),
            str(r["plan_id"]),
            str(r["usage_date"]),
            str(r["time_block"]),
            float(r["call_minutes"]),
            int(r["sms_count"]),
            str(r["network_type"]),
            str(r["device_type"]),
            str(r["location_city"]),
            str(r["location_state"]),
            str(r["location_country"]),
            1 if bool(r["is_roaming"]) else 0,
            float(r["data_used_mb"])
        ))

    cur.executemany("""
        INSERT OR IGNORE INTO usage_records
        (usage_id,user_id,plan_id,usage_date,time_block,call_minutes,sms_count,network_type,device_type,
         location_city,location_state,location_country,is_roaming,data_used_mb)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()
    conn.close()
