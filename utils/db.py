"""
Database layer — SQLite for persistent storage across machines/refreshes
"""
import sqlite3
import json
import os
import pandas as pd
import numpy as np

DB_PATH = os.environ.get(
    "DATABASE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "dashboard.db")
)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db()
    c = conn.cursor()

    # Predictions table
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            driver_id TEXT,
            vehicle_type TEXT,
            timestamp TEXT,
            predicted_risk REAL,
            risk_label TEXT,
            incident_probability REAL,
            predicted_incident INTEGER,
            fatigue_score REAL,
            avg_speed_kmh REAL,
            weather TEXT,
            time_of_day TEXT,
            road_type TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # KPI snapshots table (for trend tracking)
    c.execute("""
        CREATE TABLE IF NOT EXISTS kpi_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_date TEXT,
            avg_risk REAL,
            high_risk_count INTEGER,
            total_sessions INTEGER,
            incident_rate REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Live predictions log
    c.execute("""
        CREATE TABLE IF NOT EXISTS live_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_data TEXT,
            predicted_risk REAL,
            risk_label TEXT,
            incident_probability REAL,
            shap_top_features TEXT,
            route_recommendation TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()

    # Populate from CSV if table is empty
    c.execute("SELECT COUNT(*) FROM predictions")
    if c.fetchone()[0] == 0:
        _seed_from_csv(conn)

    conn.close()
    print(f"✅ Database initialized: {DB_PATH}")


def _seed_from_csv(conn):
    """Seed predictions table from trained model test predictions CSV"""
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "test_predictions.csv")
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    df = df.head(1000)  # keep DB lean for demo

    risk_label_map = lambda r: "High" if r > 0.60 else ("Medium" if r > 0.35 else "Low")
    rows = []
    for _, row in df.iterrows():
        rows.append((
            str(row.get("session_id", "")),
            str(row.get("driver_id", "")),
            str(row.get("vehicle_type", "")),
            str(row.get("timestamp", "")),
            float(row.get("predicted_risk", 0)),
            risk_label_map(float(row.get("predicted_risk", 0))),
            float(row.get("incident_probability", 0)),
            int(row.get("predicted_incident", 0)),
            float(row.get("fatigue_score", 0)),
            float(row.get("avg_speed_kmh", 0)),
            str(row.get("weather", "")),
            str(row.get("time_of_day", "")),
            str(row.get("road_type", ""))
        ))

    conn.executemany("""
        INSERT INTO predictions
        (session_id, driver_id, vehicle_type, timestamp, predicted_risk,
         risk_label, incident_probability, predicted_incident, fatigue_score,
         avg_speed_kmh, weather, time_of_day, road_type)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()
    print(f"  Seeded {len(rows)} prediction rows")


def get_dashboard_stats():
    conn = get_db()
    c = conn.cursor()

    stats = {}

    # KPIs
    c.execute("SELECT COUNT(*) as total, AVG(predicted_risk) as avg_risk FROM predictions")
    row = c.fetchone()
    stats["total_sessions"] = row["total"]
    stats["avg_risk"] = round(row["avg_risk"] or 0, 4)

    c.execute("SELECT COUNT(*) as cnt FROM predictions WHERE risk_label='High'")
    stats["high_risk_count"] = c.fetchone()["cnt"]

    c.execute("SELECT COUNT(*) as cnt FROM predictions WHERE predicted_incident=1")
    stats["incident_count"] = c.fetchone()["cnt"]

    stats["incident_rate"] = round(stats["incident_count"] / max(stats["total_sessions"], 1) * 100, 2)

    # Risk distribution
    c.execute("SELECT risk_label, COUNT(*) as cnt FROM predictions GROUP BY risk_label")
    stats["risk_distribution"] = {r["risk_label"]: r["cnt"] for r in c.fetchall()}

    # Vehicle type breakdown
    c.execute("SELECT vehicle_type, AVG(predicted_risk) as avg_risk, COUNT(*) as cnt FROM predictions GROUP BY vehicle_type")
    stats["vehicle_breakdown"] = [{"vehicle": r["vehicle_type"], "avg_risk": round(r["avg_risk"], 4), "count": r["cnt"]} for r in c.fetchall()]

    # Weather impact
    c.execute("SELECT weather, AVG(predicted_risk) as avg_risk, COUNT(*) as cnt FROM predictions GROUP BY weather")
    stats["weather_impact"] = [{"weather": r["weather"], "avg_risk": round(r["avg_risk"], 4), "count": r["cnt"]} for r in c.fetchall()]

    # Time of day impact
    c.execute("SELECT time_of_day, AVG(predicted_risk) as avg_risk FROM predictions GROUP BY time_of_day")
    stats["time_impact"] = [{"time": r["time_of_day"], "avg_risk": round(r["avg_risk"], 4)} for r in c.fetchall()]

    # Road type impact
    c.execute("SELECT road_type, AVG(predicted_risk) as avg_risk, COUNT(*) as cnt FROM predictions GROUP BY road_type")
    stats["road_impact"] = [{"road": r["road_type"], "avg_risk": round(r["avg_risk"], 4), "count": r["cnt"]} for r in c.fetchall()]

    # Speed vs risk (binned)
    c.execute("""
        SELECT
          CASE WHEN avg_speed_kmh < 30 THEN '<30'
               WHEN avg_speed_kmh < 60 THEN '30-60'
               WHEN avg_speed_kmh < 90 THEN '60-90'
               ELSE '90+' END as speed_bin,
          AVG(predicted_risk) as avg_risk, COUNT(*) as cnt
        FROM predictions GROUP BY speed_bin
    """)
    stats["speed_risk"] = [{"bin": r["speed_bin"], "avg_risk": round(r["avg_risk"], 4), "count": r["cnt"]} for r in c.fetchall()]

    # Top risky drivers
    c.execute("""
        SELECT driver_id, AVG(predicted_risk) as avg_risk, COUNT(*) as sessions
        FROM predictions GROUP BY driver_id
        ORDER BY avg_risk DESC LIMIT 10
    """)
    stats["top_risky_drivers"] = [{"driver": r["driver_id"], "avg_risk": round(r["avg_risk"], 4), "sessions": r["sessions"]} for r in c.fetchall()]

    # Recent live predictions
    c.execute("SELECT * FROM live_predictions ORDER BY created_at DESC LIMIT 20")
    stats["recent_predictions"] = [dict(r) for r in c.fetchall()]

    conn.close()
    return stats


def save_live_prediction(input_data, risk, label, prob, shap_features, route_rec):
    conn = get_db()
    conn.execute("""
        INSERT INTO live_predictions
        (input_data, predicted_risk, risk_label, incident_probability, shap_top_features, route_recommendation)
        VALUES (?,?,?,?,?,?)
    """, (json.dumps(input_data), risk, label, prob,
          json.dumps(shap_features), json.dumps(route_rec)))
    conn.commit()
    conn.close()
