"""
Synthetic Dataset Generator for Explainable Driver Risk Prediction
Generates realistic driver telemetry, behavioral, and environmental data
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import sqlite3

np.random.seed(42)

N = 5000  # number of driver sessions

def generate_dataset():
    driver_ids = [f"DRV{str(i).zfill(4)}" for i in range(1, 301)]
    vehicle_types = ["Taxi", "Tuk-Tuk", "Van", "Bike", "Car"]
    weather_conditions = ["Clear", "Rainy", "Foggy", "Stormy", "Cloudy"]
    time_of_day = ["Morning", "Afternoon", "Evening", "Night"]
    road_types = ["Highway", "Urban", "Rural", "Mountain"]

    # Base timestamps
    base_date = datetime(2024, 1, 1)
    timestamps = [base_date + timedelta(hours=np.random.randint(0, 8760)) for _ in range(N)]

    # Core features
    data = {
        "session_id": [f"SES{str(i).zfill(5)}" for i in range(N)],
        "driver_id": np.random.choice(driver_ids, N),
        "vehicle_type": np.random.choice(vehicle_types, N, p=[0.35, 0.25, 0.15, 0.15, 0.10]),
        "timestamp": timestamps,
        "time_of_day": np.random.choice(time_of_day, N, p=[0.25, 0.30, 0.25, 0.20]),
        "weather": np.random.choice(weather_conditions, N, p=[0.50, 0.25, 0.10, 0.05, 0.10]),
        "road_type": np.random.choice(road_types, N, p=[0.30, 0.40, 0.20, 0.10]),

        # Speed & Acceleration
        "avg_speed_kmh": np.clip(np.random.normal(45, 20, N), 5, 130),
        "max_speed_kmh": np.clip(np.random.normal(75, 25, N), 10, 160),
        "harsh_braking_events": np.random.poisson(2, N),
        "harsh_acceleration_events": np.random.poisson(1.5, N),
        "sharp_turn_events": np.random.poisson(1.8, N),
        "speeding_duration_pct": np.clip(np.random.beta(1.5, 8, N), 0, 1),

        # Driver behavior
        "driver_age": np.clip(np.random.normal(38, 10, N), 18, 70).astype(int),
        "experience_years": np.clip(np.random.exponential(6, N), 0, 40),
        "fatigue_score": np.clip(np.random.beta(2, 5, N), 0, 1),
        "phone_usage_events": np.random.poisson(0.8, N),
        "seatbelt_compliance": np.random.choice([0, 1], N, p=[0.12, 0.88]),

        # Trip features
        "trip_distance_km": np.clip(np.random.exponential(18, N), 1, 150),
        "trip_duration_min": np.clip(np.random.normal(35, 20, N), 5, 240),
        "passenger_count": np.random.randint(0, 5, N),
        "traffic_density": np.clip(np.random.beta(2, 3, N), 0, 1),

        # Vehicle condition
        "vehicle_age_years": np.clip(np.random.exponential(4, N), 0, 20),
        "maintenance_score": np.clip(np.random.normal(0.7, 0.2, N), 0, 1),
        "tire_condition": np.clip(np.random.normal(0.75, 0.15, N), 0, 1),

        # Route features
        "road_quality_score": np.clip(np.random.normal(0.65, 0.2, N), 0, 1),
        "intersection_count": np.random.poisson(8, N),
        "school_zone_crossings": np.random.poisson(0.5, N),
        "night_driving_pct": np.clip(np.random.beta(1.5, 5, N), 0, 1),
    }

    df = pd.DataFrame(data)

    # Engineer a composite risk score (ground truth)
    risk = (
        0.20 * (df["avg_speed_kmh"] / 130) +
        0.15 * (df["harsh_braking_events"] / 10).clip(0, 1) +
        0.10 * df["fatigue_score"] +
        0.10 * (df["phone_usage_events"] / 5).clip(0, 1) +
        0.08 * (1 - df["seatbelt_compliance"]) +
        0.08 * df["speeding_duration_pct"] +
        0.07 * (df["vehicle_age_years"] / 20) +
        0.06 * (1 - df["maintenance_score"]) +
        0.05 * (1 - df["tire_condition"]) +
        0.05 * (1 - df["road_quality_score"]) +
        0.04 * df["traffic_density"] +
        0.02 * (df["night_driving_pct"]) +
        # Weather penalty
        df["weather"].map({"Clear": 0, "Cloudy": 0.02, "Rainy": 0.08, "Foggy": 0.12, "Stormy": 0.20}) +
        # Time of day penalty
        df["time_of_day"].map({"Morning": 0.02, "Afternoon": 0, "Evening": 0.04, "Night": 0.10})
    )

    # Add noise
    risk = risk + np.random.normal(0, 0.05, N)
    risk = np.clip(risk, 0, 1)

    df["risk_score"] = risk
    df["risk_label"] = pd.cut(risk, bins=[0, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"])
    df["incident_occurred"] = (risk > 0.55).astype(int)

    # Encode categoricals for ML
    df["weather_enc"] = df["weather"].map({"Clear": 0, "Cloudy": 1, "Rainy": 2, "Foggy": 3, "Stormy": 4})
    df["time_enc"] = df["time_of_day"].map({"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3})
    df["road_enc"] = df["road_type"].map({"Highway": 0, "Urban": 1, "Rural": 2, "Mountain": 3})
    df["vehicle_enc"] = df["vehicle_type"].map({"Taxi": 0, "Tuk-Tuk": 1, "Van": 2, "Bike": 3, "Car": 4})

    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "driver_risk_dataset.csv"), index=False)
    print(f"Dataset generated: {len(df)} rows, {len(df.columns)} columns")
    print(f"Risk distribution:\n{df['risk_label'].value_counts()}")
    return df

if __name__ == "__main__":
    generate_dataset()
