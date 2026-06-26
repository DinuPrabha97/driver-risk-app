#!/usr/bin/env python3
"""
Startup script — run this once to generate data + train models,
then run `python app.py` or gunicorn for the web server.
"""
import os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 55)
print("  Explainable Driver Risk Prediction — Setup")
print("=" * 55)

# Step 1: Generate dataset
dataset_path = os.path.join(DATA_DIR, "driver_risk_dataset.csv")
if not os.path.exists(dataset_path):
    print("\n[1/2] Generating synthetic dataset...")
    import generate_dataset
    generate_dataset.generate_dataset()
else:
    print(f"\n[1/2] Dataset found: {dataset_path}")

# Step 2: Train models
metrics_path = os.path.join(MODEL_DIR, "metrics.json")
if not os.path.exists(metrics_path):
    print("\n[2/2] Training ML models (XGBoost + NN + SHAP)...")
    print("      This may take 1-3 minutes...")
    import train_models
    train_models.train_models()
else:
    print(f"\n[2/2] Models found: {MODEL_DIR}")

print("\n" + "=" * 55)
print("  ✅ Setup complete!")
print("  Run: python app.py")
print("  Or:  gunicorn app:app --bind 0.0.0.0:5000")
print("=" * 55)
