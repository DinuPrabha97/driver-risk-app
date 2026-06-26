# 🚗 Explainable Driver Risk Prediction & Route Optimization

> **Hybrid ML Project** | XGBoost · Neural Network · SHAP · Monte Carlo Simulation · Route Optimization · Flask Dashboard

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![Flask](https://img.shields.io/badge/Flask-3.0-green)](https://flask.palletsprojects.com)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)](https://shap.readthedocs.io)

---

## 🎯 Project Overview

A production-ready ML system that:
- **Predicts driver risk scores** using XGBoost (regressor + classifier) and a Neural Network
- **Explains predictions** using SHAP (SHapley Additive exPlanations) per-prediction
- **Optimizes routes** using Dijkstra's algorithm weighted by dynamic risk
- **Simulates uncertainty** via Monte Carlo (1,000 runs)
- **Presents everything** in a rich dark/light dashboard with 13+ interactive charts and persistent SQLite storage

**Designed for:** AI/ML Engineer portfolios, LinkedIn showcases, GitHub projects.

---

## 🧠 ML Architecture

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Risk Regressor** | XGBoost (300 trees) | Predict 0–1 continuous risk score |
| **Incident Classifier** | XGBoost + class weights | Binary incident prediction (AUC=0.97) |
| **Deep Learning** | MLP Neural Network (128→64→32) | Parallel risk estimation |
| **Explainability** | SHAP TreeExplainer | Per-prediction feature attribution |
| **Simulation** | Monte Carlo (1,000 runs) | Risk distribution under uncertainty |
| **Route Optimization** | Dijkstra's Algorithm | Safest & fastest path finding |
| **Dashboard** | Flask + Chart.js | 13+ interactive charts |

**Model Performance:**
- XGBoost Regressor: RMSE=0.053, R²=0.73
- XGBoost Classifier: AUC=0.970
- Neural Network: RMSE=0.076, R²=0.45

---

## 📊 Dashboard Features

| Feature | Details |
|---------|---------|
| **Tabs** | Overview, Predict, Explainability, Simulation, Routes, Drivers, Models, History |
| **Charts** | Donut, Bar (vertical/horizontal), Radar, Line, Polar Area, Gauge, Histogram |
| **KPIs** | Total sessions, avg risk, high-risk count, incident rate, safe sessions, AUC |
| **Live Clock** | Real-time clock in the top bar |
| **Dark/Light Mode** | Toggle persisted in localStorage |
| **Auto-Refresh** | Dashboard refreshes every 60 seconds |
| **Persistent DB** | SQLite — no data loss on refresh |
| **Export** | Download all predictions as CSV |
| **Responsive** | Works on mobile (collapsed sidebar) |

---

## 🚀 Local Setup

```bash
# 1. Clone / navigate to project
git clone <your-repo-url>
cd driver_risk_app

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. One-time setup: generate data + train models (~2 min)
python setup.py

# 5. Run the server
python app.py
# → Open: http://localhost:5000
```

---

## ☁️ Deploy to Render.com (Free, Accessible Worldwide)

Render.com provides a **persistent disk** — your SQLite data survives across deployments.

### Steps:

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/driver-risk-app.git
   git push -u origin main
   ```

2. **Create Render Web Service**
   - Go to [render.com](https://render.com) → **New** → **Web Service**
   - Connect your GitHub repo

3. **Configure on Render:**
   | Setting | Value |
   |---------|-------|
   | **Runtime** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt && python setup.py` |
   | **Start Command** | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 180` |
   | **Instance Type** | Free (or Starter for persistent disk) |

4. **Add Persistent Disk** (Render Starter plan — $7/mo)
   - Disk name: `data`
   - Mount path: `/home/claude/driver_risk_app/data`
   - Size: 1 GB

5. **Deploy** — accessible from any machine worldwide at `https://your-app.onrender.com`

> **Free tier note:** On Render Free, the instance sleeps after 15 min of inactivity.
> The SQLite file is on ephemeral storage — data resets on redeploy.
> Upgrade to Starter + persistent disk for true data persistence across machines.

---

## 🚂 Deploy to Railway.app (Simplest, Persistent Filesystem)

Railway provides a persistent filesystem — SQLite works perfectly out of the box.

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```

Railway auto-detects Python, uses the `Procfile` for the start command, and persists your data directory between deployments.

---

## 🐳 Docker Deployment (Any Server)

```dockerfile
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python setup.py
EXPOSE 5000
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "180"]
```

```bash
docker build -t driver-risk-app .
docker run -p 5000:5000 -v $(pwd)/data:/app/data driver-risk-app
```

The `-v` volume mount ensures your SQLite database persists between container restarts.

---

## 📁 Project Structure

```
driver_risk_app/
├── app.py                      # Flask web server + API endpoints
├── generate_dataset.py         # Synthetic dataset generator (5,000 sessions)
├── train_models.py             # XGBoost + NN + SHAP training pipeline
├── setup.py                    # One-click setup script
├── requirements.txt
├── Procfile                    # For Render / Railway
├── render.yaml                 # Render.com deployment config
├── .env.example                # Environment variable template
├── .gitignore
├── data/
│   ├── driver_risk_dataset.csv # Generated training data
│   └── dashboard.db            # SQLite persistent storage
├── models/
│   ├── xgb_regressor.pkl       # XGBoost risk score model
│   ├── xgb_classifier.pkl      # XGBoost incident classifier
│   ├── nn_regressor.pkl        # Neural network model
│   ├── scaler.pkl              # Feature scaler
│   ├── shap_importance.csv     # SHAP feature importance
│   ├── feature_importance.csv  # XGBoost built-in importance
│   ├── mc_simulation.csv       # Monte Carlo results
│   ├── test_predictions.csv    # Test set predictions (seeds DB)
│   └── metrics.json            # Model performance metrics
├── templates/
│   └── index.html              # Full dashboard (dark/light, 13+ charts)
└── utils/
    ├── __init__.py
    ├── db.py                   # SQLite persistence layer
    └── route_optimizer.py      # Dijkstra route optimization
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Dashboard UI |
| `GET` | `/health` | Health check |
| `GET` | `/api/dashboard` | All dashboard data (KPIs, charts) |
| `POST` | `/api/predict` | Predict risk for a driver session |
| `POST` | `/api/route` | Optimize routes with current conditions |
| `GET` | `/api/live_predictions` | Last 50 predictions from DB |
| `GET` | `/api/export/csv` | Download all predictions as CSV |

### Example Predict Request

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vehicle_type": "Taxi",
    "weather": "Rainy",
    "time_of_day": "Night",
    "driver_age": 28,
    "fatigue_score": 0.7,
    "avg_speed_kmh": 95,
    "phone_usage_events": 3
  }'
```

### Example Response

```json
{
  "risk_score": 0.7231,
  "risk_label": "High",
  "incident_probability": 82.4,
  "nn_risk_score": 0.6987,
  "model_agreement": true,
  "shap_explanation": [
    {"feature": "fatigue_score", "shap_value": 0.142, "feature_value": 0.7},
    {"feature": "avg_speed_kmh", "shap_value": 0.098, "feature_value": 95.0}
  ],
  "recommendations": [
    "⚠️ High fatigue detected — recommend mandatory rest break.",
    "🚗 Speed exceeds safe threshold — enforce speed limit compliance.",
    "🔴 CRITICAL: Driver risk extremely high — consider trip reassignment."
  ],
  "route_optimization": { ... }
}
```

---

## 🔬 Dataset Features (25 ML Features)

| Category | Features |
|----------|---------|
| **Speed / Dynamics** | avg_speed_kmh, max_speed_kmh, harsh_braking_events, harsh_acceleration_events, sharp_turn_events, speeding_duration_pct |
| **Driver** | driver_age, experience_years, fatigue_score, phone_usage_events, seatbelt_compliance |
| **Vehicle** | vehicle_type, vehicle_age_years, maintenance_score, tire_condition |
| **Environment** | weather, time_of_day, road_type, traffic_density, road_quality_score |
| **Trip** | trip_distance_km, trip_duration_min, passenger_count, intersection_count, night_driving_pct |

---

## 💼 LinkedIn Description

> Built a production-ready full-stack ML platform for explainable driver risk prediction, combining XGBoost (AUC=0.97), Neural Networks (MLP 128→64→32), and SHAP explainability for per-prediction feature attribution. Features Monte Carlo simulation (1,000 runs) for uncertainty quantification, Dijkstra-based route optimization under dynamic weather/traffic conditions, and a real-time Flask dashboard with 13 interactive Chart.js visualizations, dark/light mode, live clock, and persistent SQLite storage. Deployed on Render.com with worldwide access. Tech: Python · XGBoost · Scikit-learn · SHAP · Flask · SQLite · Chart.js
