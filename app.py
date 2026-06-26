"""
Explainable Driver Risk Prediction & Route Optimization
Flask Web Application — Main Entry Point
"""
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pickle, json, os, sys
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Ensure utils is importable
sys.path.insert(0, os.path.dirname(__file__))
from utils.db import init_db, get_dashboard_stats, save_live_prediction
from utils.route_optimizer import get_route_options

app = Flask(__name__)
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

# ── Load Models ────────────────────────────────────────────────────────
print("Loading models...")
xgb_reg = pickle.load(open(os.path.join(MODEL_DIR, "xgb_regressor.pkl"), "rb"))
xgb_clf = pickle.load(open(os.path.join(MODEL_DIR, "xgb_classifier.pkl"), "rb"))
nn_reg  = pickle.load(open(os.path.join(MODEL_DIR, "nn_regressor.pkl"), "rb"))
scaler  = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb"))
metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))

shap_importance    = pd.read_csv(os.path.join(MODEL_DIR, "shap_importance.csv")).to_dict(orient="records")
feature_importance = pd.read_csv(os.path.join(MODEL_DIR, "feature_importance.csv")).to_dict(orient="records")
mc_simulation      = pd.read_csv(os.path.join(MODEL_DIR, "mc_simulation.csv")).to_dict(orient="records")

FEATURES = metrics["features"]
print("✅ Models loaded")

# ── Init DB ────────────────────────────────────────────────────────────
init_db()


# ── Routes ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": True})


@app.route("/api/dashboard")
def api_dashboard():
    stats = get_dashboard_stats()
    stats["model_metrics"]      = metrics
    stats["shap_importance"]    = shap_importance[:15]
    stats["feature_importance"] = feature_importance[:15]
    stats["mc_simulation"]      = mc_simulation[:200]
    return jsonify(stats)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    try:
        feature_map = {
            "avg_speed_kmh":              float(data.get("avg_speed_kmh", 50)),
            "max_speed_kmh":              float(data.get("max_speed_kmh", 80)),
            "harsh_braking_events":       float(data.get("harsh_braking_events", 2)),
            "harsh_acceleration_events":  float(data.get("harsh_acceleration_events", 1)),
            "sharp_turn_events":          float(data.get("sharp_turn_events", 1)),
            "speeding_duration_pct":      float(data.get("speeding_duration_pct", 0.1)),
            "driver_age":                 float(data.get("driver_age", 35)),
            "experience_years":           float(data.get("experience_years", 5)),
            "fatigue_score":              float(data.get("fatigue_score", 0.3)),
            "phone_usage_events":         float(data.get("phone_usage_events", 0)),
            "seatbelt_compliance":        float(data.get("seatbelt_compliance", 1)),
            "trip_distance_km":           float(data.get("trip_distance_km", 15)),
            "trip_duration_min":          float(data.get("trip_duration_min", 30)),
            "passenger_count":            float(data.get("passenger_count", 2)),
            "traffic_density":            float(data.get("traffic_density", 0.5)),
            "vehicle_age_years":          float(data.get("vehicle_age_years", 3)),
            "maintenance_score":          float(data.get("maintenance_score", 0.8)),
            "tire_condition":             float(data.get("tire_condition", 0.8)),
            "road_quality_score":         float(data.get("road_quality_score", 0.7)),
            "intersection_count":         float(data.get("intersection_count", 8)),
            "night_driving_pct":          float(data.get("night_driving_pct", 0.0)),
            "weather_enc":  {"Clear":0,"Cloudy":1,"Rainy":2,"Foggy":3,"Stormy":4}.get(data.get("weather","Clear"),0),
            "time_enc":     {"Morning":0,"Afternoon":1,"Evening":2,"Night":3}.get(data.get("time_of_day","Morning"),0),
            "road_enc":     {"Highway":0,"Urban":1,"Rural":2,"Mountain":3}.get(data.get("road_type","Urban"),1),
            "vehicle_enc":  {"Taxi":0,"Tuk-Tuk":1,"Van":2,"Bike":3,"Car":4}.get(data.get("vehicle_type","Taxi"),0),
        }

        X    = pd.DataFrame([feature_map])[FEATURES]
        X_sc = scaler.transform(X)

        risk_score    = float(xgb_reg.predict(X)[0])
        incident_prob = float(xgb_clf.predict_proba(X)[0][1])
        nn_risk       = float(nn_reg.predict(X_sc)[0])

        risk_label = "High" if risk_score > 0.60 else ("Medium" if risk_score > 0.35 else "Low")

        import shap
        explainer = shap.TreeExplainer(xgb_reg)
        sv        = explainer.shap_values(X)[0]
        shap_top  = sorted(
            [{"feature": FEATURES[i], "shap_value": round(float(sv[i]), 4),
              "feature_value": round(float(X.iloc[0, i]), 3)}
             for i in range(len(FEATURES))],
            key=lambda x: abs(x["shap_value"]), reverse=True
        )[:8]

        route = get_route_options(
            weather=data.get("weather", "Clear"),
            time_of_day=data.get("time_of_day", "Morning"),
            traffic=feature_map["traffic_density"]
        )

        recommendations = generate_recommendations(feature_map, risk_score, shap_top)

        result = {
            "risk_score":          round(risk_score, 4),
            "risk_label":          risk_label,
            "incident_probability": round(incident_prob * 100, 2),
            "nn_risk_score":       round(max(0, min(1, nn_risk)), 4),
            "shap_explanation":    shap_top,
            "route_optimization":  route,
            "recommendations":     recommendations,
            "model_agreement":     abs(risk_score - max(0, min(1, nn_risk))) < 0.15
        }

        save_live_prediction(
            input_data=data,
            risk=round(risk_score, 4),
            label=risk_label,
            prob=round(incident_prob * 100, 2),
            shap_features=shap_top[:3],
            route_rec={"safest": route["safest_route"]["path"]}
        )

        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/route", methods=["POST"])
def api_route():
    data   = request.get_json()
    result = get_route_options(
        start=data.get("start", "A"),
        end=data.get("end", "J"),
        weather=data.get("weather", "Clear"),
        time_of_day=data.get("time_of_day", "Morning"),
        traffic=float(data.get("traffic", 0.5))
    )
    return jsonify(result)


@app.route("/api/live_predictions")
def api_live_predictions():
    from utils.db import get_db
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM live_predictions ORDER BY created_at DESC LIMIT 50"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/export/csv")
def api_export_csv():
    """Export all predictions as CSV"""
    from utils.db import get_db
    import io
    conn = get_db()
    rows = conn.execute("SELECT * FROM predictions ORDER BY created_at DESC").fetchall()
    conn.close()
    df  = pd.DataFrame([dict(r) for r in rows])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    from flask import Response
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=driver_risk_export.csv"}
    )


def generate_recommendations(features, risk_score, shap_top):
    recs         = []
    top_features = [s["feature"] for s in shap_top[:3] if s["shap_value"] > 0]

    if "fatigue_score" in top_features and features["fatigue_score"] > 0.6:
        recs.append("⚠️ High fatigue detected — recommend mandatory rest break before next trip.")
    if "avg_speed_kmh" in top_features and features["avg_speed_kmh"] > 80:
        recs.append("🚗 Speed exceeds safe threshold — enforce speed limit compliance.")
    if "phone_usage_events" in top_features and features["phone_usage_events"] > 1:
        recs.append("📱 Distracted driving detected — enforce hands-free policy.")
    if features["seatbelt_compliance"] == 0:
        recs.append("🔒 Seatbelt not worn — critical safety violation.")
    if features["maintenance_score"] < 0.5:
        recs.append("🔧 Vehicle maintenance overdue — schedule immediate service.")
    if features["weather_enc"] >= 3:
        recs.append("🌧️ Adverse weather detected — reduce speed, increase following distance.")
    if risk_score > 0.7:
        recs.append("🔴 CRITICAL: Driver risk extremely high — consider trip reassignment.")
    elif risk_score > 0.5:
        recs.append("🟡 Elevated risk — supervisory monitoring recommended.")
    else:
        recs.append("✅ Risk within acceptable range — proceed with standard monitoring.")

    return recs


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
