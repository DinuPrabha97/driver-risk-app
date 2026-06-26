"""
ML Model Training: XGBoost + Neural Network + SHAP Explainability
Trains models, saves artifacts, computes SHAP values
"""
import numpy as np
import pandas as pd
import pickle, os, json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, roc_auc_score,
                              mean_squared_error, r2_score, confusion_matrix)
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "driver_risk_dataset.csv")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "avg_speed_kmh", "max_speed_kmh", "harsh_braking_events",
    "harsh_acceleration_events", "sharp_turn_events", "speeding_duration_pct",
    "driver_age", "experience_years", "fatigue_score", "phone_usage_events",
    "seatbelt_compliance", "trip_distance_km", "trip_duration_min",
    "passenger_count", "traffic_density", "vehicle_age_years",
    "maintenance_score", "tire_condition", "road_quality_score",
    "intersection_count", "night_driving_pct",
    "weather_enc", "time_enc", "road_enc", "vehicle_enc"
]

def train_models():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].copy()
    y_reg = df["risk_score"].values
    y_clf = df["incident_occurred"].values

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    # --- Scaler ---
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    pickle.dump(scaler, open(f"{MODEL_DIR}/scaler.pkl", "wb"))

    # ── 1. XGBoost Risk Score Regressor ──────────────────────────────
    print("\nTraining XGBoost Regressor...")
    xgb_reg = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metric="rmse", early_stopping_rounds=20, verbosity=0
    )
    xgb_reg.fit(X_train, yr_train,
                eval_set=[(X_test, yr_test)], verbose=False)

    yr_pred = xgb_reg.predict(X_test)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2 = r2_score(yr_test, yr_pred)
    print(f"  XGBoost Regressor → RMSE: {rmse:.4f}, R²: {r2:.4f}")
    pickle.dump(xgb_reg, open(f"{MODEL_DIR}/xgb_regressor.pkl", "wb"))

    # ── 2. XGBoost Classifier ────────────────────────────────────────
    print("Training XGBoost Classifier...")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        use_label_encoder=False, eval_metric="logloss",
        early_stopping_rounds=20, verbosity=0,
        scale_pos_weight=(yc_train == 0).sum() / (yc_train == 1).sum()
    )
    xgb_clf.fit(X_train, yc_train,
                eval_set=[(X_test, yc_test)], verbose=False)

    yc_pred = xgb_clf.predict(X_test)
    yc_prob = xgb_clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(yc_test, yc_prob)
    print(f"  XGBoost Classifier → AUC: {auc:.4f}")
    print(classification_report(yc_test, yc_pred, zero_division=0))
    pickle.dump(xgb_clf, open(f"{MODEL_DIR}/xgb_classifier.pkl", "wb"))

    # ── 3. Neural Network (MLP) Regressor ────────────────────────────
    print("Training Neural Network Regressor...")
    nn_reg = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32), activation="relu",
        solver="adam", max_iter=500, random_state=42,
        early_stopping=True, validation_fraction=0.1, alpha=0.001
    )
    nn_reg.fit(X_train_sc, yr_train)
    nn_pred = nn_reg.predict(X_test_sc)
    nn_rmse = np.sqrt(mean_squared_error(yr_test, nn_pred))
    nn_r2 = r2_score(yr_test, nn_pred)
    print(f"  Neural Network → RMSE: {nn_rmse:.4f}, R²: {nn_r2:.4f}")
    pickle.dump(nn_reg, open(f"{MODEL_DIR}/nn_regressor.pkl", "wb"))

    # ── 4. SHAP Explainability ────────────────────────────────────────
    print("\nComputing SHAP values...")
    explainer = shap.TreeExplainer(xgb_reg)
    shap_sample = X_test.iloc[:200]
    shap_values = explainer.shap_values(shap_sample)

    # Save mean absolute SHAP values per feature
    shap_importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_shap": np.abs(shap_values).mean(axis=0)
    }).sort_values("mean_shap", ascending=False)
    shap_importance.to_csv(f"{MODEL_DIR}/shap_importance.csv", index=False)

    # Save sample SHAP values for waterfall chart (first 50 rows)
    shap_df = pd.DataFrame(shap_values[:50], columns=FEATURES)
    shap_df.to_csv(f"{MODEL_DIR}/shap_values_sample.csv", index=False)

    # Save base value
    base_val = float(explainer.expected_value)

    # ── 5. Feature Importance (XGBoost built-in) ──────────────────────
    fi = pd.DataFrame({
        "feature": FEATURES,
        "importance": xgb_reg.feature_importances_
    }).sort_values("importance", ascending=False)
    fi.to_csv(f"{MODEL_DIR}/feature_importance.csv", index=False)

    # ── 6. Monte Carlo Simulation ─────────────────────────────────────
    print("\nRunning Monte Carlo Risk Simulation...")
    mc_results = monte_carlo_simulation(xgb_reg, X_test.iloc[:100])
    pd.DataFrame(mc_results).to_csv(f"{MODEL_DIR}/mc_simulation.csv", index=False)

    # ── 7. Save test predictions for dashboard ─────────────────────────
    test_df = df.iloc[X_test.index].copy()
    test_df["predicted_risk"] = yr_pred
    test_df["predicted_incident"] = yc_pred
    test_df["incident_probability"] = yc_prob
    test_df["nn_predicted_risk"] = nn_pred
    test_df.to_csv(f"{MODEL_DIR}/test_predictions.csv", index=False)

    # ── 8. Metrics summary ───────────────────────────────────────────
    metrics = {
        "xgb_regressor": {"rmse": round(rmse, 4), "r2": round(r2, 4)},
        "xgb_classifier": {"auc": round(auc, 4)},
        "nn_regressor": {"rmse": round(nn_rmse, 4), "r2": round(nn_r2, 4)},
        "shap_base_value": round(base_val, 4),
        "n_train": len(X_train), "n_test": len(X_test),
        "features": FEATURES
    }
    json.dump(metrics, open(f"{MODEL_DIR}/metrics.json", "w"), indent=2)
    print("\n✅ All models trained and saved!")
    print(json.dumps(metrics, indent=2))
    return metrics


def monte_carlo_simulation(model, X_sample, n_simulations=1000):
    """Run Monte Carlo simulation by perturbing input features"""
    results = []
    base_preds = model.predict(X_sample)

    for sim in range(n_simulations):
        # Perturb features with Gaussian noise
        X_perturbed = X_sample.copy()
        for col in ["avg_speed_kmh", "fatigue_score", "traffic_density"]:
            if col in X_perturbed.columns:
                X_perturbed[col] = np.clip(
                    X_perturbed[col] * np.random.normal(1, 0.1, len(X_perturbed)),
                    0, 1 if col != "avg_speed_kmh" else 160
                )
        preds = model.predict(X_perturbed)
        results.append({
            "simulation": sim,
            "mean_risk": float(np.mean(preds)),
            "std_risk": float(np.std(preds)),
            "p5_risk": float(np.percentile(preds, 5)),
            "p95_risk": float(np.percentile(preds, 95)),
            "high_risk_pct": float((preds > 0.6).mean() * 100)
        })
    return results


if __name__ == "__main__":
    train_models()
