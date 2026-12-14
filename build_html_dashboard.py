"""Build a standalone, interactive HTML dashboard for SoccerMon Readiness Prediction.

Reads all processed datasets and evaluation tables from `outputs/`, trains lightweight
browser-compatible ML models (exact Decision Tree, compact Random Forest, subsampled KNN)
for the live What-If Simulator, and emits a single self-contained `dashboard.html`.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
PROCESSED_DIR = OUTPUT_DIR / "processed"
TEMPLATE_PATH = PROJECT_DIR / "dashboard_template.html"
OUT_HTML = PROJECT_DIR / "dashboard.html"

WELLNESS_PREDICTORS = [
    "fatigue",
    "mood",
    "sleep_duration",
    "sleep_quality",
    "soreness",
    "stress",
]
TARGET_COL = "readiness"
TRAINING_LOAD_COLS = [
    "acwr",
    "atl",
    "ctl28",
    "ctl42",
    "daily_load",
    "monotony",
    "strain",
    "weekly_load",
]
ALL_VARS = ["readiness"] + WELLNESS_PREDICTORS + TRAINING_LOAD_COLS

VARIABLE_LABELS = {
    "readiness": "Readiness (1–10)",
    "fatigue": "Fatigue (1–5)",
    "mood": "Mood (1–5)",
    "sleep_duration": "Sleep Duration (jam)",
    "sleep_quality": "Sleep Quality (1–5)",
    "soreness": "Soreness (1–5)",
    "stress": "Stress (1–5)",
    "acwr": "ACWR",
    "atl": "ATL (Acute Load)",
    "ctl28": "CTL28 (Chronic 28d)",
    "ctl42": "CTL42 (Chronic 42d)",
    "daily_load": "Daily Load (AU)",
    "monotony": "Monotony",
    "strain": "Strain",
    "weekly_load": "Weekly Load (AU)",
}


def format_player_short(player_id: str) -> str:
    parts = player_id.split("-")
    return f"{parts[0]} · {parts[1][:6]}" if len(parts) >= 2 else player_id


def export_tree(tree) -> list:
    """Export a fitted sklearn DecisionTreeRegressor tree_ into compact flat arrays.

    Format: [feature_idx_list, threshold_list, left_list, right_list, value_list]
    """
    t = tree.tree_
    return [
        [int(x) for x in t.feature],
        [round(float(x), 4) for x in t.threshold],
        [int(x) for x in t.children_left],
        [int(x) for x in t.children_right],
        [round(float(v[0][0]), 3) for v in t.value],
    ]


def build_feature_dataset(merged_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    fe_df = merged_df.sort_values(["player_id", "date"]).copy()
    g = fe_df.groupby("player_id", group_keys=False)

    tl_features: list[str] = []
    for col in TRAINING_LOAD_COLS:
        fe_df[f"{col}_lag1"] = g[col].shift(1)
        fe_df[f"{col}_lag2"] = g[col].shift(2)
        fe_df[f"{col}_roll7_mean"] = g[col].transform(
            lambda s: s.shift(1).rolling(7, min_periods=1).mean()
        )
        tl_features.extend([f"{col}_lag1", f"{col}_lag2", f"{col}_roll7_mean"])

    fe_df["daily_load_diff1"] = fe_df["daily_load_lag1"] - fe_df["daily_load_lag2"]
    fe_df["atl_minus_ctl28_lag1"] = fe_df["atl_lag1"] - fe_df["ctl28_lag1"]
    tl_features.extend(["daily_load_diff1", "atl_minus_ctl28_lag1"])

    wellness_base: list[str] = []
    for col in WELLNESS_PREDICTORS:
        fe_df[f"{col}_lag1"] = g[col].shift(1)
        fe_df[f"{col}_roll7_mean"] = g[col].transform(
            lambda s: s.shift(1).rolling(7, min_periods=1).mean()
        )
        wellness_base.extend([f"{col}_lag1", f"{col}_roll7_mean"])

    fe_df["readiness_lag1"] = g[TARGET_COL].shift(1)
    fe_df["readiness_roll7_mean"] = g[TARGET_COL].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    fe_df["readiness_roll7_std"] = (
        g[TARGET_COL]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=2).std())
        .fillna(0.0)
    )

    wellness_features = wellness_base + [
        "readiness_lag1",
        "readiness_roll7_mean",
        "readiness_roll7_std",
    ]
    all_features = tl_features + wellness_features

    model_df = fe_df.dropna(subset=[TARGET_COL] + all_features).copy()
    model_df = model_df.sort_values(["date", "player_id"]).reset_index(drop=True)
    return model_df, all_features


def build_payload() -> dict:
    merged_df = pd.read_csv(PROCESSED_DIR / "soccermon_merged_long.csv", parse_dates=["date"])
    merged_df["team"] = merged_df["player_id"].str.split("-").str[0]

    ablation_df = pd.read_csv(TABLE_DIR / "ablation_evaluation_results.csv")
    tuning_df = pd.read_csv(TABLE_DIR / "hyperparameter_tuning_results.csv")
    imp_df = pd.read_csv(TABLE_DIR / "feature_importance.csv")
    preds_df = pd.read_csv(TABLE_DIR / "test_predictions.csv", parse_dates=["date"])
    preds_df["team"] = preds_df["player_id"].str.split("-").str[0]
    preds_df["player_short"] = preds_df["player_id"].map(format_player_short)
    desc_df = pd.read_csv(TABLE_DIR / "descriptive_statistics.csv").rename(
        columns={"Unnamed: 0": "Variabel"}
    )
    outliers_df = pd.read_csv(TABLE_DIR / "iqr_outlier_summary.csv")
    missing_df = pd.read_csv(TABLE_DIR / "missing_and_zero_summary.csv")
    splits_df = pd.read_csv(TABLE_DIR / "chronological_split_summary.csv")
    zones_df = pd.read_csv(TABLE_DIR / "readiness_interpretation_summary.csv")

    # 1. KPIs
    rf_row = ablation_df[
        (ablation_df["Algoritma"] == "Random Forest")
        & (ablation_df["Skenario"] == "Seluruh Fitur (TL + Wellness)")
    ].iloc[0]
    naive_row = ablation_df[ablation_df["Algoritma"] == "Baseline (Naive Lag-1)"].iloc[0]

    rf_within_mask = np.abs(preds_df["readiness"] - preds_df["pred_random_forest"]) <= 1.0
    monthly_readiness = (
        merged_df.dropna(subset=["readiness"])
        .set_index("date")["readiness"]
        .resample("ME")
        .mean()
        .round(2)
    )

    kpis = {
        "rf_r2": round(float(rf_row["R2"]), 4),
        "rf_rmse": round(float(rf_row["RMSE"]), 4),
        "rf_mae": round(float(rf_row["MAE"]), 4),
        "delta_r2_naive": round(float(rf_row["R2"] - naive_row["R2"]), 4),
        "delta_rmse_naive": round(float(rf_row["RMSE"] - naive_row["RMSE"]), 4),
        "within_1_pct": round(float(rf_within_mask.mean() * 100), 2),
        "within_1_count": int(rf_within_mask.sum()),
        "total_test": int(len(preds_df)),
        "global_mean_readiness": round(float(merged_df["readiness"].mean()), 2),
        "monthly_dates": [d.strftime("%Y-%m") for d in monthly_readiness.index],
        "monthly_values": [float(v) for v in monthly_readiness.values],
    }

    # 2. Readiness distribution by team (1..10)
    ready_clean = merged_df.dropna(subset=["readiness"])
    readiness_dist = {"scores": list(range(1, 11)), "TeamA": [], "TeamB": []}
    for sc in range(1, 11):
        sub = ready_clean[ready_clean["readiness"] == sc]
        readiness_dist["TeamA"].append(int((sub["team"] == "TeamA").sum()))
        readiness_dist["TeamB"].append(int((sub["team"] == "TeamB").sum()))

    # 3. Variable histograms & boxplot stats by team
    var_distributions = {}
    for col in ALL_VARS:
        s_all = merged_df[col].dropna()
        vmin, vmax = float(s_all.min()), float(s_all.max())
        edges = np.linspace(vmin, vmax, 29) if vmax > vmin else np.array([vmin, vmin + 1.0])
        centers = ((edges[:-1] + edges[1:]) / 2.0).round(3).tolist()
        entry = {
            "label": VARIABLE_LABELS[col],
            "centers": centers,
            "width": round(float(edges[1] - edges[0]), 4),
            "teams": {},
        }
        for team in ["TeamA", "TeamB"]:
            s_t = merged_df.loc[merged_df["team"] == team, col].dropna()
            counts, _ = np.histogram(s_t, bins=edges)
            q = np.quantile(s_t, [0.0, 0.25, 0.5, 0.75, 1.0]) if len(s_t) else [0] * 5
            entry["teams"][team] = {
                "counts": [int(c) for c in counts],
                "q": [round(float(x), 3) for x in q],
                "mean": round(float(s_t.mean()), 3) if len(s_t) else 0.0,
                "n": int(len(s_t)),
            }
        var_distributions[col] = entry

    # 4. Spearman correlation matrix
    corr_matrix = merged_df[ALL_VARS].corr(method="spearman").round(2)
    correlation = {
        "vars": ALL_VARS,
        "z": corr_matrix.values.tolist(),
    }

    # 5. Daily trend
    daily_trend = (
        merged_df.dropna(subset=["readiness"])
        .groupby("date", as_index=False)["readiness"]
        .mean()
    )
    daily_trend["roll14"] = daily_trend["readiness"].rolling(14, min_periods=3).mean()
    temporal = {
        "dates": daily_trend["date"].dt.strftime("%Y-%m-%d").tolist(),
        "daily": [round(float(x), 3) for x in daily_trend["readiness"]],
        "roll14": [
            None if pd.isna(x) else round(float(x), 3) for x in daily_trend["roll14"]
        ],
    }

    # 6. Compact test predictions for Tab 2 & Tab 3
    predictions_compact = {
        "dates": preds_df["date"].dt.strftime("%Y-%m-%d").tolist(),
        "player_id": preds_df["player_id"].tolist(),
        "player_short": preds_df["player_short"].tolist(),
        "team": preds_df["team"].tolist(),
        "actual": [round(float(x), 2) for x in preds_df["readiness"]],
        "rf": [round(float(x), 3) for x in preds_df["pred_random_forest"]],
        "dt": [round(float(x), 3) for x in preds_df["pred_decision_tree"]],
        "knn": [round(float(x), 3) for x in preds_df["pred_knn"]],
    }

    # 7. Train lightweight models for live browser Simulator
    model_df, all_features = build_feature_dataset(merged_df)
    sorted_dates = model_df["date"].sort_values().reset_index(drop=True)
    val_end_date = sorted_dates.iloc[int(len(sorted_dates) * 0.85)]
    train_val_df = model_df[model_df["date"] <= val_end_date].copy()
    test_df = model_df[model_df["date"] > val_end_date].copy()

    X_tv = train_val_df[all_features]
    y_tv = train_val_df[TARGET_COL]
    X_test = test_df[all_features]
    y_test = test_df[TARGET_COL]

    # Exact Decision Tree (27 nodes)
    dt_model = DecisionTreeRegressor(
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=30,
        ccp_alpha=0.005,
        random_state=42,
    )
    dt_model.fit(X_tv, y_tv)

    # Compact Random Forest (25 trees, max_depth=10, min_samples_leaf=16) for crisp browser speed
    rf_compact = RandomForestRegressor(
        n_estimators=25,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=16,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    rf_compact.fit(X_tv, y_tv)
    rf_pred_test = rf_compact.predict(X_test)
    print(
        f"Compact RF (25 trees) Test R2={r2_score(y_test, rf_pred_test):.4f}, "
        f"RMSE={root_mean_squared_error(y_test, rf_pred_test):.4f}, "
        f"total nodes={sum(e.tree_.node_count for e in rf_compact.estimators_)}"
    )

    # Subsampled standardized KNN (900 representative rows across all 41 features,
    # keeping only the 24 active simulator feature indices for fast browser distance)
    scaler = StandardScaler()
    X_tv_scaled = scaler.fit_transform(X_tv)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_tv_scaled), size=900, replace=False)

    sim_active_names = [
        "readiness_roll7_mean",
        "readiness_lag1",
        "readiness_roll7_std",
        "fatigue_lag1",
        "fatigue_roll7_mean",
        "sleep_duration_lag1",
        "sleep_duration_roll7_mean",
        "sleep_quality_lag1",
        "sleep_quality_roll7_mean",
        "soreness_lag1",
        "soreness_roll7_mean",
        "stress_lag1",
        "stress_roll7_mean",
        "mood_lag1",
        "mood_roll7_mean",
        "daily_load_lag1",
        "daily_load_lag2",
        "daily_load_roll7_mean",
        "daily_load_diff1",
        "acwr_lag1",
        "acwr_roll7_mean",
        "atl_lag1",
        "ctl28_lag1",
        "atl_minus_ctl28_lag1",
        "monotony_lag1",
        "monotony_roll7_mean",
        "strain_lag1",
        "weekly_load_lag1",
    ]
    active_idx = [all_features.index(f) for f in sim_active_names]

    simulator_models = {
        "features": all_features,
        "medians": [round(float(X_tv[f].median()), 4) for f in all_features],
        "dt": export_tree(dt_model),
        "rf": [export_tree(est) for est in rf_compact.estimators_],
        "knn": {
            "k": 15,
            "active_idx": active_idx,
            "mean": [round(float(scaler.mean_[i]), 4) for i in active_idx],
            "scale": [round(float(scaler.scale_[i]), 4) for i in active_idx],
            "X": [
                [round(float(val), 2) for val in row]
                for row in X_tv_scaled[sample_idx][:, active_idx]
            ],
            "y": [round(float(v), 1) for v in y_tv.iloc[sample_idx].values],
        },
    }

    return {
        "kpis": kpis,
        "readiness_dist": readiness_dist,
        "var_distributions": var_distributions,
        "correlation": correlation,
        "temporal": temporal,
        "tables": {
            "descriptive": desc_df.round(3).to_dict(orient="records"),
            "splits": splits_df.to_dict(orient="records"),
            "missing": missing_df.to_dict(orient="records"),
            "outliers": outliers_df.to_dict(orient="records"),
            "ablation": ablation_df.to_dict(orient="records"),
            "tuning": tuning_df.to_dict(orient="records"),
            "importance": imp_df.to_dict(orient="records"),
            "zones": zones_df.to_dict(orient="records"),
        },
        "predictions": predictions_compact,
        "models": simulator_models,
    }


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    print(f"Serialized payload size: {len(payload_json) / 1024:.1f} KB")

    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Template not found: {TEMPLATE_PATH}")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__DASHBOARD_DATA__", payload_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
