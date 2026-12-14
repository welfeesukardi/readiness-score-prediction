"""Exact feature engineering and tuned model training for live readiness simulation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils.data import (
    TARGET_COL,
    TRAINING_LOAD_COLS,
    WELLNESS_PREDICTORS,
    load_merged_data,
)

RANDOM_STATE = 77


@dataclass(frozen=True)
class ReadinessZone:
    label: str
    short_label: str
    color: str
    severity: str
    recommendation: str


def classify_readiness_zone(score: float) -> ReadinessZone:
    """Map a predicted readiness score (1-10) to its practical coaching zone."""
    if score < 5.0:
        return ReadinessZone(
            label="Rendah (< 5.0)",
            short_label="Rendah",
            color="#C53B3B",
            severity="error",
            recommendation=(
                "Indikasi kelelahan tinggi. Kurangi volume/intensitas sesi, "
                "prioritaskan pemulihan aktif, tidur, dan evaluasi fisioterapis."
            ),
        )
    if score < 8.0:
        return ReadinessZone(
            label="Sedang (5.0 – 7.9)",
            short_label="Sedang",
            color="#D97706",
            severity="warning",
            recommendation=(
                "Kondisi normal dan stabil. Pemain siap menjalani latihan rutin "
                "sesuai periodisasi dengan pemantauan beban harian."
            ),
        )
    return ReadinessZone(
        label="Tinggi (≥ 8.0)",
        short_label="Tinggi",
        color="#0F7A5A",
        severity="success",
        recommendation=(
            "Kondisi fisik dan subjektif optimal. Pemain siap untuk sesi latihan "
            "intensitas tinggi, beban puncak, atau pertandingan kompetitif."
        ),
    )


@st.cache_data(show_spinner=False)
def build_feature_dataset() -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Reproduce the exact anti-leakage 41-feature dataset from the main notebook."""
    merged_df = load_merged_data()
    fe_df = merged_df.sort_values(["player_id", "date"]).copy()
    g = fe_df.groupby("player_id", sort=False)

    base_cols = TRAINING_LOAD_COLS + WELLNESS_PREDICTORS + [TARGET_COL]
    lag1 = g[base_cols].shift(1)
    lag2 = g[TRAINING_LOAD_COLS].shift(2)
    roll7_mean = lag1.groupby(fe_df["player_id"], sort=False).rolling(7, min_periods=1).mean().droplevel(0)
    roll7_std = (
        lag1[TARGET_COL]
        .groupby(fe_df["player_id"], sort=False)
        .rolling(7, min_periods=2)
        .std()
        .droplevel(0)
        .fillna(0.0)
    )

    tl_features = [f"{c}_{s}" for c in TRAINING_LOAD_COLS for s in ("lag1", "lag2", "roll7_mean")] + [
        "daily_load_diff1",
        "atl_minus_ctl28_lag1",
    ]
    wellness_features = [f"{c}_{s}" for c in WELLNESS_PREDICTORS for s in ("lag1", "roll7_mean")] + [
        "readiness_lag1",
        "readiness_roll7_mean",
        "readiness_roll7_std",
    ]
    all_features = tl_features + wellness_features

    feat_dict = {
        **{f"{c}_lag1": lag1[c] for c in base_cols},
        **{f"{c}_lag2": lag2[c] for c in TRAINING_LOAD_COLS},
        **{f"{c}_roll7_mean": roll7_mean[c] for c in base_cols},
        "daily_load_diff1": lag1["daily_load"] - lag2["daily_load"],
        "atl_minus_ctl28_lag1": lag1["atl"] - lag1["ctl28"],
        "readiness_roll7_std": roll7_std,
    }
    fe_df = pd.concat([fe_df, pd.DataFrame(feat_dict, index=fe_df.index)], axis=1)

    model_df = fe_df.dropna(subset=[TARGET_COL] + all_features).copy()
    model_df = model_df.sort_values(["date", "player_id"]).reset_index(drop=True)
    return model_df, all_features, tl_features, wellness_features


@st.cache_resource(show_spinner="Melatih model final (RF, DT, KNN) untuk simulator...")
def get_trained_models() -> dict[str, object]:
    """Train the three best-tuned full-feature models on Train+Val (chronological 85%)."""
    model_df, all_features, _, _ = build_feature_dataset()
    sorted_dates = model_df["date"].sort_values().reset_index(drop=True)
    val_end_date = sorted_dates.iloc[int(len(sorted_dates) * 0.85)]

    train_val_df = model_df[model_df["date"] <= val_end_date].copy()
    X_tv = train_val_df[all_features]
    y_tv = train_val_df[TARGET_COL]

    rf_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=8,
        min_samples_split=20,
        min_samples_leaf=10,
        max_features=0.7,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    dt_model = DecisionTreeRegressor(
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=30,
        ccp_alpha=0.005,
        random_state=RANDOM_STATE,
    )
    knn_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=31,
                    metric="euclidean",
                    weights="distance",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    rf_model.fit(X_tv, y_tv)
    dt_model.fit(X_tv, y_tv)
    knn_model.fit(X_tv, y_tv)

    feature_medians = X_tv.median().to_dict()
    return {
        "Random Forest": rf_model,
        "Decision Tree": dt_model,
        "KNN": knn_model,
        "features": all_features,
        "medians": feature_medians,
    }


def predict_from_inputs(
    models_bundle: dict[str, object],
    user_inputs: dict[str, float],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Assemble the 41-feature vector from user inputs + medians and predict with all 3 models."""
    all_features: list[str] = models_bundle["features"]  # type: ignore[assignment]
    medians: dict[str, float] = models_bundle["medians"]  # type: ignore[assignment]

    row = dict(medians)
    row.update(user_inputs)

    # Keep derived features strictly consistent with base lag inputs
    row["daily_load_diff1"] = row["daily_load_lag1"] - row["daily_load_lag2"]
    row["atl_minus_ctl28_lag1"] = row["atl_lag1"] - row["ctl28_lag1"]

    X_input = pd.DataFrame([row], columns=all_features)
    preds = {
        name: float(np.clip(models_bundle[name].predict(X_input)[0], 1.0, 10.0))  # type: ignore[union-attr]
        for name in ["Random Forest", "Decision Tree", "KNN"]
    }
    return preds, X_input
