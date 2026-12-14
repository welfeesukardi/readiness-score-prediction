"""Page 4: Interactive What-If Readiness Predictor with Arsenal & Barcelona Player Samples."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.charts import PLOTLY_CONFIG, get_palette, style_plotly
from utils.data import format_player_club_name, get_player_club_map
from utils.models import (
    build_feature_dataset,
    classify_readiness_zone,
    get_trained_models,
    predict_from_inputs,
)

st.caption(
    "Simulasikan riwayat wellness dan beban latihan pemain hingga hari sebelumnya (≤ t-1) "
    "atau pilih Sample Pemain (Arsenal & Barcelona) untuk melihat prediksi langsung dari ketiga model."
)

pal = get_palette()
models_bundle = get_trained_models()
model_df, all_features, _, _ = build_feature_dataset()
club_map = get_player_club_map()

PRESETS = {
    "Kondisi Optimal": {
        "readiness_roll7_mean": 8.6,
        "readiness_lag1": 9.0,
        "readiness_roll7_std": 0.45,
        "fatigue_lag1": 4.0,
        "fatigue_roll7_mean": 3.9,
        "sleep_duration_lag1": 8.5,
        "sleep_duration_roll7_mean": 8.4,
        "sleep_quality_lag1": 4.0,
        "sleep_quality_roll7_mean": 4.0,
        "soreness_lag1": 4.0,
        "soreness_roll7_mean": 3.8,
        "stress_lag1": 4.0,
        "stress_roll7_mean": 4.0,
        "mood_lag1": 4.0,
        "mood_roll7_mean": 4.0,
        "daily_load_lag1": 240.0,
        "daily_load_lag2": 280.0,
        "daily_load_roll7_mean": 250.0,
        "acwr_lag1": 1.02,
        "acwr_roll7_mean": 1.00,
        "atl_lag1": 260.0,
        "ctl28_lag1": 255.0,
        "monotony_lag1": 1.10,
        "strain_lag1": 1950.0,
        "weekly_load_lag1": 1750.0,
    },
    "Latihan Normal": {
        "readiness_roll7_mean": 6.8,
        "readiness_lag1": 7.0,
        "readiness_roll7_std": 0.75,
        "fatigue_lag1": 3.0,
        "fatigue_roll7_mean": 3.0,
        "sleep_duration_lag1": 8.0,
        "sleep_duration_roll7_mean": 8.0,
        "sleep_quality_lag1": 3.0,
        "sleep_quality_roll7_mean": 3.2,
        "soreness_lag1": 3.0,
        "soreness_roll7_mean": 2.9,
        "stress_lag1": 3.0,
        "stress_roll7_mean": 3.1,
        "mood_lag1": 3.0,
        "mood_roll7_mean": 3.3,
        "daily_load_lag1": 360.0,
        "daily_load_lag2": 320.0,
        "daily_load_roll7_mean": 290.0,
        "acwr_lag1": 1.15,
        "acwr_roll7_mean": 1.05,
        "atl_lag1": 320.0,
        "ctl28_lag1": 280.0,
        "monotony_lag1": 1.25,
        "strain_lag1": 2600.0,
        "weekly_load_lag1": 2050.0,
    },
    "Indikasi Kelelahan": {
        "readiness_roll7_mean": 3.8,
        "readiness_lag1": 3.0,
        "readiness_roll7_std": 1.25,
        "fatigue_lag1": 2.0,
        "fatigue_roll7_mean": 2.1,
        "sleep_duration_lag1": 6.0,
        "sleep_duration_roll7_mean": 6.5,
        "sleep_quality_lag1": 2.0,
        "sleep_quality_roll7_mean": 2.2,
        "soreness_lag1": 2.0,
        "soreness_roll7_mean": 2.1,
        "stress_lag1": 2.0,
        "stress_roll7_mean": 2.2,
        "mood_lag1": 2.0,
        "mood_roll7_mean": 2.4,
        "daily_load_lag1": 920.0,
        "daily_load_lag2": 760.0,
        "daily_load_roll7_mean": 540.0,
        "acwr_lag1": 1.65,
        "acwr_roll7_mean": 1.45,
        "atl_lag1": 580.0,
        "ctl28_lag1": 350.0,
        "monotony_lag1": 2.10,
        "strain_lag1": 7800.0,
        "weekly_load_lag1": 3780.0,
    },
}

# Latest Testing Set observation per unique player, mapped to Arsenal & Barcelona names
test_latest = (
    model_df[model_df["date"] >= "2021-09-12"]
    .sort_values("date")
    .groupby("player_id", as_index=False)
    .tail(1)
    .copy()
)
test_latest["display_name"] = test_latest["player_id"].map(format_player_club_name)
test_latest["club"] = test_latest["player_id"].map(lambda pid: club_map.get(pid, ("", ""))[1])
test_latest = test_latest.sort_values(["club", "display_name"]).reset_index(drop=True)

with st.container(border=True):
    s_col1, s_col2 = st.columns([1.4, 1], vertical_alignment="bottom")
    with s_col1:
        preset_choice = (
            st.segmented_control(
                "Skenario input",
                options=list(PRESETS.keys()) + ["Sample Pemain"],
                default="Latihan Normal",
                key="sim_preset_choice",
            )
            or "Latihan Normal"
        )

    actual_ground_truth: float | None = None
    selected_player_label: str | None = None
    if preset_choice == "Sample Pemain":
        sample_labels = [
            f"{row['display_name']} · {row['date'].strftime('%Y-%m-%d')} (aktual {row['readiness']:.0f})"
            for _, row in test_latest.iterrows()
        ]
        with s_col2:
            sample_idx = st.selectbox(
                "Pilih Sample Pemain (Arsenal & Barcelona)",
                options=list(range(len(sample_labels))),
                format_func=lambda i: sample_labels[i],
                index=0,
                key="sim_real_sample_idx",
            )
        sample_row = test_latest.iloc[sample_idx]
        p = {col: float(sample_row[col]) for col in all_features}
        actual_ground_truth = float(sample_row["readiness"])
        selected_player_label = str(sample_row["display_name"])
        widget_suffix = f"sample_{sample_idx}"
    else:
        p = PRESETS[preset_choice]
        widget_suffix = preset_choice
        with s_col2:
            st.caption(
                "Atur parameter wellness dan training load di bawah untuk melihat prediksi skor readiness secara langsung."
            )

# --- Two-Column Simulator Layout ---
input_col, output_col = st.columns([1.08, 1.0], gap="large")

with input_col:
    with st.container(border=True):
        st.subheader("1. Riwayat wellness & readiness (≤ t-1)", icon=":material/favorite:")
        w1, w2 = st.columns(2)
        with w1:
            readiness_roll7_mean = st.slider(
                "Rata-rata readiness 7 hari (#1)",
                1.0,
                10.0,
                float(np.clip(p["readiness_roll7_mean"], 1.0, 10.0)),
                0.1,
                key=f"sim_r7_{widget_suffix}",
            )
            readiness_lag1 = st.slider(
                "Readiness kemarin / t-1 (#2)",
                1.0,
                10.0,
                float(np.clip(p["readiness_lag1"], 1.0, 10.0)),
                0.5,
                key=f"sim_r1_{widget_suffix}",
            )
            readiness_roll7_std = st.slider(
                "Volatilitas readiness 7 hari (Std)",
                0.0,
                3.0,
                float(np.clip(p["readiness_roll7_std"], 0.0, 3.0)),
                0.05,
                key=f"sim_rstd_{widget_suffix}",
            )
            fatigue_roll7_mean = st.slider(
                "Rata-rata fatigue 7 hari (1–5)",
                1.0,
                5.0,
                float(np.clip(p["fatigue_roll7_mean"], 1.0, 5.0)),
                0.1,
                key=f"sim_fat_{widget_suffix}",
            )
        with w2:
            sleep_duration_roll7_mean = st.slider(
                "Rata-rata durasi tidur 7 hari (jam)",
                4.0,
                11.0,
                float(np.clip(p["sleep_duration_roll7_mean"], 4.0, 11.0)),
                0.25,
                key=f"sim_sldur_{widget_suffix}",
            )
            sleep_quality_roll7_mean = st.slider(
                "Rata-rata kualitas tidur 7 hari (1–5)",
                1.0,
                5.0,
                float(np.clip(p["sleep_quality_roll7_mean"], 1.0, 5.0)),
                0.1,
                key=f"sim_slq_{widget_suffix}",
            )
            soreness_roll7_mean = st.slider(
                "Rata-rata soreness 7 hari (1–5)",
                1.0,
                5.0,
                float(np.clip(p["soreness_roll7_mean"], 1.0, 5.0)),
                0.1,
                key=f"sim_sor_{widget_suffix}",
            )
            stress_roll7_mean = st.slider(
                "Rata-rata stress 7 hari (1–5)",
                1.0,
                5.0,
                float(np.clip(p["stress_roll7_mean"], 1.0, 5.0)),
                0.1,
                key=f"sim_str_{widget_suffix}",
            )

    with st.container(border=True):
        st.subheader("2. Riwayat training load (≤ t-1)", icon=":material/fitness_center:")
        t1, t2 = st.columns(2)
        with t1:
            daily_load_lag1 = st.slider(
                "Daily load kemarin / t-1 (AU) — #3",
                0.0,
                1500.0,
                float(np.clip(p["daily_load_lag1"], 0.0, 1500.0)),
                20.0,
                key=f"sim_dl1_{widget_suffix}",
            )
            daily_load_lag2 = st.slider(
                "Daily load 2 hari lalu / t-2 (AU)",
                0.0,
                1500.0,
                float(np.clip(p["daily_load_lag2"], 0.0, 1500.0)),
                20.0,
                key=f"sim_dl2_{widget_suffix}",
            )
            acwr_lag1 = st.slider(
                "ACWR kemarin (t-1)",
                0.0,
                2.5,
                float(np.clip(p["acwr_lag1"], 0.0, 2.5)),
                0.05,
                key=f"sim_acwr_{widget_suffix}",
            )
        with t2:
            atl_lag1 = st.slider(
                "ATL / beban akut (t-1)",
                0.0,
                800.0,
                float(np.clip(p["atl_lag1"], 0.0, 800.0)),
                10.0,
                key=f"sim_atl_{widget_suffix}",
            )
            ctl28_lag1 = st.slider(
                "CTL28 / beban kronis 28 hari (t-1)",
                0.0,
                650.0,
                float(np.clip(p["ctl28_lag1"], 0.0, 650.0)),
                10.0,
                key=f"sim_ctl_{widget_suffix}",
            )
            monotony_lag1 = st.slider(
                "Monotony (t-1)",
                0.0,
                3.5,
                float(np.clip(p["monotony_lag1"], 0.0, 3.5)),
                0.05,
                key=f"sim_mono_{widget_suffix}",
            )

# Assemble live input vector
user_inputs = dict(p)
user_inputs.update(
    {
        "readiness_roll7_mean": readiness_roll7_mean,
        "readiness_lag1": readiness_lag1,
        "readiness_roll7_std": readiness_roll7_std,
        "fatigue_lag1": fatigue_roll7_mean,
        "fatigue_roll7_mean": fatigue_roll7_mean,
        "sleep_duration_lag1": sleep_duration_roll7_mean,
        "sleep_duration_roll7_mean": sleep_duration_roll7_mean,
        "sleep_quality_lag1": sleep_quality_roll7_mean,
        "sleep_quality_roll7_mean": sleep_quality_roll7_mean,
        "soreness_lag1": soreness_roll7_mean,
        "soreness_roll7_mean": soreness_roll7_mean,
        "stress_lag1": stress_roll7_mean,
        "stress_roll7_mean": stress_roll7_mean,
        "daily_load_lag1": daily_load_lag1,
        "daily_load_lag2": daily_load_lag2,
        "daily_load_roll7_mean": (daily_load_lag1 + daily_load_lag2 + p["daily_load_roll7_mean"]) / 3.0,
        "acwr_lag1": acwr_lag1,
        "acwr_roll7_mean": acwr_lag1,
        "atl_lag1": atl_lag1,
        "ctl28_lag1": ctl28_lag1,
        "monotony_lag1": monotony_lag1,
        "monotony_roll7_mean": monotony_lag1,
    }
)

preds, _ = predict_from_inputs(models_bundle, user_inputs)
rf_score = preds["Random Forest"]
zone = classify_readiness_zone(rf_score)
zone_color_themed = {
    "error": str(pal["low"]),
    "warning": str(pal["mid"]),
    "success": str(pal["high"]),
}[zone.severity]

with output_col:
    with st.container(border=True):
        st.subheader("Prediksi skor readiness (hari t)", icon=":material/speed:")
        if selected_player_label is not None and actual_ground_truth is not None:
            club_badge = ":red-badge[Arsenal]" if "(Arsenal)" in selected_player_label else ":blue-badge[Barcelona]"
            st.markdown(
                f"{club_badge} **{selected_player_label.split(' (')[0]}** · "
                f"Readiness aktual: **{actual_ground_truth:.1f} / 10** "
                f"(selisih RF: `{rf_score - actual_ground_truth:+.2f}`)"
            )

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=rf_score,
                number={"suffix": " / 10", "valueformat": ".2f", "font": {"size": 36}},
                delta={
                    "reference": readiness_lag1,
                    "valueformat": "+.2f",
                    "suffix": " vs t-1",
                    "increasing": {"color": str(pal["high"])},
                    "decreasing": {"color": str(pal["low"])},
                },
                title={"text": f"Random Forest · Zona {zone.short_label}", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [1, 10], "tickwidth": 1, "dtick": 1},
                    "bar": {"color": zone_color_themed, "thickness": 0.28},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [1, 5], "color": "rgba(224, 90, 90, 0.14)"},
                        {"range": [5, 8], "color": "rgba(245, 166, 35, 0.14)"},
                        {"range": [8, 10], "color": "rgba(34, 197, 139, 0.14)"},
                    ],
                    "threshold": {
                        "line": {"color": str(pal["text"]), "width": 2.5},
                        "thickness": 0.72,
                        "value": actual_ground_truth if actual_ground_truth is not None else rf_score,
                    },
                },
            )
        )
        style_plotly(fig_gauge, height=270, margin=dict(l=22, r=22, t=42, b=10), show_legend=False)
        st.plotly_chart(
            fig_gauge,
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CONFIG,
            alt=f"Gauge prediksi skor readiness Random Forest sebesar {rf_score:.2f} pada zona {zone.short_label}",
        )

        if zone.severity == "error":
            st.error(zone.recommendation, title=f"Zona {zone.label}", icon=":material/warning:")
        elif zone.severity == "warning":
            st.warning(zone.recommendation, title=f"Zona {zone.label}", icon=":material/info:")
        else:
            st.success(zone.recommendation, title=f"Zona {zone.label}", icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader("Konsensus 3 algoritma (41 fitur)", icon=":material/compare:")
        c_rf, c_dt, c_knn = st.columns(3)
        c_rf.metric("Random Forest", f"{preds['Random Forest']:.2f}", "Utama", border=True)
        c_dt.metric(
            "Decision Tree",
            f"{preds['Decision Tree']:.2f}",
            f"{preds['Decision Tree'] - rf_score:+.2f} vs RF",
            border=True,
        )
        c_knn.metric(
            "KNN (k=21)",
            f"{preds['KNN']:.2f}",
            f"{preds['KNN'] - rf_score:+.2f} vs RF",
            border=True,
        )

        st.markdown("**Fitur turunan otomatis (anti-leakage)**")
        d1, d2 = st.columns(2)
        d1.metric(
            "Perubahan beban harian (t-1 − t-2)",
            f"{daily_load_lag1 - daily_load_lag2:+.0f} AU",
            border=True,
        )
        d2.metric(
            "Selisih beban akut − kronis (ATL − CTL28)",
            f"{atl_lag1 - ctl28_lag1:+.0f} AU",
            border=True,
        )
