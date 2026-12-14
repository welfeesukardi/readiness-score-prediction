"""Page 2: Model Comparison, Ablation Study, Residuals & Feature Importance."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from utils.charts import PLOTLY_CONFIG, get_palette, style_plotly
from utils.data import load_all_tables

st.caption(
    "Evaluasi studi ablasi pada Testing Set terbaru (Sep–Des 2021), tabel hasil tuning, "
    "diagnostik residual, serta analisis kontribusi 41 fitur."
)

pal = get_palette()
tables = load_all_tables()
ablation_df = tables["ablation"]
tuning_df = tables["tuning"]
imp_df = tables["importance"]
preds_df = tables["predictions"]

# --- Summary Highlight Strip ---
with st.grid(3, gap="medium"):
    st.metric(
        "Model terbaik (Testing Set)",
        "Random Forest",
        "R² 0.6165 · RMSE 1.0521 (41 fitur)",
        border=True,
        height="stretch",
    )
    st.metric(
        "Peningkatan studi ablasi",
        "+0.0297 R²",
        "TL + Wellness vs Wellness saja",
        border=True,
        height="stretch",
    )
    st.metric(
        "Keunggulan vs Baseline Naive",
        "−0.2339 RMSE",
        "1.0521 vs 1.2860 (Naive Lag-1)",
        delta_color="inverse",
        border=True,
        height="stretch",
    )

# --- Section 1: Ablation Study Comparison ---
with st.container(border=True):
    hdr_left, hdr_right = st.columns([2, 1], vertical_alignment="bottom")
    with hdr_left:
        st.subheader("Perbandingan algoritma & studi ablasi", icon=":material/bar_chart:")
        st.caption(
            "Menggabungkan riwayat training load dan indikator wellness menghasilkan performa terbaik pada seluruh algoritma."
        )
    with hdr_right:
        metric_choice = (
            st.segmented_control(
                "Metrik evaluasi",
                options=["R2", "RMSE", "MAE"],
                default="R2",
                key="models_metric_choice",
            )
            or "R2"
        )

    model_ablation = ablation_df[ablation_df["Skenario"] != "Baseline"].copy()
    baseline_mean = ablation_df[ablation_df["Algoritma"] == "Baseline (Mean)"].iloc[0]
    baseline_naive = ablation_df[ablation_df["Algoritma"] == "Baseline (Naive Lag-1)"].iloc[0]

    metric_label = {
        "R2": "R² (lebih tinggi lebih baik)",
        "RMSE": "RMSE (lebih rendah lebih baik)",
        "MAE": "MAE (lebih rendah lebih baik)",
    }[metric_choice]

    fig_ab = px.bar(
        model_ablation,
        x="Skenario",
        y=metric_choice,
        color="Algoritma",
        barmode="group",
        text=model_ablation[metric_choice].map(lambda v: f"{v:.4f}"),
        color_discrete_map={
            "Random Forest": str(pal["rf"]),
            "Decision Tree": str(pal["dt"]),
            "KNN": str(pal["knn"]),
        },
        labels={metric_choice: metric_label, "Skenario": ""},
    )
    fig_ab.update_traces(textposition="outside", marker_line_width=0)
    fig_ab.add_hline(
        y=float(baseline_naive[metric_choice]),
        line_dash="dash",
        line_color=str(pal["low"]),
        line_width=1.6,
        annotation_text=f"Baseline Naive Lag-1 ({baseline_naive[metric_choice]:.4f})",
        annotation_position="top right",
    )
    fig_ab.add_hline(
        y=float(baseline_mean[metric_choice]),
        line_dash="dot",
        line_color=str(pal["ref_line"]),
        line_width=1.4,
        annotation_text=f"Baseline Mean ({baseline_mean[metric_choice]:.4f})",
        annotation_position="bottom right",
    )
    if metric_choice == "R2":
        fig_ab.update_yaxes(range=[-0.12, 0.74])
    style_plotly(fig_ab, height=380)
    st.plotly_chart(
        fig_ab,
        width="stretch",
        theme="streamlit",
        config=PLOTLY_CONFIG,
        alt=f"Perbandingan performa {metric_choice} Random Forest, Decision Tree, dan KNN lintas skenario ablasi",
    )

    st.dataframe(
        ablation_df.sort_values("RMSE"),
        hide_index=True,
        width="stretch",
        column_config={
            "Jumlah Fitur": st.column_config.NumberColumn("Fitur", format="%d"),
            "MAE": st.column_config.NumberColumn(format="%.4f"),
            "RMSE": st.column_config.NumberColumn(format="%.4f"),
            "R2": st.column_config.NumberColumn("R²", format="%.4f"),
        },
        alt="Tabel lengkap hasil evaluasi studi ablasi pada testing set",
    )

    with st.expander("Tabel konfigurasi hyperparameter terbaik (RandomizedSearchCV)", icon=":material/tune:", expanded=False):
        st.dataframe(
            tuning_df,
            hide_index=True,
            width="stretch",
            alt="Tabel lengkap hasil hyperparameter tuning dan parameter terbaik",
        )

# --- Section 2: Residual Diagnostics & Feature Importance ---
diag_col, imp_col = st.columns(2)

with diag_col:
    with st.container(border=True):
        st.subheader("Diagnostik prediksi & residual", icon=":material/analytics:")
        algo_diag = (
            st.segmented_control(
                "Algoritma",
                options=["Random Forest", "Decision Tree", "KNN"],
                default="Random Forest",
                key="models_diag_algo",
            )
            or "Random Forest"
        )
        pred_col_map = {
            "Random Forest": ("pred_random_forest", str(pal["rf"])),
            "Decision Tree": ("pred_decision_tree", str(pal["dt"])),
            "KNN": ("pred_knn", str(pal["knn"])),
        }
        p_col, p_color = pred_col_map[algo_diag]

        y_true = preds_df["readiness"].to_numpy()
        y_pred = preds_df[p_col].to_numpy()
        residuals = y_true - y_pred
        within_1 = float((np.abs(residuals) <= 1.0).mean() * 100)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R²", f"{r2_score(y_true, y_pred):.4f}")
        m2.metric("RMSE", f"{root_mean_squared_error(y_true, y_pred):.4f}")
        m3.metric("MAE", f"{mean_absolute_error(y_true, y_pred):.4f}")
        m4.metric("±1.0 poin", f"{within_1:.1f}%")

        rng = np.random.default_rng(42)
        jitter = rng.normal(0, 0.10, size=len(y_true))
        fig_scat = go.Figure()
        fig_scat.add_trace(
            go.Scatter(
                x=[1, 10],
                y=[2, 11],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_scat.add_trace(
            go.Scatter(
                x=[1, 10],
                y=[0, 9],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(34, 197, 139, 0.10)",
                line=dict(width=0),
                name="Toleransi ±1.0",
                hoverinfo="skip",
            )
        )
        fig_scat.add_trace(
            go.Scatter(
                x=y_true + jitter,
                y=y_pred,
                mode="markers",
                name="Observasi test",
                marker=dict(color=p_color, size=5, opacity=0.38),
                customdata=np.column_stack([y_true, residuals]),
                hovertemplate="Aktual: %{customdata[0]:.1f}<br>Prediksi: %{y:.2f}<br>Residual: %{customdata[1]:+.2f}<extra></extra>",
            )
        )
        fig_scat.add_trace(
            go.Scatter(
                x=[1, 10],
                y=[1, 10],
                mode="lines",
                name="Ideal (y = ŷ)",
                line=dict(color=str(pal["low"]), dash="dash", width=1.6),
            )
        )
        fig_scat.update_xaxes(title="Readiness aktual (jitter ringan)", range=[0.5, 10.5])
        fig_scat.update_yaxes(title="Readiness prediksi", range=[0.5, 10.5])
        style_plotly(fig_scat, height=320)
        st.plotly_chart(
            fig_scat,
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CONFIG,
            alt=f"Scatter plot actual vs predicted skor readiness untuk {algo_diag}",
        )

        fig_res = px.histogram(
            x=residuals,
            nbins=32,
            color_discrete_sequence=[p_color],
            labels={"x": "Residual (Aktual − Prediksi)", "count": "Frekuensi"},
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color=str(pal["low"]), line_width=1.4)
        fig_res.add_vline(
            x=float(np.mean(residuals)),
            line_color=str(pal["dt"]),
            line_width=1.6,
            annotation_text=f"Mean {np.mean(residuals):+.3f}",
        )
        style_plotly(fig_res, height=205, show_legend=False)
        st.plotly_chart(
            fig_res,
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CONFIG,
            alt=f"Distribusi residual prediksi untuk {algo_diag}",
        )

with imp_col:
    with st.container(border=True):
        st.subheader("Feature importance (Random Forest)", icon=":material/insights:")
        c1, c2 = st.columns([1.4, 1], vertical_alignment="bottom")
        with c1:
            imp_method = (
                st.segmented_control(
                    "Metode",
                    options=["Permutation Importance (ΔRMSE)", "MDI Importance"],
                    default="Permutation Importance (ΔRMSE)",
                    key="models_imp_method",
                )
                or "Permutation Importance (ΔRMSE)"
            )
        with c2:
            top_n = st.slider(
                "Top-N fitur",
                min_value=8,
                max_value=25,
                value=15,
                key="models_imp_topn",
            )

        top_imp = imp_df.sort_values(imp_method, ascending=False).head(top_n).iloc[::-1]

        fig_imp = px.bar(
            top_imp,
            x=imp_method,
            y="Fitur",
            color="Kelompok",
            orientation="h",
            text=top_imp[imp_method].map(lambda v: f"{v:.3f}"),
            color_discrete_map={
                "Wellness": str(pal["wellness"]),
                "Training Load": str(pal["load"]),
            },
            labels={imp_method: imp_method, "Fitur": ""},
        )
        fig_imp.update_traces(textposition="outside", marker_line_width=0)
        fig_imp.update_xaxes(range=[0, float(top_imp[imp_method].max()) * 1.18])
        style_plotly(fig_imp, height=500)
        st.plotly_chart(
            fig_imp,
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CONFIG,
            alt=f"Grafik {top_n} fitur paling berpengaruh berdasarkan {imp_method}",
        )

        st.caption(
            "Riwayat subjektif 7 hari (`readiness_roll7_mean`) dan hari sebelumnya (`readiness_lag1`) "
            "mendominasi prediksi, diikuti beban latihan akut (`daily_load_lag1`) sebagai prediktor objektif utama."
        )
