"""Page 1: Executive Summary & Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.charts import PLOTLY_CONFIG, get_palette, style_plotly
from utils.data import (
    TRAINING_LOAD_COLS,
    VARIABLE_LABELS,
    WELLNESS_PREDICTORS,
    load_all_tables,
    load_merged_data,
)

st.caption(
    "Ringkasan performa pemodelan dan eksplorasi dataset SoccerMon untuk prediksi skor readiness "
    "pemain sepak bola (skala 1–10) berdasarkan riwayat training load dan indikator wellness."
)

pal = get_palette()
tables = load_all_tables()
merged_df = load_merged_data()
preds_df = tables["predictions"]
ablation_df = tables["ablation"]

# --- KPI Row ---
rf_row = ablation_df[
    (ablation_df["Algoritma"] == "Random Forest")
    & (ablation_df["Skenario"] == "Seluruh Fitur (TL + Wellness)")
].iloc[0]
naive_row = ablation_df[ablation_df["Algoritma"] == "Baseline (Naive Lag-1)"].iloc[0]

rf_within_1 = float(
    (np.abs(preds_df["readiness"] - preds_df["pred_random_forest"]) <= 1.0).mean() * 100
)
monthly_readiness = (
    merged_df.dropna(subset=["readiness"])
    .set_index("date")["readiness"]
    .resample("ME")
    .mean()
    .round(2)
    .tolist()
)

with st.grid(4, gap="medium"):
    st.metric(
        "Test R² (Random Forest)",
        f"{rf_row['R2']:.4f}",
        f"+{rf_row['R2'] - naive_row['R2']:.4f} vs Naive Lag-1",
        border=True,
        height="stretch",
    )
    st.metric(
        "Test RMSE (Random Forest)",
        f"{rf_row['RMSE']:.4f}",
        f"{rf_row['RMSE'] - naive_row['RMSE']:.4f} vs Naive Lag-1",
        delta_color="inverse",
        border=True,
        height="stretch",
    )
    st.metric(
        "Akurasi praktis (±1.0 poin)",
        f"{rf_within_1:.2f}%",
        "1.651 dari 2.178 prediksi",
        border=True,
        height="stretch",
    )
    st.metric(
        "Rata-rata readiness global",
        f"{merged_df['readiness'].mean():.2f} / 10",
        "50 pemain · 36.550 observasi",
        border=True,
        chart_data=monthly_readiness,
        chart_type="line",
        height="stretch",
    )

# --- EDA View Selector ---
eda_view = (
    st.segmented_control(
        "Sudut eksplorasi data",
        options=[
            "Distribusi & Statistik",
            "Korelasi & Pola Temporal",
            "Kualitas Data & Audit Outlier",
        ],
        default="Distribusi & Statistik",
        key="overview_eda_view",
    )
    or "Distribusi & Statistik"
)

if eda_view == "Distribusi & Statistik":
    with st.container(border=True):
        ctrl_col1, ctrl_col2 = st.columns([1, 2], vertical_alignment="bottom")
        with ctrl_col1:
            team_filter = (
                st.segmented_control(
                    "Filter tim",
                    options=["Semua Tim", "TeamA", "TeamB"],
                    default="Semua Tim",
                    key="overview_team_filter",
                )
                or "Semua Tim"
            )
        with ctrl_col2:
            all_vars = ["readiness"] + WELLNESS_PREDICTORS + TRAINING_LOAD_COLS
            selected_var = st.selectbox(
                "Variabel untuk inspeksi sebaran",
                options=all_vars,
                format_func=lambda c: VARIABLE_LABELS.get(c, c),
                index=0,
                key="overview_selected_var",
            )

    filtered_df = (
        merged_df if team_filter == "Semua Tim" else merged_df[merged_df["team"] == team_filter]
    )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("Distribusi target readiness")
            st.caption("Mayoritas skor terkonsentrasi pada rentang 6–8 (skewness −0.69), median 7.0.")
            ready_clean = filtered_df.dropna(subset=["readiness"])
            counts = (
                ready_clean.groupby(["readiness", "team"])
                .size()
                .reset_index(name="Jumlah")
            )
            fig_target = px.bar(
                counts,
                x="readiness",
                y="Jumlah",
                color="team",
                barmode="group",
                color_discrete_map={
                    "TeamA": str(pal["team_a"]),
                    "TeamB": str(pal["team_b"]),
                },
                labels={"readiness": "Skor Readiness (1–10)", "Jumlah": "Observasi", "team": "Tim"},
            )
            fig_target.update_xaxes(dtick=1)
            fig_target.update_traces(marker_line_width=0)
            style_plotly(fig_target, height=330)
            st.plotly_chart(
                fig_target,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt="Distribusi frekuensi skor readiness skala 1 hingga 10 berdasarkan tim",
            )

    with col_right:
        with st.container(border=True):
            var_label = VARIABLE_LABELS.get(selected_var, selected_var)
            st.subheader(f"Sebaran {var_label}")
            var_df = filtered_df.dropna(subset=[selected_var])
            st.caption(
                f"n = {len(var_df):,} observasi terisi · Mean {var_df[selected_var].mean():.2f} · "
                f"Median {var_df[selected_var].median():.2f}"
            )
            fig_var = px.histogram(
                var_df,
                x=selected_var,
                color="team",
                marginal="box",
                nbins=28,
                opacity=0.72,
                barmode="overlay",
                color_discrete_map={
                    "TeamA": str(pal["team_a"]),
                    "TeamB": str(pal["team_b"]),
                },
                labels={selected_var: var_label, "team": "Tim"},
            )
            style_plotly(fig_var, height=330)
            st.plotly_chart(
                fig_var,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt=f"Histogram dan boxplot sebaran variabel {var_label}",
            )

    with st.container(border=True):
        st.subheader("Statistik deskriptif seluruh variabel")
        desc_df = tables["descriptive"].rename(columns={"Unnamed: 0": "Variabel"})
        st.dataframe(
            desc_df,
            hide_index=True,
            width="stretch",
            column_config={
                "count": st.column_config.NumberColumn("Count", format="%d"),
                "mean": st.column_config.NumberColumn("Mean", format="%.3f"),
                "std": st.column_config.NumberColumn("Std", format="%.3f"),
                "min": st.column_config.NumberColumn("Min", format="%.2f"),
                "25%": st.column_config.NumberColumn("Q1", format="%.2f"),
                "median": st.column_config.NumberColumn("Median", format="%.2f"),
                "75%": st.column_config.NumberColumn("Q3", format="%.2f"),
                "max": st.column_config.NumberColumn("Max", format="%.2f"),
                "skewness": st.column_config.NumberColumn("Skewness", format="%.3f"),
            },
            alt="Tabel statistik deskriptif seluruh variabel wellness dan training load",
        )

elif eda_view == "Korelasi & Pola Temporal":
    col_corr, col_split = st.columns([1.15, 1])

    with col_corr:
        with st.container(border=True):
            st.subheader("Matriks korelasi Spearman")
            st.caption(
                "Hubungan monotonik antar indikator wellness dan beban latihan; "
                "readiness berkorelasi paling erat dengan fatigue, soreness, dan mood."
            )
            corr_cols = ["readiness"] + WELLNESS_PREDICTORS + TRAINING_LOAD_COLS
            corr_matrix = merged_df[corr_cols].corr(method="spearman").round(2)
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale=pal["diverging"],
                zmin=-1,
                zmax=1,
            )
            fig_corr.update_traces(textfont_size=10)
            fig_corr.update_coloraxes(colorbar_title="ρ", colorbar_thickness=12)
            style_plotly(fig_corr, height=460, show_legend=False)
            st.plotly_chart(
                fig_corr,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt="Heatmap korelasi Spearman antar indikator wellness, training load, dan readiness",
            )

    with col_split:
        with st.container(border=True):
            st.subheader("Tren temporal & split kronologis")
            st.caption(
                "Pembagian data berbasis urutan waktu mencegah kebocoran masa depan (zero data leakage)."
            )
            daily_trend = (
                merged_df.dropna(subset=["readiness"])
                .groupby("date", as_index=False)["readiness"]
                .mean()
            )
            daily_trend["roll14"] = daily_trend["readiness"].rolling(14, min_periods=3).mean()

            fig_time = go.Figure()
            fig_time.add_vrect(
                x0="2020-01-10",
                x1="2021-06-22",
                fillcolor="rgba(34, 197, 139, 0.07)",
                line_width=0,
                annotation_text="Train (70.1%)",
                annotation_position="top left",
            )
            fig_time.add_vrect(
                x0="2021-06-23",
                x1="2021-09-11",
                fillcolor="rgba(245, 166, 35, 0.09)",
                line_width=0,
                annotation_text="Val (15.0%)",
                annotation_position="top left",
            )
            fig_time.add_vrect(
                x0="2021-09-12",
                x1="2021-12-31",
                fillcolor="rgba(91, 156, 246, 0.10)",
                line_width=0,
                annotation_text="Test (14.9%)",
                annotation_position="top left",
            )
            fig_time.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["readiness"],
                    mode="lines",
                    name="Rata-rata harian",
                    line=dict(color=str(pal["muted"]), width=1),
                    opacity=0.45,
                )
            )
            fig_time.add_trace(
                go.Scatter(
                    x=daily_trend["date"],
                    y=daily_trend["roll14"],
                    mode="lines",
                    name="Rolling 14-hari",
                    line=dict(color=str(pal["rf"]), width=2.4),
                )
            )
            fig_time.update_yaxes(title="Rata-rata Readiness", range=[3.5, 9.5])
            style_plotly(fig_time, height=300, hovermode="x unified")
            st.plotly_chart(
                fig_time,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt="Tren harian dan rolling 14-hari skor readiness beserta zona split train, validation, dan testing",
            )

            st.markdown("**Ringkasan split kronologis**")
            st.dataframe(
                tables["splits"],
                hide_index=True,
                width="stretch",
                column_config={
                    "Jumlah Baris": st.column_config.NumberColumn(format="%d"),
                    "Proporsi (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Mean Readiness": st.column_config.NumberColumn(format="%.3f"),
                    "Std Readiness": st.column_config.NumberColumn(format="%.3f"),
                },
                alt="Tabel ringkasan pembagian kronologis data training, validation, dan testing",
            )

else:
    col_miss, col_out = st.columns(2)
    with col_miss:
        with st.container(border=True):
            st.subheader("Kelengkapan data: missing vs nilai nol")
            st.caption(
                "Wellness memiliki ~53.5% hari tanpa kuesioner; nilai 0 pada Training Load merepresentasikan hari istirahat."
            )
            miss_df = tables["missing"].copy()
            fig_miss = go.Figure()
            fig_miss.add_trace(
                go.Bar(
                    y=miss_df["Variabel"],
                    x=miss_df["Missing (%)"],
                    name="Missing (%)",
                    orientation="h",
                    marker_color=str(pal["low"]),
                )
            )
            fig_miss.add_trace(
                go.Bar(
                    y=miss_df["Variabel"],
                    x=miss_df["Nilai Nol (% Total)"],
                    name="Nilai nol (% total)",
                    orientation="h",
                    marker_color=str(pal["rf"]),
                )
            )
            fig_miss.update_layout(barmode="group")
            fig_miss.update_xaxes(title="Persentase dari 36.550 observasi (%)")
            style_plotly(fig_miss, height=430)
            st.plotly_chart(
                fig_miss,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt="Perbandingan persentase missing value dan nilai nol pada setiap variabel",
            )

    with col_out:
        with st.container(border=True):
            st.subheader("Proporsi outlier statistik IQR")
            st.caption(
                "Validasi domain tahap-1 menemukan 0 nilai di luar skala sah; lonjakan beban dipertahankan sebagai sinyal fisiologis."
            )
            out_df = tables["outliers"].sort_values("Outlier IQR (%)", ascending=True)
            fig_out = px.bar(
                out_df,
                x="Outlier IQR (%)",
                y="Variabel",
                orientation="h",
                color="Outlier IQR (%)",
                color_continuous_scale=pal["sequential"],
                text=out_df["Outlier IQR (%)"].map(lambda v: f"{v:.2f}%"),
            )
            fig_out.update_traces(textposition="outside")
            fig_out.update_coloraxes(showscale=False)
            fig_out.update_xaxes(range=[0, max(out_df["Outlier IQR (%)"].max() * 1.18, 10)])
            style_plotly(fig_out, height=430, show_legend=False)
            st.plotly_chart(
                fig_out,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CONFIG,
                alt="Persentase outlier statistik IQR pada masing-masing variabel",
            )

    with st.container(border=True):
        st.subheader("Audit outlier 2-tahap & keputusan preprocessing")
        st.caption(
            "Skala ordinal wellness dan lonjakan beban akut (daily_load, strain, acwr) dipertahankan; "
            "sensitivitas skala untuk KNN dikendalikan melalui StandardScaler di dalam Pipeline."
        )
        st.dataframe(
            tables["outliers"],
            hide_index=True,
            width="stretch",
            column_config={
                "Di Luar Domain": st.column_config.NumberColumn(format="%d"),
                "Total Outlier IQR": st.column_config.NumberColumn(format="%d"),
                "Outlier IQR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
            alt="Tabel audit outlier IQR dan keputusan penanganan per variabel",
        )
