"""Main entry point for the SoccerMon Readiness Prediction Dashboard."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="SoccerMon Readiness · Dashboard UAS KA",
    page_icon=":material/sports_soccer:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Ringkasan & EDA",
        icon=":material/dashboard:",
        default=True,
        help=(
            "Ringkasan eksekutif, KPI performa terbaik, distribusi variabel wellness "
            "dan training load, korelasi, pola temporal, serta audit kualitas data."
        ),
    ),
    st.Page(
        "app_pages/models.py",
        title="Model & Studi Ablasi",
        icon=":material/model_training:",
        help=(
            "Perbandingan Random Forest, Decision Tree, dan KNN pada 3 skenario ablasi, "
            "tabel hyperparameter tuning, diagnostik residual, dan feature importance."
        ),
    ),
    st.Page(
        "app_pages/players.py",
        title="Monitoring Pemain",
        icon=":material/directions_run:",
        help=(
            "Trajektori skor readiness aktual vs prediksi per pemain pada periode testing, "
            "pemetaan zona kesiapan, dan daftar peringatan kelelahan skuad."
        ),
    ),
    st.Page(
        "app_pages/simulator.py",
        title="Simulasi Prediksi",
        icon=":material/tune:",
        help=(
            "Kalkulator what-if interaktif dengan Sample Pemain Arsenal & Barcelona untuk "
            "memprediksi skor readiness langsung dari RF, DT, dan KNN beserta rekomendasi pelatih."
        ),
    ),
]

page = st.navigation(pages, position="top")

with st.sidebar:
    st.subheader("SoccerMon Readiness", icon=":material/sports_soccer:")
    st.caption("UAS Kecerdasan Artifisial · S1 Sains Data FMIPA UNESA (2025-INT)")

    with st.container(border=True):
        st.markdown(":green-badge[Model Terbaik] :blue-badge[41 Fitur]")
        st.markdown("**Random Forest Regressor**")
        c1, c2 = st.columns(2)
        c1.caption("Test R² **0.6165**")
        c2.caption("RMSE **1.0521**")
        c3, c4 = st.columns(2)
        c3.caption("MAE **0.7116**")
        c4.caption("±1 Poin **75.8%**")

    with st.container(border=True):
        st.markdown(":blue-badge[Dataset]")
        st.caption(
            "**SoccerMon** (Midoglu et al., 2024)\n\n"
            "• 50 pemain (`TeamA` & `TeamB`)\n"
            "• Jan 2020 – Des 2021 (731 hari)\n"
            "• 36.550 observasi → 14.582 sampel\n"
            "• Anti-leakage: fitur strictly ≤ t-1"
        )

    with st.container(border=True):
        st.markdown(":orange-badge[Tim Pengembang]")
        st.caption(
            "Rava Dwi Andika · `25031554039`\n\n"
            "Welfee Putri Sukardi · `25031554205`\n\n"
            "Tabrizzi Aqlia · `25031554008`"
        )

st.title(page.title, icon=page.icon)
page.run()
