"""Page 3: Player Readiness Trajectory Tracker & Squad Risk Monitor."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.charts import PLOTLY_CONFIG, get_palette, style_plotly
from utils.data import load_all_tables

st.caption(
    "Pemantauan trajektori skor readiness aktual vs prediksi per pemain pada Testing Set "
    "(Sep–Des 2021) serta pemetaan zona kesiapan praktis untuk keputusan pelatih."
)

pal = get_palette()
tables = load_all_tables()
preds_df = tables["predictions"].copy()
zones_summary = tables["zones"]

# Build player catalog sorted by observation count
player_counts = (
    preds_df.groupby(["player_id", "player_short", "team"], as_index=False)
    .agg(
        obs=("readiness", "count"),
        mean_actual=("readiness", "mean"),
        mean_rf=("pred_random_forest", "mean"),
        rf_mae=(
            "readiness",
            lambda s: float(np.mean(np.abs(s - preds_df.loc[s.index, "pred_random_forest"]))),
        ),
        low_days=("pred_random_forest", lambda s: int((s < 5.0).sum())),
    )
    .sort_values(["obs", "mean_actual"], ascending=[False, True])
    .reset_index(drop=True)
)

# --- Filter Toolbar ---
with st.container(border=True):
    f1, f2, f3 = st.columns([1, 1.8, 1.5], vertical_alignment="bottom")
    with f1:
        team_sel = (
            st.segmented_control(
                "Filter tim",
                options=["Semua", "TeamA", "TeamB"],
                default="Semua",
                key="players_team_sel",
            )
            or "Semua"
        )

    filtered_players = (
        player_counts if team_sel == "Semua" else player_counts[player_counts["team"] == team_sel]
    )
    player_options = filtered_players["player_id"].tolist()
    player_label_map = {
        row["player_id"]: f"{row['player_short']} · {row['obs']} hari (mean {row['mean_actual']:.1f})"
        for _, row in filtered_players.iterrows()
    }

    with f2:
        selected_player = st.selectbox(
            "Pilih pemain",
            options=player_options,
            format_func=lambda pid: player_label_map[pid],
            index=0,
            key="players_selected_id",
        )

    with f3:
        selected_models = st.pills(
            "Kurva model",
            options=["Random Forest", "Decision Tree", "KNN"],
            default=["Random Forest", "Decision Tree", "KNN"],
            selection_mode="multi",
            key="players_selected_models",
        )

p_df = preds_df[preds_df["player_id"] == selected_player].sort_values("date").copy()
p_rf_err = np.abs(p_df["readiness"] - p_df["pred_random_forest"])
p_within_1 = float((p_rf_err <= 1.0).mean() * 100)
p_low_count = int((p_df["pred_random_forest"] < 5.0).sum())

# --- Player KPI Row ---
with st.grid(4, gap="medium"):
    st.metric(
        "Rata-rata aktual",
        f"{p_df['readiness'].mean():.2f} / 10",
        f"{len(p_df)} observasi test",
        border=True,
        height="stretch",
    )
    st.metric(
        "Rata-rata prediksi (RF)",
        f"{p_df['pred_random_forest'].mean():.2f} / 10",
        f"Bias {float((p_df['pred_random_forest'] - p_df['readiness']).mean()):+.2f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Player MAE (RF)",
        f"{p_rf_err.mean():.3f}",
        f"{p_within_1:.1f}% dalam ±1.0 poin",
        border=True,
        height="stretch",
    )
    st.metric(
        "Hari zona rendah (< 5.0)",
        f"{p_low_count} hari",
        f"{p_low_count / max(len(p_df), 1) * 100:.1f}% periode test",
        border=True,
        height="stretch",
    )

# --- Player Trajectory Chart ---
with st.container(border=True):
    st.subheader(f"Trajektori readiness — {player_label_map[selected_player]}")
    st.caption(
        "Pita latar menunjukkan zona praktis: Rendah (< 5), Sedang (5–7.9), dan Tinggi (≥ 8). "
        "Arahkan kursor pada tanggal untuk membandingkan seluruh model sekaligus."
    )
    fig_traj = go.Figure()

    # Tasteful translucent zone washes
    fig_traj.add_hrect(
        y0=0.5,
        y1=5.0,
        fillcolor="rgba(224, 90, 90, 0.08)",
        line_width=0,
        annotation_text="Rendah",
        annotation_position="bottom right",
    )
    fig_traj.add_hrect(
        y0=5.0,
        y1=8.0,
        fillcolor="rgba(245, 166, 35, 0.06)",
        line_width=0,
        annotation_text="Sedang",
        annotation_position="top right",
    )
    fig_traj.add_hrect(
        y0=8.0,
        y1=10.5,
        fillcolor="rgba(34, 197, 139, 0.08)",
        line_width=0,
        annotation_text="Tinggi",
        annotation_position="top right",
    )

    fig_traj.add_trace(
        go.Scatter(
            x=p_df["date"],
            y=p_df["readiness"],
            mode="lines+markers",
            name="Aktual",
            line=dict(color=str(pal["actual"]), width=2.2),
            marker=dict(size=5),
        )
    )

    model_specs = {
        "Random Forest": ("pred_random_forest", str(pal["rf"]), "solid"),
        "Decision Tree": ("pred_decision_tree", str(pal["dt"]), "dot"),
        "KNN": ("pred_knn", str(pal["knn"]), "dash"),
    }
    for m_name in selected_models or []:
        col_name, color, dash = model_specs[m_name]
        fig_traj.add_trace(
            go.Scatter(
                x=p_df["date"],
                y=p_df[col_name],
                mode="lines",
                name=m_name,
                line=dict(color=color, width=2.2, dash=dash),
            )
        )

    fig_traj.update_yaxes(title="Skor Readiness (1–10)", range=[0.8, 10.3], dtick=1)
    fig_traj.update_xaxes(rangeslider_visible=True)
    style_plotly(fig_traj, height=410, hovermode="x unified")
    st.plotly_chart(
        fig_traj,
        width="stretch",
        theme="streamlit",
        config=PLOTLY_CONFIG,
        alt=f"Grafik trajektori skor readiness aktual vs prediksi model untuk pemain {selected_player}",
    )

# --- Squad Zone Distribution & Fatigue Watchlist ---
z_col, risk_col = st.columns([1.05, 1])

with z_col:
    with st.container(border=True):
        st.subheader("Pemetaan zona kesiapan skuad")
        st.caption("Distribusi 2.178 prediksi Random Forest pada periode testing.")
        fig_zone = px.bar(
            zones_summary,
            x="Zona Prediksi",
            y="Proporsi (%)",
            color="Zona Prediksi",
            text=zones_summary.apply(
                lambda r: f"{r['Proporsi (%)']:.1f}% ({int(r['Jumlah Observasi'])})", axis=1
            ),
            color_discrete_map={
                "Rendah (< 5)": str(pal["low"]),
                "Sedang (5–7.9)": str(pal["mid"]),
                "Tinggi (≥ 8)": str(pal["high"]),
            },
        )
        fig_zone.update_traces(textposition="outside", marker_line_width=0)
        fig_zone.update_yaxes(title="Proporsi Observasi (%)", range=[0, 94])
        fig_zone.update_xaxes(title="")
        style_plotly(fig_zone, height=290, show_legend=False)
        st.plotly_chart(
            fig_zone,
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CONFIG,
            alt="Distribusi proporsi observasi testing pada zona kesiapan rendah, sedang, dan tinggi",
        )

        st.dataframe(
            zones_summary,
            hide_index=True,
            width="stretch",
            column_config={
                "Jumlah Observasi": st.column_config.NumberColumn("Obs", format="%d"),
                "Proporsi (%)": st.column_config.NumberColumn("Proporsi", format="%.2f%%"),
                "Rata-rata Readiness Aktual": st.column_config.NumberColumn("Mean Aktual", format="%.2f"),
                "MAE pada Zona": st.column_config.NumberColumn("MAE", format="%.3f"),
            },
            alt="Ringkasan zona kesiapan dan rekomendasi praktis pelatih",
        )

with risk_col:
    with st.container(border=True):
        st.subheader("Watchlist pemain dengan hari kelelahan terbanyak")
        st.caption("Diurutkan berdasarkan frekuensi prediksi zona Rendah (< 5.0) pada periode testing.")
        watchlist = (
            filtered_players.sort_values(["low_days", "mean_rf"], ascending=[False, True])
            .head(12)[["player_short", "team", "obs", "mean_actual", "mean_rf", "rf_mae", "low_days"]]
            .rename(
                columns={
                    "player_short": "Pemain",
                    "team": "Tim",
                    "obs": "Hari",
                    "mean_actual": "Aktual",
                    "mean_rf": "Pred RF",
                    "rf_mae": "MAE",
                    "low_days": "Hari < 5",
                }
            )
        )
        st.dataframe(
            watchlist,
            hide_index=True,
            width="stretch",
            column_config={
                "Aktual": st.column_config.NumberColumn(format="%.2f"),
                "Pred RF": st.column_config.NumberColumn(format="%.2f"),
                "MAE": st.column_config.NumberColumn(format="%.3f"),
                "Hari < 5": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=int(max(watchlist["Hari < 5"].max(), 1)),
                    format="%d hari",
                ),
            },
            alt="Daftar pemain dengan frekuensi zona readiness rendah terbanyak pada periode testing",
        )
