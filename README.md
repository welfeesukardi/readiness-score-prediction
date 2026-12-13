# Prediksi Skor Readiness Pemain Sepak Bola Berdasarkan Training Load dan Indikator Wellness Menggunakan Algoritma Random Forest, Decision Tree, dan K-Nearest Neighbors

Proyek Ujian Akhir Semester (UAS) — **Kecerdasan Artifisial** (Semester Ganjil 2026/2027)  
Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya  
**Kelas:** 2025-INT

## Tim Pengembang
| Peran | Nama | NIM |
| :--- | :--- | :--- |
| Ketua | Rava Dwi Andika | 25031554039 |
| Anggota 1 | Welfee Putri Sukardi | 25031554205 |
| Anggota 2 | Tabrizzi Aqlia | 25031554008 |

---

## Ringkasan Proyek

### Pertanyaan Penelitian
> *Bagaimana perbandingan performa algoritma Random Forest, Decision Tree, dan K-Nearest Neighbors dalam memprediksi skor readiness pemain sepak bola berdasarkan riwayat training load dan indikator wellness?*

### Dataset
- **Sumber:** SoccerMon (*subjective data*), Zenodo — https://doi.org/10.5281/zenodo.10033832 (Midoglu et al., 2024).
- **Cakupan:** 50 pemain sepak bola (`TeamA` & `TeamB`), periode **1 Januari 2020 – 31 Desember 2021** (731 hari, **36.550 observasi** pemain-tanggal).
- **Variabel yang Digunakan:**
  - **Wellness (6 prediktor + 1 target):** `fatigue`, `mood`, `sleep_duration`, `sleep_quality`, `soreness`, `stress`, dan target `readiness` (skala 1–10).
  - **Training Load (8 variabel):** `acwr`, `atl`, `ctl28`, `ctl42`, `daily_load`, `monotony`, `strain`, `weekly_load`.
- **Identifikasi Outlier 2-Tahap:** Validasi rentang domain menunjukkan **0 nilai di luar skala valid**. *Outlier* statistik IQR pada variabel ordinal *wellness* maupun lonjakan beban latihan (`daily_load`, `strain`, `acwr`) dipertahankan sebagai sinyal fisiologis valid; untuk **KNN**, pengaruh skala & *outlier* dikendalikan lewat `StandardScaler`/`RobustScaler` di dalam `Pipeline`.
- **Pencegahan *Data Leakage*:** Seluruh 41 fitur prediktor (26 *training load* + 15 *wellness*) dibentuk dari periode **sebelumnya ($t-1$ hingga $t-7$)** per pemain (`groupby('player_id')`), dengan pembagian data **kronologis**:
  - **Training:** 2020-01-10 s/d 2021-06-22 (10.218 baris, 70,07%)
  - **Validation:** 2021-06-23 s/d 2021-09-11 (2.186 baris, 14,99%)
  - **Testing:** 2021-09-12 s/d 2021-12-31 (2.178 baris, 14,94%)

---

## Ringkasan Hasil Eksperimen

### 1. Hyperparameter Tuning (*RandomizedSearchCV* + Date-Grouped `TimeSeriesSplit(n_splits=5)`)
Optimasi dilakukan untuk **ketiga algoritma × ketiga skenario fitur** pada data *Training* (dengan split berbasis tanggal unik sehingga 0 *overlap* tanggal antar-fold) dan diverifikasi pada *Validation Set*:

| Algoritma | Skenario | Default Val RMSE | Tuned Val RMSE | Default Val $R^2$ | Tuned Val $R^2$ | Best Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | Seluruh Fitur (TL + Wellness) | 0.9596 | **0.9454** | 0.5901 | **0.6021** | `n_estimators=150, max_depth=8, min_samples_split=20, min_samples_leaf=10, max_features=0.7` |
| **Random Forest** | Fitur Wellness Saja | 1.0396 | **1.0045** | 0.5188 | **0.5509** | `n_estimators=150, max_depth=8, min_samples_split=20, min_samples_leaf=10, max_features=0.7` |
| **Random Forest** | Fitur Training Load Saja | 1.4834 | **1.4691** | 0.0205 | **0.0392** | `n_estimators=300, max_depth=5, min_samples_split=5, min_samples_leaf=4, max_features=log2` |
| **Decision Tree** | Seluruh Fitur (TL + Wellness) | 1.3869 | **0.9983** | 0.1437 | **0.5563** | `max_depth=12, min_samples_split=10, min_samples_leaf=30, ccp_alpha=0.005` |
| **Decision Tree** | Fitur Wellness Saja | 1.4917 | **1.0348** | 0.0095 | **0.5233** | `max_depth=12, min_samples_split=10, min_samples_leaf=30, ccp_alpha=0.005` |
| **Decision Tree** | Fitur Training Load Saja | 2.0980 | **1.4848** | -0.9594 | **0.0185** | `max_depth=3, min_samples_split=20, min_samples_leaf=20, ccp_alpha=0.02` |
| **KNN** | Seluruh Fitur (TL + Wellness) | 1.1274 | **1.1068** | 0.4342 | **0.4547** | `StandardScaler, k=31, metric=euclidean, weights=distance` |
| **KNN** | Fitur Wellness Saja | 1.1106 | **1.0559** | 0.4509 | **0.5037** | `StandardScaler, k=61, metric=euclidean, weights=distance` |
| **KNN** | Fitur Training Load Saja | 1.5707 | **1.4756** | -0.0983 | **0.0307** | `StandardScaler, k=61, metric=euclidean, weights=distance` |

### 2. Evaluasi Akhir Studi Ablasi pada Data Testing (Periode Terbaru)

| Algoritma | Skenario | Jumlah Fitur | MAE | RMSE | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline (Mean) | Baseline | 0 | 1.2750 | 1.7241 | -0.0297 |
| Baseline (Naive Lag-1) | Baseline | 1 | 0.7952 | 1.2860 | 0.4271 |
| **Random Forest** | **Seluruh Fitur (TL + Wellness)** | **41** | **0.7136** | **1.0553** | **0.6143** |
| Random Forest | Fitur Wellness Saja | 15 | 0.7542 | 1.0881 | 0.5899 |
| Random Forest | Fitur Training Load Saja | 26 | 1.2282 | 1.6796 | 0.0228 |
| **KNN** | **Seluruh Fitur (TL + Wellness)** | **41** | **0.7991** | **1.1246** | **0.5619** |
| KNN | Fitur Wellness Saja | 15 | 0.7952 | 1.1289 | 0.5586 |
| KNN | Fitur Training Load Saja | 26 | 1.2519 | 1.6882 | 0.0127 |
| **Decision Tree** | **Seluruh Fitur (TL + Wellness)** | **41** | **0.7753** | **1.1253** | **0.5614** |
| Decision Tree | Fitur Wellness Saja | 15 | 0.7938 | 1.1419 | 0.5483 |
| Decision Tree | Fitur Training Load Saja | 26 | 1.2417 | 1.7026 | -0.0041 |

### 3. Temuan Utama *Feature Importance* & Interpretasi Praktis Skor Readiness
- **Fitur Paling Berpengaruh (Random Forest — Seluruh Fitur):** `readiness_roll7_mean` (MDI: 0.6040, $\Delta$RMSE: +0.6250), `readiness_lag1` (MDI: 0.1896, $\Delta$RMSE: +0.2171), `daily_load_lag1` (MDI: 0.0533, $\Delta$RMSE: +0.0513), dan `fatigue_roll7_mean` (MDI: 0.0233).
- **Akurasi Praktis (Seluruh Fitur):** **75,44%** prediksi Random Forest berada dalam toleransi ±1,0 poin skala 1–10 (KNN: 71,63%; Decision Tree: 71,07%).
- **Pemetaan Zona Kesiapan (Random Forest — Testing Set):**
  - **Rendah (`< 5`):** 176 observasi (8,08%), rata-rata aktual **3,06** (MAE 0,712) → indikasi kelelahan / fokus pemulihan.
  - **Sedang (`5–7,9`):** 1.785 observasi (81,96%), rata-rata aktual **6,66** (MAE 0,705) → latihan rutin dengan pemantauan.
  - **Tinggi (`≥ 8`):** 217 observasi (9,96%), rata-rata aktual **8,45** (MAE 0,782) → kondisi optimal untuk latihan intensitas tinggi / pertandingan.

---

## Struktur Repositori

```text
readiness-score-prediction/
├── data/                                   # Dataset mentah SoccerMon (subjective data: 18 CSV + 1 JSON)
│   ├── wellness/                           # fatigue, mood, readiness, sleep_duration, sleep_quality, soreness, stress
│   ├── training-load/                      # acwr, atl, ctl28, ctl42, daily_load, monotony, strain, weekly_load, session.json
│   ├── game-performance/
│   ├── illness/
│   └── injury/
├── outputs/
│   ├── figures/                            # 11 visualisasi mentah beresolusi tinggi (PNG, 300 DPI)
│   │   ├── 01_missing_zero_and_completeness.png
│   │   ├── 02_readiness_target_distribution.png
│   │   ├── 03_iqr_outlier_boxplots.png
│   │   ├── 04_correlation_heatmap.png
│   │   ├── 05_sameday_vs_lag1_correlation.png
│   │   ├── 06_chronological_data_split.png
│   │   ├── 07_tuning_diagnostics_dt_knn.png
│   │   ├── 08_model_and_ablation_comparison.png
│   │   ├── 09_actual_vs_predicted_and_residuals.png
│   │   ├── 10_feature_importance_mdi_and_permutation.png
│   │   └── 11_readiness_zone_interpretation.png
│   ├── tables/                             # Tabel hasil evaluasi, tuning, prediksi test, & interpretasi zona (CSV)
│   └── processed/                          # Dataset gabungan long-format (CSV)
├── readiness_score_prediction.ipynb        # Notebook utama end-to-end (seluruh output tersimpan)
├── data-review.ipynb                       # Notebook eksplorasi awal dataset
├── app.py                                  # Entry point dashboard interaktif (Streamlit + Plotly)
├── app_pages/                              # 4 halaman dashboard (overview, models, players, simulator)
├── utils/                                  # Modul data loader, pipeline model, & styling Plotly
├── .streamlit/config.toml                  # Tema dual-mode (Light/Dark) dashboard
├── requirements.txt                        # Daftar dependensi Python
├── .gitignore
└── README.md
```

---

## Cara Menjalankan Dashboard Interaktif

1. Pastikan dependensi telah terpasang (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan dashboard Streamlit dari direktori root proyek:
   ```bash
   streamlit run app.py
   ```
   Dashboard mencakup 4 halaman utama: **Ringkasan & EDA**, **Model & Studi Ablasi**, **Monitoring Pemain**, dan **Simulasi Prediksi** (*what-if calculator* real-time menggunakan Random Forest, Decision Tree, dan KNN).

---

## Cara Menjalankan Notebook

1. Pastikan Python 3.10+ serta pustaka berikut telah terpasang:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter nbconvert
   ```
2. Buka dan jalankan `readiness_score_prediction.ipynb` dari direktori root proyek, atau eksekusi via terminal:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace readiness_score_prediction.ipynb
   ```
   Seluruh output sel, grafik di `outputs/figures/`, serta tabel ringkasan di `outputs/tables/` akan terbentuk secara otomatis.

---

## Referensi
- Midoglu, C., et al. (2024). *A large-scale multivariate soccer athlete health, performance, and position monitoring dataset*. Scientific Data, 11, 553. https://doi.org/10.1038/s41597-024-03386-x
- Perri, E., et al. (2021). *Relationship Between Wellness Index and Internal Training Load in Soccer: Application of a Machine Learning Model*. IJSPP. https://doi.org/10.1123/ijspp.2020-0093
- Rossi, A., et al. (2022). *Wellness Forecasting by External and Internal Workloads in Elite Soccer Players: A Machine Learning Approach*. Frontiers in Physiology, 13, 896928. https://doi.org/10.3389/fphys.2022.896928
- Mateus, N., et al. (2021). *In-season training responses and perceived wellbeing and recovery status in professional soccer players*. PLOS ONE. https://doi.org/10.1371/journal.pone.0254655
- Campbell, P. G., et al. (2021). *Analysing the predictive capacity and dose-response of wellness in load monitoring*. Journal of Sports Sciences, 39(12), 1339–1347. https://doi.org/10.1080/02640414.2020.1870303
- Mandorino, M., et al. (2022). *Analysis of Relationship between Training Load and Recovery Status in Adult Soccer Players: a Machine Learning Approach*. IJCSS, 21(2). https://doi.org/10.2478/ijcss-2022-0007
- Breiman, L., Friedman, J., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth International Group.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Altman, N. S. (1992). *An Introduction to Kernel and Nearest-Neighbor Nonparametric Regression*. The American Statistician, 46(3), 175–185. https://doi.org/10.1080/00031305.1992.10475879
