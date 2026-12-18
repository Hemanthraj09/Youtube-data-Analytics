# 🎬 YouTube Global Trends Analytics

A **Big Data Analytics** pipeline and interactive dashboard that processes **4.26M+ trending YouTube records (5.5 GB)** across **113 countries** using **Apache Spark (PySpark + Spark MLlib)**, **Parquet**, **Plotly**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.52+-red?style=flat&logo=streamlit)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-PySpark%204.x-orange?style=flat&logo=apachespark)
![Plotly](https://img.shields.io/badge/Plotly-5.19+-purple?style=flat&logo=plotly)

## 🔗 Live Demo & Walkthrough

- **[Open Live Dashboard →](https://hemanthraj09-youtube-data-analytics.streamlit.app)**
- **[Watch 1-Minute Dashboard Walkthrough (MP4) →](demo_walkthrough.mp4)**

---

## 📊 Project Overview

This project processes a **5.5 GB dataset (4,258,851 trending entries · 380,092 unique videos · Oct 2023 – Nov 2025)** across 113 countries in Apache Spark, exports compact full-dataset aggregates and ML evaluation artifacts, and visualizes both exploratory analytics and Spark MLlib forecasts in Streamlit:

- 🌍 **Geographic Insights** — Backed by exact **Full 4.26M Spark Parquet** aggregates when unfiltered (and a video-cluster-stratified interactive sample when cross-filtered), with click-to-filter choropleth, spread-normalized (`views ÷ countries reached`) and local-only median views, multi-region side-by-side comparison, and a **Global-hit share vs. Median global views** scatter demystifying why import-heavy markets show higher global view counts
- 📊 **Content Analysis** — Exact 4.26M Spark language tables with **BCP-47 locale collapsing** (`en-US`, `en-GB`, `en-IN` → `English`, toggleable), `'Unknown'` excluded from named-language insight cards, plus exact 4.26M **Daily Rank Tier (`#1` vs. `#2–50`)** views, engagement, and time-to-trend analysis
- 🏆 **Top Performers & Trends** — Channels grouped cleanly by **`channel_id`** (with latest display name via `max_by`), deduplicated unique-video views, search, clickable YouTube links, true global country reach, and monthly trending activity by `snapshot_date`
- 🔮 **Forecast & Persistence (Spark MLlib)** — Live dashboard tab benchmarking **Random Forest**, **GBTRegressor**, and **Two-Regime GBT (Day-1 Cold-Start + Day-2+ Trajectory)** against No-change and Constant-momentum baselines, paired with a **Trending Persistence Classifier**, **IPCW survivorship-adjusted evaluation**, **regime-conditional 90% split-conformal bands**, expanding-window GBT CV, and an interactive held-out Forecast Explorer

---

## 🛠️ Tech Stack

- **Distributed Data Processing:** Apache Spark (PySpark), sorted Parquet + AQE, single-pass `badRecordsPath` ingestion
- **Machine Learning:** Spark MLlib (`RandomForestRegressor`, `GBTRegressor`, Two-Regime specialist models, `RandomForestClassifier`, `PipelineModel` persistence)
- **Backend & Testing:** Python, Pandas, NumPy, PyTest (11 automated tests including Streamlit `AppTest` & PySpark temporal-leakage/invariant suites)
- **Visualization:** Plotly
- **Frontend & Deployment:** Streamlit (`>=1.52.0`), Streamlit Cloud

---

## 🚀 Quick Start

### 1. Run the Dashboard Locally

```bash
git clone https://github.com/Hemanthraj09/Youtube-data-Analytics.git
cd Youtube-data-Analytics

# Install lean Streamlit Cloud dependencies
pip install -r requirements.txt

# Launch the dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` using the pre-exported full-4.26M `artifacts/` and the video-cluster-stratified `yt_trending_sample.csv` (50,106 rows, 4,078 intact unique videos across all 113 countries).

### 2. Run the Full Apache Spark & MLlib Pipeline (Requires Java 17 + PySpark)

```bash
pip install -r requirements-spark.txt

# One-time: single-pass 5.5 GB CSV → normalized sorted Parquet + data-quality audit
python spark_prepare.py
# Or normalize/validate an existing Parquet table:
python spark_prepare.py --normalize-parquet

# Export exact full-4.26M aggregates & video-cluster-stratified sample for Streamlit
python spark_export_dashboard.py

# Train & evaluate 1-day and 3-day Spark MLlib growth, persistence, IPCW & conformal models
python spark_forecast.py --horizons 1,3
```

### 3. Run Automated Tests

```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```text
Youtube-data-Analytics/
├── app.py                        # Main 4-tab Streamlit application (zero split-brain)
├── dashboard_utils.py            # Mappings, BCP-47 collapsing, deduplicated aggs & cleaning
├── spark_session.py              # Shared SparkSession (configurable memory/master/AQE) & helpers
├── spark_prepare.py              # Single-pass CSV → sorted Parquet + data-quality audit
├── spark_export_dashboard.py     # Full-4.26M Spark aggregates + video-cluster sample exporter
├── spark_forecast.py             # Spark MLlib RF/GBT/Two-Regime, persistence, IPCW & conformal
├── artifacts/                    # Compact Spark-exported JSON/CSV aggregates & ML metrics
├── yt_trending_sample.csv        # Video-cluster-stratified sample (50,106 rows, 4,078 videos)
├── tests/
│   ├── test_dashboard.py         # Mapping, BCP-47, deduplication & Streamlit AppTest suite
│   └── test_spark_forecast.py    # PySpark causality, sentinel, step-lag & channel-history tests
├── archive/                      # Earlier exploratory notebooks & scikit-learn baseline
├── demo_walkthrough.mp4          # 1-minute 1600×900 dashboard walkthrough video
├── BigData_pipeline.md           # End-to-end architecture, ML methodology & full benchmarks
├── requirements.txt              # Lean Streamlit Cloud dependencies
├── requirements-spark.txt        # Offline PySpark / MLlib / PyTest dependencies
└── .streamlit/config.toml        # Dark theme configuration
```

---

## 🔮 View-Count Forecasting & Persistence (Spark MLlib v3)

Trained on the full 4.26M-record dataset (1.68M video-day trajectories) with **57 strictly causal features** (42 non-lag cold-start features including sub-day `age_hours`, `views_per_hour_age`, `init_view_velocity`, and `views_vs_ch_prior`), collision-free signed imputation, non-overlapping step velocities, self-excluding equal-video-weighted channel history, and chronological train / conformal-calibration / test splits (`test >= 2025-08-01`).

### Regression Benchmarks (`test >= 2025-08-01`)

| Horizon | Model | R² (log views) | R² (growth) | Median % Error | P90 % Error |
|---------|-------|----------------|-------------|----------------|-------------|
| 1 day | No-change baseline | 0.9518 | −0.4708 | 9.61% | 41.35% |
| 1 day | Constant-momentum baseline | 0.9440 | −0.7078 | 4.03% | 50.68% |
| 1 day | Random Forest (50t, d10) | **0.9858** | **0.5669** | 1.67% | 22.20% |
| 1 day | Random Forest (80t, d12) | **0.9858** | 0.5657 | **1.59%** | **21.64%** |
| 1 day | GBTRegressor (60 iter, d6) | 0.9856 | 0.5606 | 1.96% | 22.68% |
| 1 day | Two-Regime GBT (Cold+Traj) | **0.9858** | 0.5663 | 1.69% | 22.25% |
| 3 days | No-change baseline | 0.8767 | −0.7071 | 20.47% | 59.53% |
| 3 days | Constant-momentum baseline | 0.7960 | −1.8242 | 14.11% | 105.55% |
| 3 days | Random Forest (50t, d10) | 0.9696 | 0.5794 | 3.85% | 35.26% |
| 3 days | Random Forest (80t, d12) | 0.9707 | 0.5949 | **3.73%** | **34.14%** |
| 3 days | GBTRegressor (60 iter, d6) | 0.9702 | 0.5880 | 4.52% | 37.55% |
| 3 days | **Two-Regime GBT (Cold+Traj)** | **0.9717** | **0.6080** | 4.02% | 35.06% |

- **Trending Persistence Classifier (`RandomForestClassifier`, 50t, d10)**:
  - **1 day ahead**: **0.812 AUC-ROC** · **0.893 AUC-PR** · **76.9% accuracy** (vs. 68.4% base rate)
  - **3 days ahead**: **0.808 AUC-ROC** · **0.753 AUC-PR** · **73.2% accuracy** (vs. 42.0% positive / 58.0% majority baseline)
- **Coupled IPCW & Split-Conformal Calibration**:
  - **IPCW survivorship-adjusted R² (growth)**: **0.555** (1d, 1.96% IPCW MdAPE) and **0.587** (3d, 5.13% IPCW MdAPE).
  - **Regime-conditional 90% conformal bands** (calibrated on `2025-05-15..2025-07-31`): **±4.9%** (Day 2+) vs. **±39.1%** (Day 1) at 1 day, and **±12.8%** (Day 2+) vs. **±82.2%** (Day 1) at 3 days; empirical test coverage is **82.0%** on both horizons, directly quantifying the August 2025 distribution shift also confirmed by 3-fold expanding-window GBT CV.

See [BigData_pipeline.md](BigData_pipeline.md) for the complete architecture, feature catalog, and evaluation breakdown.

---

## 🤝 Contact

**Hemanth Raj**

[![GitHub](https://img.shields.io/badge/GitHub-Hemanthraj09-black?style=flat&logo=github)](https://github.com/Hemanthraj09)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-hemanthrajmv-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/hemanthrajmv)

---

## 📄 License

This project is for educational and portfolio purposes.
