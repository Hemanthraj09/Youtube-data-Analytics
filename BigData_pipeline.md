# YouTube Global Trends Analytics: End-to-End Pipeline

This document outlines the complete end-to-end Big Data & Machine Learning workflow of the YouTube Global Trends Analytics project — from single-pass 5.5 GB CSV ingestion in PySpark through normalized sorted Parquet storage, full-dataset dashboard aggregation, causal Spark MLlib forecasting and persistence modeling (v3), automated invariant testing, and zero-split-brain visualization in Streamlit.

---

## 1. Single-Pass Data Ingestion & Quality Validation (`spark_prepare.py`)
- **Source Dataset**: `trending_yt_videos_113_countries.csv` (**5.5 GB**, **4,258,851** trending records spanning **2023-10-26** to **2025-11-22** across **113 countries** and **177 language locales**).
- **Single-Pass Parsing**: Because `multiLine=True` forces a non-splittable single-threaded CSV scan, PySpark routes malformed records via `badRecordsPath` during the single Parquet write pass instead of scanning 5.5 GB twice.
- **Schema Normalization & Pruning**: Renames raw `langauge` → `language`, drops unused `thumbnail_url` and constant `kind` (`'youtube#video'`), replaces `description` text with `description_len`, casts native dates/timestamps, and writes 48 partitions sorted by `(snapshot_date, video_id)` to `trending.parquet` (~0.9 GB).
- **Automated Audit (`artifacts/ingestion_quality.json`)**:
  - Total rows validated: **4,258,851** (**380,092** unique videos, **61,996** unique channels, **113** countries)
  - Corrupt CSV rows: **0** · Duplicate `(video_id, snapshot_date, country)` keys: **0**
  - Negative view/like/comment counts or invalid ranks: **0**
  - Zero-view rows (`view_count <= 0`): **884** (filtered cleanly before engagement math)

---

## 2. Full-Dataset Aggregation & Video-Cluster Export (`spark_export_dashboard.py`)
To eliminate split-brain discrepancies and avoid the ~50× row-sampling inclusion bias against local 1-country videos, PySpark pre-computes compact full-4.26M tables (`artifacts/`) alongside a video-cluster-stratified interactive sample:

- **`artifacts/pipeline_summary.json`**: Exact full-dataset KPIs (**4,251,801** filtered rows with `view_count > 5,000`, **377,840** unique videos, **61,854** unique channels, **694.9B** deduplicated unique-video views, **1.58M** median global views, **3.33%** median engagement, **5.0 days** median time-to-trend).
- **`artifacts/agg_country.csv`**: Exact per-country metrics including **Global-hit share** (≥5 countries), **Local-only share** (1 country), **spread-normalized views** (`median(view_count / global_countries)`), and **local-only median views** (demystifying why import-heavy markets show higher global median views than large domestic markets).
- **`artifacts/agg_language.csv`** & **`artifacts/agg_base_language.csv`**: Exact per-regional-locale and BCP-47 collapsed base-language metrics (`en-US`, `en-GB`, `en-IN` → `en`, etc.).
- **`artifacts/agg_rank_tier.csv`** & **`artifacts/agg_monthly.csv`**: Exact 4.26M daily rank-band (`#1` through `#26–50`) and `snapshot_month` aggregates.
- **`artifacts/agg_top_videos.csv`** & **`artifacts/agg_top_channels.csv`**: Globally deduplicated leaderboards with channels grouped by **`channel_id`** (displaying latest name via `max_by(channel_name, snapshot_date)`).
- **`yt_trending_sample.csv`**: **50,106 rows across 4,078 intact unique `video_id` clusters**, stratified by each video's primary country across all 113 countries so global hits and local hits share equal video-level inclusion probabilities.

---

## 3. Causal Forecasting & Persistence Modeling (`spark_forecast.py` v3)

### Dual Modeling Formulation
1. **Trending Persistence Classification (`RandomForestClassifier`, 50t, d10)**: Trained via `left` join on all eligible video-days (`snapshot_date + H <= max_date`) to predict whether *any* trending video on day *t* stays trending on day *t + H* (horizon survival rates: **76.8%** at 1d, **61.0%** at 2d, **49.3%** at 3d, **33.6%** at 5d, **23.2%** at 7d).
2. **View-Count Growth Regression**: Forecasts `log1p(views[t+H]) - log1p(views[t])` across 4 Spark MLlib models — `RandomForestRegressor` (50t d10 & 80t d12), `GBTRegressor` (60 iter d6), and **Two-Regime GBT** (pairing a dedicated **Day-1 Cold-Start GBT** on 42 non-lag features with a **Day-2+ Trajectory GBT** on all 57 features).

### Key ML Engineering Guarantees (Verified in `tests/test_spark_forecast.py`)
- **Collision-free missing-value imputation**: Signed deltas/accelerations/movements (`rank_delta_prev`, `country_delta_prev`, `growth_prev`, `growth_prev2`, `growth_accel`, `avg_daily_move`, `avg_weekly_move`, `views_vs_ch_prior`) impute missing Day-1 values to **`0.0`** paired with explicit `has_prev` / `has_prev2` / `has_ch_hist` indicators (never `-1.0`, which collides with real 1-rank / 1-country drops). Strictly non-negative features use `-1.0`.
- **Non-overlapping multi-step velocities**: `growth_prev` measures `[t_prev, t]` and `growth_prev2` measures `[t_prev2, t_prev]`, making `growth_accel = growth_prev - growth_prev2` an exact second difference even when `gap_days > 1`.
- **Self-excluding, equal-video-weighted channel history**: Aggregates each prior video once (using its Day-1 `log_views` via `days_trending == 1`, eliminating the extra `first_seen` join) strictly before day *t*, subtracts the current video whenever `days_since_first > 0`, and applies Bayesian shrinkage (`m = 5`) toward the training-only global mean.
- **Cold-start post-publish velocity features**: Sub-day `age_hours` (using full 0–23h `publish_ts` precision), `views_per_hour_age`, `views_per_day_age`, `likes_per_day_age`, `comments_per_day_age`, `init_view_velocity`, and breakout ratio `views_vs_ch_prior`.
- **Collapsed BCP-47 base language vocabulary**: Fit strictly on training dates (`top 30`, rest → `"other"`).
- **Chronological 3-way split**: Train fit (`label_date < 2025-05-15`) · Conformal calibration (`2025-05-15 <= snapshot_date` and `label_date < 2025-08-01`) · Unseen future holdout test (`snapshot_date >= 2025-08-01`).

---

## 4. Model Evaluation Results

### Regression Benchmarks (`test >= 2025-08-01`)

| Horizon | Model | R² views | R² log views | R² growth | Median % error | P90 % error |
|---------|-------|----------|--------------|-----------|----------------|-------------|
| 1 day | No-change baseline | 0.9935 | 0.9518 | −0.4708 | 9.61% | 41.35% |
| 1 day | Constant-momentum baseline | −1.1589 | 0.9440 | −0.7078 | 4.03% | 50.68% |
| 1 day | Random Forest (50t, d10) | 0.9969 | 0.9858 | **0.5669** | 1.67% | 22.20% |
| 1 day | Random Forest (80t, d12) | 0.9969 | 0.9858 | 0.5657 | **1.59%** | **21.64%** |
| 1 day | GBTRegressor (60 iter, d6) | 0.9968 | 0.9856 | 0.5606 | 1.96% | 22.68% |
| 1 day | Two-Regime GBT (Cold+Traj) | **0.9970** | **0.9858** | 0.5663 | 1.69% | 22.25% |
| 3 days | No-change baseline | 0.9706 | 0.8767 | −0.7071 | 20.47% | 59.53% |
| 3 days | Constant-momentum baseline | −6.3601 | 0.7960 | −1.8242 | 14.11% | 105.55% |
| 3 days | Random Forest (50t, d10) | 0.9878 | 0.9696 | 0.5794 | 3.85% | 35.26% |
| 3 days | Random Forest (80t, d12) | **0.9880** | 0.9707 | 0.5949 | **3.73%** | **34.14%** |
| 3 days | GBTRegressor (60 iter, d6) | 0.9870 | 0.9702 | 0.5880 | 4.52% | 37.55% |
| 3 days | **Two-Regime GBT (Cold+Traj)** | 0.9877 | **0.9717** | **0.6080** | 4.02% | 35.06% |

### Coupled Persistence, IPCW & Split-Conformal Uncertainty

| Horizon | Persistence Train / Test | Base Rate | AUC-ROC | AUC-PR | Acc | IPCW R² growth | IPCW MdAPE | 90% Band (Day 2+ / Day 1) | Test Coverage |
|---------|--------------------------|-----------|---------|--------|-----|----------------|------------|---------------------------|---------------|
| **1 day** | 1,352,572 / 322,997 | 68.4% | **0.8119** | **0.8932** | **76.9%** | **0.5548** | **1.96%** | **±4.9%** / **±39.1%** | 82.0% (84.0% D2+ / 75.5% D1) |
| **3 days** | 1,347,109 / 317,180 | 42.0% | **0.8076** | **0.7530** | **73.2%** | **0.5865** | **5.13%** | **±12.8%** / **±82.2%** | 82.0% (83.1% D2+ / 77.3% D1) |

- **Expanding-Window GBT Temporal CV (3 folds across 2025)**:
  - 1-day: R² growth **0.687** (Jan–Apr, 1.08% MdAPE) → **0.650** (Apr–Jul, 1.09%) → **0.597** (Aug–Oct, 1.94%)
  - 3-day: R² growth **0.701** (Jan–Apr, 2.99% MdAPE) → **0.662** (Apr–Jul, 3.00%) → **0.593** (Aug–Oct, 4.71%)
  - Both rolling CV and the 82% vs. 90% empirical conformal coverage independently document the August 2025 YouTube trending turnover shift.
- **Fitted Spark `PipelineModel` persistence**: Best models and persistence classifiers are saved under `~/spark-env/data/models/` for batch scoring without retraining.

---

## 5. Interactive Dashboard (`app.py` & `dashboard_utils.py`)
- **Zero split-brain**: Unfiltered Overview KPIs, Country choropleth/rankings, Language rankings/scatter (both BCP-47 base & regional locales), Rank Tiers, Leaderboards, and Monthly trends read directly from exact **Full 4.26M Spark Parquet** artifacts (`artifacts/`), seamlessly switching to the video-cluster-stratified sample only when cross-filters are active (with clear source badges on every section).
- **Domain clarity**: Explicitly distinguishes worldwide cumulative views from domestic market scale using `Views per country reached`, `Local-only median views`, and the `Global-hit share vs. Median global views` scatter; excludes `'Unknown'` from named-language insight cards while disclosing untagged share transparently.
- **Native Streamlit + Plotly UX**: Click-to-filter charts (`on_select="rerun"`), URL query-param sync, multi-region side-by-side comparison, BCP-47 locale collapse toggle, daily rank-tier filter, month-range slider, YouTube watch links, CSV download, and a 4th **🔮 Forecast & Persistence** tab displaying all models, IPCW evaluation, and calibrated 90% conformal bands.

---

## 6. Automated Verification (`tests/`)
- `tests/test_dashboard.py` (6 tests): BCP-47 base-language collapsing, ISO-3 completeness across all `COUNTRY_NAMES`, formatters/NaN guards, legacy & enriched schema support, deduplicated view math, and multi-rerun Streamlit `AppTest` across all 4 tabs and interactive filters.
- `tests/test_spark_forecast.py` (5 tests): Bit-for-bit zero future leakage, non-overlapping `growth_prev2`/`growth_accel`, self-excluding equal-video-weighted channel history, collision-free signed imputation (`0.0` vs `-1.0`), train-only vocabulary/prior isolation, and Spark 4 ANSI edge-case safety.
