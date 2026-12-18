"""
PySpark unit tests verifying:
  - Strict temporal causality (zero future leakage)
  - Collision-free imputation (0.0 for signed deltas/accels vs -1.0 for non-negative lags)
  - Non-overlapping multi-step growth_prev2 & exact second-difference growth_accel
  - Self-excluding, equal-video-weighted channel history
  - Train-only base-language vocabulary & Bayesian channel prior isolation
  - Spark 4 ANSI edge-case safety (zero views, null likes/comments, future publish_ts)
"""
import math
from datetime import date, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spark_forecast import (
    NUMERIC_FEATURES,
    SIGNED_ZERO_FILL_FEATURES,
    apply_train_only_transforms,
    attach_horizon_labels,
    build_causal_features,
)
from spark_session import get_spark

PA_DAILY_SCHEMA = pa.schema([
    ("video_id", pa.string()),
    ("snapshot_date", pa.date32()),
    ("views", pa.int64()),
    ("likes", pa.int64()),
    ("comments", pa.int64()),
    ("n_countries", pa.int64()),
    ("best_rank", pa.int64()),
    ("worst_rank", pa.int64()),
    ("avg_rank", pa.float64()),
    ("rank_std", pa.float64()),
    ("avg_daily_move", pa.float64()),
    ("avg_weekly_move", pa.float64()),
    ("channel_id", pa.string()),
    ("channel_name", pa.string()),
    ("title", pa.string()),
    ("video_tags", pa.string()),
    ("description_len", pa.int32()),
    ("language_raw", pa.string()),
    ("publish_ts", pa.timestamp("us")),
    ("in_us", pa.float64()),
    ("in_in", pa.float64()),
    ("in_br", pa.float64()),
    ("in_gb", pa.float64()),
    ("in_jp", pa.float64()),
    ("in_kr", pa.float64()),
])


def _rows_to_spark(spark, tmp_path, name, rows):
    """Write synthetic rows via PyArrow Parquet so Spark reads purely in-JVM (fast on Windows)."""
    p = tmp_path / f"{name}.parquet"
    table = pa.Table.from_pylist(rows, schema=PA_DAILY_SCHEMA)
    pq.write_table(table, p)
    return spark.read.parquet(str(p))


@pytest.fixture(scope="module")
def spark():
    s = get_spark("yt_forecast_tests", driver_memory="2g", shuffle_partitions="4")
    yield s
    s.stop()


def _make_row(video_id, snap_date, views, likes=100, comments=10, n_countries=2,
              best_rank=5, channel_id="ch1", lang="en", title="Official Trailer!",
              pub_dt=datetime(2025, 1, 1, 12, 0)):
    return {
        "video_id": video_id,
        "snapshot_date": snap_date,
        "views": views,
        "likes": likes,
        "comments": comments,
        "n_countries": n_countries,
        "best_rank": best_rank,
        "worst_rank": best_rank + 5,
        "avg_rank": float(best_rank + 2),
        "rank_std": 1.5,
        "avg_daily_move": 2.0,
        "avg_weekly_move": 4.0,
        "channel_id": channel_id,
        "channel_name": f"Channel {channel_id}",
        "title": title,
        "video_tags": "music, official, hit",
        "description_len": 120,
        "language_raw": lang,
        "publish_ts": pub_dt,
        "in_us": 1.0,
        "in_in": 0.0,
        "in_br": 0.0,
        "in_gb": 1.0,
        "in_jp": 0.0,
        "in_kr": 0.0,
    }


def test_causal_features_have_zero_future_leakage(spark, tmp_path):
    """Mutating views/countries/ranks on day t+1 must not alter ANY feature on day <= t."""
    base_rows = [
        _make_row("v1", date(2025, 1, 2), views=10_000, likes=500, n_countries=1, best_rank=20),
        _make_row("v1", date(2025, 1, 3), views=30_000, likes=1_500, n_countries=3, best_rank=10),
        _make_row("v1", date(2025, 1, 4), views=80_000, likes=4_000, n_countries=5, best_rank=4),
        _make_row("v2", date(2025, 1, 4), views=50_000, likes=2_000, n_countries=2, best_rank=8),
    ]
    mutated_rows = [
        base_rows[0],
        base_rows[1],
        _make_row("v1", date(2025, 1, 4), views=99_999_999, likes=9_999_999, n_countries=90, best_rank=1),
        _make_row("v2", date(2025, 1, 4), views=88_888_888, likes=8_888_888, n_countries=80, best_rank=1),
    ]

    df_base = _rows_to_spark(spark, tmp_path, "base", base_rows)
    df_mut = _rows_to_spark(spark, tmp_path, "mut", mutated_rows)

    feat_base = (
        build_causal_features(df_base)
        .filter("snapshot_date <= DATE '2025-01-03'")
        .orderBy("video_id", "snapshot_date")
        .collect()
    )
    feat_mut = (
        build_causal_features(df_mut)
        .filter("snapshot_date <= DATE '2025-01-03'")
        .orderBy("video_id", "snapshot_date")
        .collect()
    )

    assert len(feat_base) == len(feat_mut) == 2
    check_cols = [c for c in NUMERIC_FEATURES if c not in ("ch_hist_mean", "views_vs_ch_prior")] + ["ch_hist_sum"]
    for rb, rm in zip(feat_base, feat_mut):
        for col_name in check_cols:
            vb, vm = rb[col_name], rm[col_name]
            if vb is None or vm is None:
                assert vb is None and vm is None, f"Leakage on {col_name}: {vb} != {vm}"
            else:
                assert vb == pytest.approx(vm, rel=1e-9, abs=1e-9), f"Leakage on {col_name}: {vb} != {vm}"


def test_non_overlapping_growth_prev2_and_exact_accel(spark, tmp_path):
    """growth_prev2 must measure [t_prev2, t_prev] (non-overlapping), even with uneven gaps."""
    rows = [
        _make_row("v1", date(2025, 1, 1), views=10_000),
        _make_row("v1", date(2025, 1, 3), views=40_000),   # 2-day gap: step2
        _make_row("v1", date(2025, 1, 4), views=60_000),   # 1-day gap: step1
    ]
    df = _rows_to_spark(spark, tmp_path, "steps", rows)
    res = build_causal_features(df).orderBy("snapshot_date").collect()

    day3 = res[2]
    expected_g1 = (math.log1p(60_000) - math.log1p(40_000)) / 1.0
    expected_g2 = (math.log1p(40_000) - math.log1p(10_000)) / 2.0
    assert day3["growth_prev"] == pytest.approx(expected_g1, rel=1e-9)
    assert day3["growth_prev2"] == pytest.approx(expected_g2, rel=1e-9)
    assert day3["growth_accel"] == pytest.approx(expected_g1 - expected_g2, rel=1e-9)
    assert day3["has_prev2"] == 1.0


def test_channel_history_excludes_self_and_weights_videos_equally(spark, tmp_path):
    """A video's own earlier snapshots must not enter its channel prior, and prior videos weight 1x each."""
    rows = [
        # v1 trends for 4 days on channel ch1
        _make_row("v1", date(2025, 1, 1), views=10_000, channel_id="ch1"),
        _make_row("v1", date(2025, 1, 2), views=20_000, channel_id="ch1"),
        _make_row("v1", date(2025, 1, 3), views=30_000, channel_id="ch1"),
        _make_row("v1", date(2025, 1, 4), views=40_000, channel_id="ch1"),
        # v2 debuts on day 2 with 100K views (only 1 day)
        _make_row("v2", date(2025, 1, 2), views=100_000, channel_id="ch1"),
        # v3 debuts on day 4 on ch1: should see v1 (Day-1=10K) + v2 (Day-1=100K) weighted 1x each
        _make_row("v3", date(2025, 1, 4), views=50_000, channel_id="ch1"),
    ]
    df = _rows_to_spark(spark, tmp_path, "ch_hist", rows)
    res = {(r["video_id"], r["snapshot_date"]): r for r in build_causal_features(df).collect()}

    # v1 on Day 2: only v1 appeared on Day 1 -> self-excluded -> 0 prior videos!
    assert res[("v1", date(2025, 1, 2))]["ch_hist_videos"] == 0.0
    assert res[("v1", date(2025, 1, 2))]["has_ch_hist"] == 0.0

    # v1 on Day 3: v2 debuted on Day 2 -> ONLY v2 counts (self excluded!)
    assert res[("v1", date(2025, 1, 3))]["ch_hist_videos"] == 1.0
    assert res[("v1", date(2025, 1, 3))]["ch_hist_sum"] == pytest.approx(math.log1p(100_000), rel=1e-9)

    # v3 on Day 4: sees both v1 (Day-1 = 10K) and v2 (Day-1 = 100K) weighted equally 1x each!
    assert res[("v3", date(2025, 1, 4))]["ch_hist_videos"] == 2.0
    expected_sum = math.log1p(10_000) + math.log1p(100_000)
    assert res[("v3", date(2025, 1, 4))]["ch_hist_sum"] == pytest.approx(expected_sum, rel=1e-9)


def test_no_sentinel_collision_and_train_only_isolation(spark, tmp_path):
    """Signed missing features must impute to 0.0 (never -1.0), and test data must not bleed into train."""
    rows_train = [
        _make_row("v1", date(2025, 1, 2), views=10_000, lang="en", best_rank=5, n_countries=3),
        # Day 2: drops 1 rank (rank_delta_prev = -1.0) and loses 1 country (country_delta_prev = -1.0)
        _make_row("v1", date(2025, 1, 3), views=20_000, lang="en", best_rank=6, n_countries=2),
        _make_row("v2", date(2025, 1, 2), views=15_000, lang="es", channel_id="ch2"),
        _make_row("v2", date(2025, 1, 3), views=30_000, lang="es", channel_id="ch2"),
    ]
    rows_test = [
        _make_row("v3", date(2025, 1, 10), views=500_000_000, lang="rare_lang", channel_id="ch3"),
        _make_row("v4", date(2025, 1, 10), views=500_000_000, lang="rare_lang", channel_id="ch4"),
        _make_row("v5", date(2025, 1, 10), views=500_000_000, lang="rare_lang", channel_id="ch5"),
    ]
    daily = _rows_to_spark(spark, tmp_path, "train_only", rows_train + rows_test)
    causal = build_causal_features(daily)
    labeled = attach_horizon_labels(causal, daily, horizon=1)

    tr_raw = labeled.filter("snapshot_date < DATE '2025-01-10'")
    te_raw = labeled.filter("snapshot_date >= DATE '2025-01-10'")
    tr, [te], top_langs, global_mean = apply_train_only_transforms(tr_raw, [te_raw], top_k_langs=2)

    assert "rare_lang" not in top_langs
    assert {r["language"] for r in te.select("language").collect()} == {"other"}
    assert global_mean < 12.0

    # Verify Day-1 missing signed deltas are imputed to 0.0 (not -1.0!), distinct from true -1.0 drop on Day 2
    v1_rows = {r["snapshot_date"]: r for r in tr.filter("video_id = 'v1'").collect()}
    day1 = v1_rows[date(2025, 1, 2)]
    day2 = v1_rows[date(2025, 1, 3)]
    assert day1["has_prev"] == 0.0
    assert day1["rank_delta_prev"] == 0.0
    assert day1["country_delta_prev"] == 0.0
    assert day1["growth_accel"] == 0.0
    assert day2["has_prev"] == 1.0
    assert day2["rank_delta_prev"] == -1.0
    assert day2["country_delta_prev"] == -1.0


def test_edge_cases_ansi_safe(spark, tmp_path):
    """Zero views, null likes/comments, empty title, and publish_ts > snapshot_date must not fail."""
    rows = [
        _make_row(
            "v_edge", date(2025, 1, 2), views=0, likes=None, comments=0,
            title="", pub_dt=datetime(2025, 1, 5, 0, 0),
        ),
        _make_row(
            "v_edge", date(2025, 1, 3), views=500, likes=0, comments=None,
            title="ALL CAPS?!", pub_dt=datetime(2025, 1, 5, 0, 0),
        ),
    ]
    daily = _rows_to_spark(spark, tmp_path, "edge", rows)
    causal = build_causal_features(daily)
    res = causal.orderBy("snapshot_date").collect()
    assert len(res) == 2
    assert res[0]["age_days"] == 0.0
    assert res[0]["age_hours"] >= 1.0
    assert res[0]["likes_hidden"] == 1.0
    assert res[0]["comments_disabled"] == 1.0
    assert res[0]["title_upper_ratio"] == 0.0
    assert res[1]["title_has_exclam_q"] == 1.0
