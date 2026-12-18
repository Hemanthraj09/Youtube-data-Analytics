"""
Export full-dataset Spark aggregates and a video-cluster-stratified sample for
the Streamlit dashboard.

Reads the 4.26M-row Parquet table produced by spark_prepare.py and writes:
  - artifacts/pipeline_summary.json  (exact full-dataset KPIs & scope metadata)
  - artifacts/agg_country.csv        (exact per-country metrics, global vs. local share,
                                      spread-normalized views & local-only median views)
  - artifacts/agg_language.csv       (exact per-regional-locale metrics)
  - artifacts/agg_base_language.csv  (exact collapsed BCP-47 base-language metrics)
  - artifacts/agg_rank_tier.csv      (exact daily rank-band views, engagement & time-to-trend)
  - artifacts/agg_monthly.csv        (exact monthly trending activity by snapshot_date)
  - artifacts/agg_top_videos.csv     (top 200 unique videos with true global reach)
  - artifacts/agg_top_channels.csv   (top 100 channels grouped by channel_id, latest name)
  - yt_trending_sample.csv           (~42K video-cluster-stratified sample across all 113
                                      countries, avoiding row-level global-hit inclusion bias)

Usage:
  ~/spark-env/venv/Scripts/python.exe spark_export_dashboard.py [--target-sample 42500]
"""
import argparse
import json
import time
from datetime import datetime, timezone

from pyspark.sql import Window
from pyspark.sql import functions as F

from spark_session import (
    ARTIFACTS_DIR,
    PARQUET_PATH,
    SAMPLE_CSV_PATH,
    base_language_expr,
    get_spark,
    language_col,
)

MIN_VIEW_THRESHOLD = 5000


def prepare_dashboard_frame(spark):
    """Load Parquet and normalize columns/metrics for dashboard aggregation."""
    raw = spark.read.parquet(str(PARQUET_PATH))
    lang_c = language_col(raw)
    raw_rows = raw.count()

    df = (
        raw.withColumn("language", F.coalesce(F.col(lang_c), F.lit("Unknown")))
        .withColumn("base_language", base_language_expr(lang_c))
        .withColumn("country", F.coalesce(F.col("country"), F.lit("Unknown")))
        .withColumn("like_count", F.coalesce(F.col("like_count"), F.lit(0)))
        .withColumn("comment_count", F.coalesce(F.col("comment_count"), F.lit(0)))
        .withColumn(
            "engagement_rate",
            F.when(
                F.col("view_count") > 0,
                F.least(
                    F.greatest(
                        (F.col("like_count") + F.col("comment_count")) / F.col("view_count") * 100.0,
                        F.lit(0.0),
                    ),
                    F.lit(100.0),
                ),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "time_to_trend_days",
            F.when(
                F.col("publish_ts").isNotNull() & F.col("snapshot_date").isNotNull(),
                F.greatest(F.datediff("snapshot_date", F.to_date("publish_ts")), F.lit(0)),
            ),
        )
        .filter(F.col("view_count") > MIN_VIEW_THRESHOLD)
    )
    return df, raw_rows


def _export_language_agg(df, col_name, out_path):
    lv = df.groupBy(col_name, "video_id").agg(F.max("view_count").alias("v_max"))
    l_dedup = lv.groupBy(col_name).agg(F.sum("v_max").alias("dedup_total_views"))

    agg = (
        df.groupBy(col_name)
        .agg(
            F.count("*").alias("trending_entries"),
            F.countDistinct("video_id").alias("unique_videos"),
            F.countDistinct("country").alias("countries_reached"),
            F.percentile_approx("view_count", 0.5, 1000).alias("median_views"),
            F.percentile_approx("engagement_rate", 0.5, 1000).alias("median_engagement"),
            F.percentile_approx("daily_rank", 0.5, 1000).alias("median_rank"),
            F.percentile_approx("time_to_trend_days", 0.5, 1000).alias("median_time_to_trend"),
        )
        .join(l_dedup, on=col_name, how="left")
        .orderBy(F.desc("dedup_total_views"))
    )
    agg.toPandas().to_csv(out_path, index=False)


def export_all(spark, target_sample=42500, seed=42):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, raw_rows = prepare_dashboard_frame(spark)
    df = df.cache()

    filtered_rows = df.count()

    # Global per-video roll-up across all 4.26M rows (prevents double-counting views across countries/days)
    video_global = (
        df.groupBy("video_id")
        .agg(
            F.max_by("title", "snapshot_date").alias("title"),
            F.max_by("channel_name", "snapshot_date").alias("channel_name"),
            F.max("channel_id").alias("channel_id"),
            F.max("language").alias("language"),
            F.max("base_language").alias("base_language"),
            F.max("view_count").alias("max_views"),
            F.percentile_approx("engagement_rate", 0.5, 500).alias("median_engagement"),
            F.countDistinct("country").alias("global_countries"),
            F.countDistinct("snapshot_date").alias("video_days_trending"),
            F.min("daily_rank").alias("best_rank"),
            F.min("snapshot_date").alias("first_snapshot_date"),
            F.min("publish_ts").alias("publish_ts"),
        )
        .cache()
    )

    # Enrich each row with its video's true global reach, duration, and spread-normalized views
    reach_lookup = video_global.select("video_id", "global_countries", "video_days_trending")
    enriched = (
        df.join(reach_lookup, on="video_id", how="left")
        .withColumn("views_per_country", F.col("view_count") / F.greatest(F.col("global_countries"), F.lit(1)))
    )

    # 1. Exact per-country aggregates (with spread-normalized & local-only median views)
    country_video = df.groupBy("country", "video_id").agg(F.max("view_count").alias("v_max"))
    country_dedup_views = country_video.groupBy("country").agg(F.sum("v_max").alias("dedup_total_views"))
    country_local = (
        enriched.filter(F.col("global_countries") == 1)
        .groupBy("country")
        .agg(F.percentile_approx("view_count", 0.5, 500).alias("local_median_views"))
    )

    agg_country = (
        enriched.groupBy("country")
        .agg(
            F.count("*").alias("trending_entries"),
            F.countDistinct("video_id").alias("unique_videos"),
            F.percentile_approx("view_count", 0.5, 1000).alias("median_views"),
            F.percentile_approx("views_per_country", 0.5, 1000).alias("median_views_per_country"),
            F.percentile_approx("engagement_rate", 0.5, 1000).alias("median_engagement"),
            F.percentile_approx("daily_rank", 0.5, 1000).alias("median_rank"),
            F.percentile_approx("time_to_trend_days", 0.5, 1000).alias("median_time_to_trend"),
            (F.avg((F.col("global_countries") >= 5).cast("double")) * 100.0).alias("global_hit_share"),
            (F.avg((F.col("global_countries") == 1).cast("double")) * 100.0).alias("local_only_share"),
        )
        .join(country_dedup_views, on="country", how="left")
        .join(country_local, on="country", how="left")
        .orderBy(F.desc("median_views"))
    )
    agg_country.toPandas().to_csv(ARTIFACTS_DIR / "agg_country.csv", index=False)

    # 2. Exact per-language aggregates (both regional locales and collapsed BCP-47 base languages)
    _export_language_agg(df, "language", ARTIFACTS_DIR / "agg_language.csv")
    _export_language_agg(df, "base_language", ARTIFACTS_DIR / "agg_base_language.csv")

    # 3. Exact daily rank-band aggregates
    agg_rank = (
        df.filter(F.col("daily_rank").isNotNull())
        .withColumn(
            "rank_band",
            F.when(F.col("daily_rank") == 1, F.lit("#1"))
            .when(F.col("daily_rank") <= 5, F.lit("#2–5"))
            .when(F.col("daily_rank") <= 10, F.lit("#6–10"))
            .when(F.col("daily_rank") <= 25, F.lit("#11–25"))
            .otherwise(F.lit("#26–50")),
        )
        .withColumn(
            "band_order",
            F.when(F.col("daily_rank") == 1, F.lit(1))
            .when(F.col("daily_rank") <= 5, F.lit(2))
            .when(F.col("daily_rank") <= 10, F.lit(3))
            .when(F.col("daily_rank") <= 25, F.lit(4))
            .otherwise(F.lit(5)),
        )
        .groupBy("band_order", "rank_band")
        .agg(
            F.count("*").alias("entries"),
            F.countDistinct("video_id").alias("unique_videos"),
            F.percentile_approx("view_count", 0.5, 1000).alias("median_views"),
            F.percentile_approx("engagement_rate", 0.5, 1000).alias("engagement"),
            F.percentile_approx("time_to_trend_days", 0.5, 1000).alias("median_ttt"),
        )
        .orderBy("band_order")
        .drop("band_order")
    )
    agg_rank.toPandas().to_csv(ARTIFACTS_DIR / "agg_rank_tier.csv", index=False)

    # 4. Exact monthly aggregates by snapshot_date (when videos actually trended)
    agg_monthly = (
        df.filter(F.col("snapshot_date").isNotNull())
        .withColumn("snapshot_month", F.date_format("snapshot_date", "yyyy-MM"))
        .groupBy("snapshot_month")
        .agg(
            F.count("*").alias("trending_entries"),
            F.countDistinct("video_id").alias("unique_videos"),
            F.percentile_approx("view_count", 0.5, 1000).alias("median_views"),
            F.percentile_approx("engagement_rate", 0.5, 1000).alias("median_engagement"),
            F.percentile_approx("time_to_trend_days", 0.5, 1000).alias("median_time_to_trend"),
        )
        .orderBy("snapshot_month")
    )
    agg_monthly.toPandas().to_csv(ARTIFACTS_DIR / "agg_monthly.csv", index=False)

    # 5. Top 200 unique videos globally (full 4.26M dataset)
    agg_top_videos = (
        video_global.orderBy(F.desc("max_views"))
        .limit(200)
        .withColumn("publish_date", F.date_format("publish_ts", "yyyy-MM-dd"))
        .withColumn("first_snapshot_date", F.date_format("first_snapshot_date", "yyyy-MM-dd"))
        .select(
            "video_id", "title", "channel_id", "channel_name", "language", "base_language",
            "max_views", "median_engagement", "global_countries", "video_days_trending",
            "best_rank", "first_snapshot_date", "publish_date",
        )
    )
    agg_top_videos.toPandas().to_csv(ARTIFACTS_DIR / "agg_top_videos.csv", index=False)

    # 6. Top 100 channels globally — grouped by channel_id (avoids name collisions/renames)
    ch_video = (
        df.filter(F.col("channel_id").isNotNull())
        .groupBy("channel_id", "video_id")
        .agg(F.max("view_count").alias("v_max"))
    )
    ch_dedup = ch_video.groupBy("channel_id").agg(F.sum("v_max").alias("dedup_total_views"))
    agg_top_channels = (
        df.filter(F.col("channel_id").isNotNull())
        .groupBy("channel_id")
        .agg(
            F.max_by("channel_name", "snapshot_date").alias("channel_name"),
            F.count("*").alias("trending_entries"),
            F.countDistinct("video_id").alias("unique_videos"),
            F.countDistinct("country").alias("countries_reached"),
            F.percentile_approx("view_count", 0.5, 1000).alias("median_views"),
            F.percentile_approx("engagement_rate", 0.5, 1000).alias("median_engagement"),
            F.min("daily_rank").alias("best_rank"),
        )
        .join(ch_dedup, on="channel_id", how="left")
        .orderBy(F.desc("dedup_total_views"))
        .limit(100)
    )
    agg_top_channels.toPandas().to_csv(ARTIFACTS_DIR / "agg_top_channels.csv", index=False)

    # 7. Video-cluster-stratified sample (eliminates 50x row-level inclusion bias against local hits)
    # Assign each unique video its primary country (most entries, tie-broken by best rank)
    vid_ctry = (
        df.groupBy("video_id", "country")
        .agg(F.count("*").alias("c_rows"), F.min("daily_rank").alias("c_rank"))
    )
    w_prim = Window.partitionBy("video_id").orderBy(F.desc("c_rows"), F.asc("c_rank"), F.asc("country"))
    vid_primary = (
        vid_ctry.withColumn("rn", F.row_number().over(w_prim))
        .filter(F.col("rn") == 1)
        .select("video_id", F.col("country").alias("primary_country"))
    )
    # Sample ~1% of unique video_ids per primary country (min 20 videos/country) and keep all their rows
    n_unique_vids = video_global.count()
    avg_rows_per_vid = max(filtered_rows / max(n_unique_vids, 1), 1.0)
    base_vid_frac = min(1.0, (target_sample / avg_rows_per_vid) / max(n_unique_vids, 1))
    prim_counts = {
        r["primary_country"]: r["cnt"]
        for r in vid_primary.groupBy("primary_country").agg(F.count("*").alias("cnt")).collect()
    }
    vid_fractions = {
        c: min(1.0, max(base_vid_frac, 18.0 / max(cnt, 1)))
        for c, cnt in prim_counts.items()
    }
    sampled_vids = vid_primary.sampleBy("primary_country", fractions=vid_fractions, seed=seed).select("video_id")

    sampled = (
        enriched.join(F.broadcast(sampled_vids), on="video_id", how="inner")
        .withColumn("publish_date", F.date_format("publish_ts", "yyyy-MM-dd HH:mm:ss+00:00"))
        .withColumn("snapshot_date", F.date_format("snapshot_date", "yyyy-MM-dd"))
        .select(
            "video_id",
            "title",
            "channel_id",
            "channel_name",
            "daily_rank",
            "daily_movement",
            "weekly_movement",
            "snapshot_date",
            "country",
            "view_count",
            "like_count",
            "comment_count",
            "publish_date",
            "language",
            "base_language",
            "global_countries",
            "video_days_trending",
        )
    )
    sample_pdf = sampled.toPandas()
    sample_pdf.to_csv(SAMPLE_CSV_PATH, index=False)

    # 8. Exact full-dataset summary JSON
    stats_row = df.agg(
        F.countDistinct("video_id").alias("unique_videos"),
        F.countDistinct("channel_id").alias("unique_channels"),
        F.countDistinct("country").alias("unique_countries"),
        F.countDistinct("language").alias("unique_languages"),
        F.countDistinct("base_language").alias("unique_base_languages"),
        F.min("snapshot_date").alias("min_snapshot_date"),
        F.max("snapshot_date").alias("max_snapshot_date"),
        F.min("publish_ts").alias("min_publish_ts"),
        F.max("publish_ts").alias("max_publish_ts"),
        F.percentile_approx("view_count", 0.5, 2000).alias("median_views"),
        F.percentile_approx("engagement_rate", 0.5, 2000).alias("median_engagement"),
        F.percentile_approx("daily_rank", 0.5, 2000).alias("median_rank"),
        F.percentile_approx("time_to_trend_days", 0.5, 2000).alias("median_time_to_trend_days"),
    ).first().asDict()
    dedup_total_views = video_global.agg(F.sum("max_views")).first()[0]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_view_threshold": MIN_VIEW_THRESHOLD,
        "sampling_method": "video_id_cluster_stratified_by_primary_country",
        "raw_rows": int(raw_rows),
        "filtered_rows": int(filtered_rows),
        "sample_rows": int(len(sample_pdf)),
        "sample_unique_videos": int(sample_pdf["video_id"].nunique()),
        "unique_videos": int(stats_row["unique_videos"]),
        "unique_channels": int(stats_row["unique_channels"]),
        "unique_countries": int(stats_row["unique_countries"]),
        "unique_languages": int(stats_row["unique_languages"]),
        "unique_base_languages": int(stats_row["unique_base_languages"]),
        "dedup_total_views": int(dedup_total_views or 0),
        "median_views": float(stats_row["median_views"] or 0),
        "median_engagement": float(stats_row["median_engagement"] or 0),
        "median_rank": float(stats_row["median_rank"] or 0),
        "median_time_to_trend_days": float(stats_row["median_time_to_trend_days"] or 0),
        "min_snapshot_date": str(stats_row["min_snapshot_date"]),
        "max_snapshot_date": str(stats_row["max_snapshot_date"]),
        "min_publish_date": str(stats_row["min_publish_ts"])[:10] if stats_row["min_publish_ts"] else None,
        "max_publish_date": str(stats_row["max_publish_ts"])[:10] if stats_row["max_publish_ts"] else None,
    }
    (ARTIFACTS_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    video_global.unpersist()
    df.unpersist()
    return summary


def main():
    ap = argparse.ArgumentParser(description="Export full-dataset Spark aggregates and cluster-stratified sample.")
    ap.add_argument("--target-sample", type=int, default=42500, help="Approximate row count for yt_trending_sample.csv")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for video-cluster stratified sampling")
    args = ap.parse_args()

    t0 = time.time()
    spark = get_spark("yt_export_dashboard")
    try:
        summary = export_all(spark, target_sample=args.target_sample, seed=args.seed)
        print(f"Exported full-dataset aggregates ({summary['filtered_rows']:,} filtered / {summary['raw_rows']:,} raw rows)")
        print(f"Unique videos: {summary['unique_videos']:,} | Dedup views: {summary['dedup_total_views']:,}")
        print(f"Video-cluster sample written to {SAMPLE_CSV_PATH} "
              f"({summary['sample_rows']:,} rows, {summary['sample_unique_videos']:,} unique videos)")
        print(f"Artifacts written to {ARTIFACTS_DIR} in {time.time() - t0:,.1f}s")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
