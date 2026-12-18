"""
One-time conversion of the raw 5.5 GB CSV into Parquet for the Spark pipeline,
with single-pass corrupt-record routing and a compact JSON data-quality audit.

- Explicit schema (no inferSchema pass over 5.5 GB)
- multiLine + escape: descriptions contain newlines and doubled quotes
- Single-pass CSV scan: uses Spark's badRecordsPath instead of scanning the
  non-splittable multiLine CSV twice
- Normalizes the raw 'langauge' column typo to 'language'
- Drops unused 'thumbnail_url' and constant 'kind' ('youtube#video')
- Replaces 'description' with 'description_len' (saves ~80% of raw bytes)
- Sorts within partitions by (snapshot_date, video_id) for faster Parquet pruning

Usage:
  ~/spark-env/venv/Scripts/python.exe spark_prepare.py                     # full CSV -> Parquet
  ~/spark-env/venv/Scripts/python.exe spark_prepare.py --normalize-parquet # upgrade existing Parquet schema
  ~/spark-env/venv/Scripts/python.exe spark_prepare.py --validate-only     # audit existing Parquet
"""
import argparse
import json
import shutil
import time
from datetime import datetime, timezone

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType

from spark_session import get_spark, RAW_CSV, PARQUET_PATH, DATA_DIR, ARTIFACTS_DIR, language_col

SCHEMA = StructType([
    StructField("title", StringType()),
    StructField("channel_name", StringType()),
    StructField("daily_rank", LongType()),
    StructField("daily_movement", LongType()),
    StructField("weekly_movement", LongType()),
    StructField("snapshot_date", StringType()),
    StructField("country", StringType()),
    StructField("view_count", LongType()),
    StructField("like_count", LongType()),
    StructField("comment_count", LongType()),
    StructField("description", StringType()),
    StructField("thumbnail_url", StringType()),
    StructField("video_id", StringType()),
    StructField("channel_id", StringType()),
    StructField("video_tags", StringType()),
    StructField("kind", StringType()),
    StructField("publish_date", StringType()),
    StructField("langauge", StringType()),
])


def _count_bad_records(bad_dir):
    """Count corrupt record entries emitted by Spark's badRecordsPath (zero CSV rescan)."""
    if not bad_dir.exists():
        return 0
    total = 0
    for p in bad_dir.rglob("*"):
        if p.is_file() and p.name.startswith("part-"):
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                total += sum(1 for line in f if line.strip())
    return total


def validate_parquet(df, corrupt_rows=0):
    """Compute a data-quality summary over the prepared Parquet table."""
    lang_c = language_col(df)
    summary_row = df.agg(
        F.count("*").alias("total_rows"),
        F.countDistinct("video_id").alias("unique_videos"),
        F.countDistinct("channel_id").alias("unique_channels"),
        F.countDistinct("country").alias("unique_countries"),
        F.countDistinct(lang_c).alias("unique_languages"),
        F.min("snapshot_date").alias("min_snapshot_date"),
        F.max("snapshot_date").alias("max_snapshot_date"),
        F.min("publish_ts").alias("min_publish_ts"),
        F.max("publish_ts").alias("max_publish_ts"),
        F.sum((F.col("view_count") <= 0).cast("long")).alias("zero_or_neg_views"),
        F.sum((F.col("view_count") < 0).cast("long")).alias("neg_views"),
        F.sum((F.col("like_count") < 0).cast("long")).alias("neg_likes"),
        F.sum((F.col("comment_count") < 0).cast("long")).alias("neg_comments"),
        F.sum((F.col("daily_rank") < 1).cast("long")).alias("invalid_rank"),
    ).first().asDict()

    null_counts = df.select(
        [F.sum(F.col(c).isNull().cast("long")).alias(c) for c in df.columns]
    ).first().asDict()

    dup_keys = (
        df.groupBy("video_id", "snapshot_date", "country")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parquet_path": str(PARQUET_PATH),
        "total_rows": int(summary_row["total_rows"]),
        "corrupt_rows": int(corrupt_rows),
        "unique_videos": int(summary_row["unique_videos"]),
        "unique_channels": int(summary_row["unique_channels"]),
        "unique_countries": int(summary_row["unique_countries"]),
        "unique_languages": int(summary_row["unique_languages"]),
        "min_snapshot_date": str(summary_row["min_snapshot_date"]),
        "max_snapshot_date": str(summary_row["max_snapshot_date"]),
        "min_publish_date": str(summary_row["min_publish_ts"])[:10] if summary_row["min_publish_ts"] else None,
        "max_publish_date": str(summary_row["max_publish_ts"])[:10] if summary_row["max_publish_ts"] else None,
        "schema_columns": list(df.columns),
        "quality_checks": {
            "zero_or_neg_views": int(summary_row["zero_or_neg_views"] or 0),
            "neg_views": int(summary_row["neg_views"] or 0),
            "neg_likes": int(summary_row["neg_likes"] or 0),
            "neg_comments": int(summary_row["neg_comments"] or 0),
            "invalid_rank": int(summary_row["invalid_rank"] or 0),
            "duplicate_video_day_country_keys": int(dup_keys),
            "non_zero_null_counts": {k: int(v) for k, v in null_counts.items() if v},
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Convert raw YouTube trending CSV to Parquet and validate.")
    ap.add_argument("--validate-only", action="store_true",
                    help="Skip CSV ingestion and run data-quality validation on existing Parquet.")
    ap.add_argument("--normalize-parquet", action="store_true",
                    help="Upgrade existing Parquet in-place: rename langauge->language, drop constant kind, sort.")
    ap.add_argument("--partitions", type=int, default=48, help="Output Parquet partition count.")
    args = ap.parse_args()

    t0 = time.time()
    spark = get_spark("yt_prepare")
    corrupt_rows = 0

    try:
        if args.normalize_parquet:
            cur = spark.read.parquet(str(PARQUET_PATH))
            if "langauge" in cur.columns:
                cur = cur.withColumnRenamed("langauge", "language")
            if "kind" in cur.columns:
                cur = cur.drop("kind")
            tmp_path = DATA_DIR / "trending_normalized_tmp.parquet"
            (
                cur.repartition(args.partitions, "snapshot_date")
                .sortWithinPartitions("snapshot_date", "video_id")
                .write.mode("overwrite")
                .parquet(str(tmp_path))
            )
            backup_path = DATA_DIR / "trending_old_backup.parquet"
            if backup_path.exists():
                shutil.rmtree(backup_path)
            PARQUET_PATH.rename(backup_path)
            tmp_path.rename(PARQUET_PATH)
            shutil.rmtree(backup_path, ignore_errors=True)
            print("Normalized Parquet schema (language renamed, constant kind dropped, sorted).")
        elif not args.validate_only:
            bad_dir = DATA_DIR / "bad_records_prepare"
            if bad_dir.exists():
                shutil.rmtree(bad_dir)

            # Single-pass CSV ingestion: badRecordsPath routes corrupt rows without rescanning 5.5 GB
            raw = spark.read.csv(
                str(RAW_CSV), header=True, schema=SCHEMA,
                multiLine=True, escape='"', encoding="UTF-8",
                badRecordsPath=str(bad_dir),
            )

            df = (
                raw.drop("thumbnail_url", "kind")
                .withColumnRenamed("langauge", "language")
                .withColumn("description_len", F.coalesce(F.length("description"), F.lit(0)))
                .drop("description")
                .withColumn("snapshot_date", F.to_date("snapshot_date"))
                .withColumn("publish_ts", F.to_timestamp("publish_date", "yyyy-MM-dd HH:mm:ssXXX"))
                .drop("publish_date")
            )

            # multiLine reading is single-threaded; spread rows out and sort for Parquet min/max stats
            (
                df.repartition(args.partitions, "snapshot_date")
                .sortWithinPartitions("snapshot_date", "video_id")
                .write.mode("overwrite")
                .parquet(str(PARQUET_PATH))
            )
            corrupt_rows = _count_bad_records(bad_dir)
            if corrupt_rows:
                print(f"WARNING: {corrupt_rows:,} corrupt CSV rows routed to {bad_dir}")

        out = spark.read.parquet(str(PARQUET_PATH))
        report = validate_parquet(out, corrupt_rows=corrupt_rows)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = ARTIFACTS_DIR / "ingestion_quality.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(f"Rows validated: {report['total_rows']:,} "
              f"({report['unique_videos']:,} videos, {report['unique_countries']} countries)")
        print(f"Date range:     {report['min_snapshot_date']} to {report['max_snapshot_date']}")
        print(f"Quality checks: {report['quality_checks']}")
        print(f"Audit written:  {out_path}")
        print(f"Done in {time.time() - t0:,.0f}s")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
