"""
Shared SparkSession setup for the local Spark scripts.

Expects a self-contained Spark environment folder (default: ~/spark-env, override
with SPARK_ENV_DIR) holding:
  jre/            portable Java 17 runtime
  hadoop/bin/     winutils.exe + hadoop.dll (needed on Windows to write files)
  data/           Parquet copy of the dataset, models, and other Spark outputs
Variables already set in the environment (JAVA_HOME, HADOOP_HOME,
SPARK_DRIVER_MEMORY, SPARK_SHUFFLE_PARTITIONS) take precedence.
"""
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ENV_DIR = Path(os.environ.get("SPARK_ENV_DIR", Path.home() / "spark-env"))
DATA_DIR = ENV_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
RAW_CSV = PROJECT_DIR / "trending_yt_videos_113_countries.csv"
PARQUET_PATH = DATA_DIR / "trending.parquet"
SAMPLE_CSV_PATH = PROJECT_DIR / "yt_trending_sample.csv"


def _configure_env():
    if (ENV_DIR / "jre").is_dir():
        os.environ.setdefault("JAVA_HOME", str(ENV_DIR / "jre"))
    hadoop_bin = ENV_DIR / "hadoop" / "bin"
    if hadoop_bin.is_dir():
        os.environ.setdefault("HADOOP_HOME", str(ENV_DIR / "hadoop"))
        # hadoop.dll is found through PATH / java.library.path
        os.environ["PATH"] = str(hadoop_bin) + os.pathsep + os.environ.get("PATH", "")
    # Spark rejects hostnames containing underscores (e.g. "ACER_16")
    os.environ.setdefault("SPARK_LOCAL_HOSTNAME", "localhost")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)


def language_col(df):
    """Return the language column name, supporting both normalized and legacy raw Parquet."""
    if "language" in df.columns:
        return "language"
    if "langauge" in df.columns:
        return "langauge"
    raise KeyError(f"Neither 'language' nor 'langauge' found in columns: {df.columns}")


def base_language_expr(col_name="language"):
    """Spark SQL expression collapsing BCP-47 regional locales (e.g. en-US -> en) to base language."""
    from pyspark.sql import functions as F

    raw = F.trim(F.coalesce(F.col(col_name), F.lit("Unknown")))
    prefix = F.lower(F.split(raw, "-").getItem(0))
    return (
        F.when((raw == "") | (raw == "Unknown") | (prefix == "und"), F.lit("Unknown"))
        .when(prefix == "fil", F.lit("tl"))
        .when(prefix == "iw", F.lit("he"))
        .otherwise(prefix)
    )


def get_spark(app_name, driver_memory=None, shuffle_partitions=None):
    _configure_env()
    from pyspark.sql import SparkSession

    mem = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "10g")
    parts = str(shuffle_partitions or os.environ.get("SPARK_SHUFFLE_PARTITIONS", "48"))

    master = os.environ.get("SPARK_MASTER", "local[*]")
    builder = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.memory", mem)
        .config("spark.sql.shuffle.partitions", parts)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.local.dir", str(ENV_DIR / "tmp"))
    )
    hadoop_bin = ENV_DIR / "hadoop" / "bin"
    if hadoop_bin.is_dir():
        # Forward slashes: backslashes are stripped when Spark parses Java options
        builder = builder.config("spark.driver.extraJavaOptions", f"-Djava.library.path={hadoop_bin.as_posix()}")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
