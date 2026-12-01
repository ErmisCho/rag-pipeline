"""Bronze: copy Gist's changed videos from Postgres into an append-only Delta table.

Incremental by Gist's `rev` change counter (a database sequence, bumped on every content write).
Bronze keeps raw history: each changed version of a video is one more row; silver picks the latest.
Re-running is safe: rows already in bronze (same id and rev) are never appended twice.
"""
import os

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

import spark as spark_session
from paths import table

# Explicit columns = a contract with Gist. A new Gist column is ignored until we add it here;
# a renamed one fails the run loudly instead of silently landing as nulls.
COLUMNS = (
    "id, video_id, is_short, title, channel, duration_seconds, "
    "transcript, transcript_source, transcript_language, transcript_machine, transcript_complete, "
    "transcript_updated_at, lesson, key_points, summary_provider, summary_model, prompt_version, "
    "summary_chunks, summary_updated_at, created_at, updated_at, deleted_at, listened_at, rev"
)

# Sequence numbers are taken before commit, so a slow transaction can commit a rev below the
# watermark after we've read past it. Re-reading the last OVERLAP revs catches it; the anti-join
# below drops what we already have.
# shortcut: misses a transaction that commits after more than OVERLAP newer changes; fine for one user.
OVERLAP = 1000


def watermark(spark: SparkSession, path: str) -> int:
    """Highest rev already in bronze (0 when empty). Read from the table itself, so it can't drift."""
    if not DeltaTable.isDeltaTable(spark, path):
        return 0
    return spark.read.format("delta").load(path).agg(F.max("rev")).first()[0] or 0


def read_changes(spark: SparkSession, jdbc_url: str, user: str, password: str, after_rev: int) -> DataFrame:
    """Rows with rev > after_rev. The filter runs inside Postgres, not in Spark."""
    query = f"(SELECT {COLUMNS} FROM videos WHERE rev > {int(after_rev)}) AS changed"
    return spark.read.jdbc(jdbc_url, query, properties={"user": user, "password": password, "driver": "org.postgresql.Driver"})


def append_new(spark: SparkSession, changes: DataFrame, path: str) -> int:
    """Append rows whose (id, rev) bronze doesn't have yet. Returns how many were appended."""
    if DeltaTable.isDeltaTable(spark, path):
        have = spark.read.format("delta").load(path).select("id", "rev")
        changes = changes.join(have, ["id", "rev"], "left_anti")
    new = changes.withColumn("_loaded_at", F.current_timestamp()).cache()
    count = new.count()
    if count:
        new.write.format("delta").mode("append").save(path)
    new.unpersist()
    return count


def run(spark: SparkSession, jdbc_url: str, user: str, password: str, path: str) -> int:
    start = max(0, watermark(spark, path) - OVERLAP)
    return append_new(spark, read_changes(spark, jdbc_url, user, password, start), path)


def main(s):
    path = os.environ.get("BRONZE_VIDEOS", table("bronze", "videos"))
    added = run(s, os.environ["GIST_JDBC_URL"], os.environ["GIST_DB_USER"], os.environ["GIST_DB_PASSWORD"], path)
    total = s.read.format("delta").load(path).count() if DeltaTable.isDeltaTable(s, path) else 0
    print(f"bronze.videos: appended {added}, total {total}")


if __name__ == "__main__":
    s = spark_session.session("bronze")
    try:
        main(s)
    finally:
        s.stop()
