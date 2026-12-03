"""Runs the real silver job (the jar) with spark-submit against a small bronze table in tmp."""
import os
import subprocess
from datetime import datetime

import pytest

JAR = "/opt/silver/silver-videos.jar"
SCHEMA = (
    "id string, video_id string, is_short boolean, title string, channel string, duration_seconds int, "
    "transcript string, transcript_source string, transcript_language string, transcript_machine boolean, "
    "transcript_complete boolean, transcript_updated_at timestamp, lesson string, key_points array<string>, "
    "summary_provider string, summary_model string, prompt_version string, summary_chunks int, "
    "summary_updated_at timestamp, created_at timestamp, updated_at timestamp, deleted_at timestamp, "
    "listened_at timestamp, rev long, _loaded_at timestamp"
)
T0 = datetime(2026, 1, 1)


def row(id, rev, title="Title", transcript="hello [Music]  world", deleted=False, loaded=T0):
    return (id, "v" + id, False, title, "ch", 60, transcript, "yt", "en", False, True, T0, "l", ["k"],
            "p", "m", "1", 1, T0, T0, T0, T0 if deleted else None, None, rev, loaded)


def run_job(tmp_path, bronze_rows, spark):
    bronze = tmp_path / "bronze"
    spark.createDataFrame(bronze_rows, SCHEMA).write.format("delta").mode("append").save(str(bronze))
    return run_again(tmp_path)


def run_again(tmp_path):
    env = {**os.environ, "BRONZE_VIDEOS": str(tmp_path / "bronze"), "SILVER_VIDEOS": str(tmp_path / "silver"),
           "SILVER_REJECTED": str(tmp_path / "rejected")}
    return subprocess.run(
        ["spark-submit", "--master", "local[2]", "--packages", "io.delta:delta-spark_2.13:4.2.0",
         "--conf", "spark.sql.extensions=io.delta.sql.DeltaSparkSessionExtension",
         "--conf", "spark.sql.catalog.spark_catalog=org.apache.spark.sql.delta.catalog.DeltaCatalog",
         "--conf", "spark.ui.enabled=false", "--class", "gist.SilverVideos", JAR],
        env=env, capture_output=True, text=True)


def silver(spark, tmp_path):
    return {r.id: r for r in spark.read.format("delta").load(str(tmp_path / "silver")).collect()}


def summary(proc):
    return next(l for l in proc.stdout.splitlines() if l.startswith("silver.videos:"))


def test_newest_version_wins_and_transcript_is_cleaned(spark, tmp_path):
    p = run_job(tmp_path, [row("a", 1, title="old"), row("a", 2, title="  new  "), row("b", 1)], spark)
    assert p.returncode == 0, p.stderr[-500:]
    s = silver(spark, tmp_path)
    assert s["a"].rev == 2 and s["a"].title == "new"
    assert s["b"].transcript == "hello world"
    assert "deleted_at" not in s["a"].asDict()


def test_tombstone_removes_video_and_rerun_changes_nothing(spark, tmp_path):
    run_job(tmp_path, [row("a", 1), row("b", 1)], spark)
    spark.createDataFrame([row("a", 2, deleted=True, loaded=datetime(2026, 2, 1))], SCHEMA) \
        .write.format("delta").mode("append").save(str(tmp_path / "bronze"))
    p = run_again(tmp_path)
    assert p.returncode == 0, p.stderr[-500:]
    assert set(silver(spark, tmp_path)) == {"b"}
    assert summary(p) == "silver.videos: merged 0, deleted 1, rejected 0, total 1"
    again = run_again(tmp_path)
    assert summary(again) == "silver.videos: merged 0, deleted 0, rejected 0, total 1", again.stdout[-500:]


def test_one_bad_of_thirty_is_rejected_and_rest_merged(spark, tmp_path):
    rows = [row(str(i), 1) for i in range(29)] + [row("bad", 1, title="  ")]
    p = run_job(tmp_path, rows, spark)
    assert p.returncode == 0, p.stderr[-500:]
    assert summary(p) == "silver.videos: merged 29, deleted 0, rejected 1, total 29 (title empty: 1)"
    rejected = spark.read.format("delta").load(str(tmp_path / "rejected")).collect()
    assert [(r.id, r.reason) for r in rejected] == [("bad", "title empty")]
    run_again(tmp_path)  # re-run must not duplicate the rejected row
    assert spark.read.format("delta").load(str(tmp_path / "rejected")).count() == 1


def test_mostly_bad_run_keeps_going_and_groups_reasons(spark, tmp_path):
    rows = [row("ok", 1)] + [row(f"t{i}", 1, title="") for i in range(3)] + [row(f"e{i}", 1, transcript=" [Music] ") for i in range(2)]
    p = run_job(tmp_path, rows, spark)
    assert p.returncode == 0, p.stderr[-500:]
    assert summary(p) == "silver.videos: merged 1, deleted 0, rejected 5, total 1 (complete transcript empty: 2, title empty: 3)"
