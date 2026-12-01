"""Integration test: the real job against a throwaway Postgres (TEST_JDBC_URL), never Gist's own DB."""
import os

import pytest

import bronze

URL = os.environ.get("TEST_JDBC_URL")
USER, PASSWORD = "test", "test"
pytestmark = pytest.mark.skipif(not URL, reason="TEST_JDBC_URL not set (run via docker compose)")

# The columns bronze reads, with Gist's types (gist-desktop migrations 001 + 003/004).
SCHEMA = """
DROP TABLE IF EXISTS videos; DROP SEQUENCE IF EXISTS change_seq;
CREATE SEQUENCE change_seq;
CREATE TABLE videos (
  id uuid PRIMARY KEY, video_id text NOT NULL UNIQUE, is_short boolean NOT NULL DEFAULT false,
  title text, channel text, duration_seconds integer,
  transcript text, transcript_source text, transcript_language text, transcript_machine boolean,
  transcript_complete boolean, transcript_updated_at timestamptz,
  lesson text, key_points text[], summary_provider text, summary_model text, prompt_version text,
  summary_chunks integer, summary_updated_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  deleted_at timestamptz, listened_at timestamptz,
  rev bigint NOT NULL DEFAULT nextval('change_seq'));
INSERT INTO videos (id, video_id, title, key_points) VALUES
  ('00000000-0000-0000-0000-000000000001', 'aaaaaaaaaaa', 'One',   ARRAY['p1','p2']),
  ('00000000-0000-0000-0000-000000000002', 'bbbbbbbbbbb', 'Two',   NULL),
  ('00000000-0000-0000-0000-000000000003', 'ccccccccccc', 'Three', ARRAY['p3']);
"""


def execute(spark, sql):
    """Run SQL in the test DB through the JVM's JDBC driver (no extra Python driver needed)."""
    # The driver jar is on Spark's class loader, which DriverManager doesn't search: use the driver directly.
    props = spark._jvm.java.util.Properties()
    props.setProperty("user", USER)
    props.setProperty("password", PASSWORD)
    conn = spark._jvm.org.postgresql.Driver().connect(URL, props)
    try:
        conn.createStatement().execute(sql)
    finally:
        conn.close()


def test_running_twice_gives_the_same_rows_and_a_change_adds_one(spark, tmp_path):
    path = str(tmp_path / "videos")
    execute(spark, SCHEMA)

    assert bronze.run(spark, URL, USER, PASSWORD, path) == 3
    assert bronze.run(spark, URL, USER, PASSWORD, path) == 0
    table = spark.read.format("delta").load(path)
    assert table.count() == 3
    assert table.where("video_id = 'aaaaaaaaaaa'").first().key_points == ["p1", "p2"]  # text[] survives

    execute(spark, "UPDATE videos SET title = 'Two v2', rev = nextval('change_seq') WHERE video_id = 'bbbbbbbbbbb'")
    assert bronze.run(spark, URL, USER, PASSWORD, path) == 1
    assert spark.read.format("delta").load(path).count() == 4
