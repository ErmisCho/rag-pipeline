"""Gold job against a tiny silver table in tmp, with Gemini replaced by deterministic fakes."""
from datetime import datetime
from types import SimpleNamespace

import pytest

import gemini
import gold

SCHEMA = ("id string, title string, channel string, duration_seconds int, is_short boolean, lesson string, "
          "key_points array<string>, created_at timestamp, listened_at timestamp, rev long")


def test_topic_name_uses_nearest_titles_and_retries_duplicates(monkeypatch):
    rows = [SimpleNamespace(title=f"title {i}", embedding=[float(9 - i)]) for i in range(10)]
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "Existing Name" if len(prompts) == 1 else "Fresh Name"

    monkeypatch.setattr(gemini, "generate", generate)
    assert gold.name_topic(rows, [0.0], {"existing name"}) == "Fresh Name"
    assert all(f"- title {i}" in prompts[0] for i in range(2, 10))
    assert "- title 0" not in prompts[0] and "- title 1" not in prompts[0]
    assert "10" in prompts[0]
    assert "existing name" in prompts[1].lower()
    monkeypatch.setattr(gemini, "generate", lambda prompt: "Existing Name")
    assert gold.name_topic(rows, [0.0], {"existing name", "existing name 2"}) == "Existing Name 3"


def video(id, day, kind):
    return (id, f"{kind} {id}", "ch", 60, False, "lesson", ["point"], datetime.fromisoformat(day + "T12:00:00"), None, 1)


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    # Two clean clusters: titles starting "alpha" and "beta".
    monkeypatch.setattr(gemini, "embed", lambda texts, task: [[1.0, 0.0] if t.startswith("alpha") else [0.0, 1.0] for t in texts])
    monkeypatch.setattr(gemini, "generate", lambda prompt: "Alpha Things" if "alpha" in prompt else "Beta Things")


def add(spark, tmp_path, rows):
    spark.createDataFrame(rows, SCHEMA).write.format("delta").mode("append").save(str(tmp_path / "silver"))


def go(spark, tmp_path, day, every=30):
    return gold.run(spark, day, str(tmp_path / "silver"), str(tmp_path / "gold"), k=2, every=every)


def table(spark, tmp_path, name):
    return spark.read.format("delta").load(str(tmp_path / "gold" / name))


def test_rerunning_a_day_is_idempotent_and_leaves_other_days(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("a2", "2026-10-01", "alpha"), video("b1", "2026-10-02", "beta")])
    go(spark, tmp_path, "2026-10-02")
    go(spark, tmp_path, "2026-10-01")
    again = go(spark, tmp_path, "2026-10-01")
    assert "facts 2" in again and "videos embedded 0" in again
    assert table(spark, tmp_path, "fact_video_added").count() == 3


def test_retrain_at_threshold_keeps_old_topic_versions(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("b1", "2026-10-01", "beta")])
    assert "topics v1 (retrained: yes)" in go(spark, tmp_path, "2026-10-01", every=2)
    add(spark, tmp_path, [video("a2", "2026-10-02", "alpha")])
    assert "topics v1 (retrained: no)" in go(spark, tmp_path, "2026-10-02", every=2)
    add(spark, tmp_path, [video("b2", "2026-10-03", "beta")])
    assert "topics v2 (retrained: yes)" in go(spark, tmp_path, "2026-10-03", every=2)
    topics = {(r.topic_version, r.is_current) for r in table(spark, tmp_path, "dim_topic").collect()}
    assert topics == {(1, False), (2, True)}
    assert table(spark, tmp_path, "topic_models").count() == 2
    # every fact row, also from earlier days, points at the v2 topics
    assert {r.topic_key // 1000 for r in table(spark, tmp_path, "fact_video_added").collect()} == {2}


def test_october_query_returns_top_topic(spark, tmp_path):
    add(spark, tmp_path, [video(f"a{i}", "2026-10-05", "alpha") for i in range(3)] + [video("b0", "2026-10-06", "beta")]
        + [video(f"n{i}", "2026-11-05", "beta") for i in range(5)])
    for day in ("2026-10-05", "2026-10-06", "2026-11-05"):
        go(spark, tmp_path, day)
    gold.views(spark, str(tmp_path / "gold"))
    rows = spark.sql(gold.TOP_TOPICS_SQL, year=2026, month=10).collect()
    assert [(r.topic, r.videos) for r in rows] == [("Alpha Things", 3), ("Beta Things", 1)]
