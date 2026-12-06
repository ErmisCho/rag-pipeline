"""Gold job against a tiny silver table in tmp, with Gemini replaced by deterministic fakes."""
from datetime import datetime
from types import SimpleNamespace

import pytest
from delta.tables import DeltaTable

import gemini
import gold

SCHEMA = ("id string, title string, channel string, duration_seconds int, is_short boolean, lesson string, "
          "key_points array<string>, created_at timestamp, listened_at timestamp, rev long, _loaded_at timestamp")
T0 = datetime(2026, 11, 1)
T1 = datetime(2026, 11, 2)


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


def video(id, day, kind, loaded=T0, channel="ch"):
    return (id, f"{kind} {id}", channel, 60, False, "lesson", ["point"],
            datetime.fromisoformat(day + "T12:00:00"), None, 1, loaded)


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    # Two clean clusters: titles starting "alpha" and "beta".
    monkeypatch.setattr(gemini, "embed", lambda texts, task: [[1.0, 0.0] if t.startswith("alpha") else [0.0, 1.0] for t in texts])
    monkeypatch.setattr(gemini, "generate", lambda prompt: "Alpha Things" if "alpha" in prompt else "Beta Things")


def add(spark, tmp_path, rows):
    spark.createDataFrame(rows, SCHEMA).write.format("delta").mode("append").save(str(tmp_path / "silver"))


def go(spark, tmp_path, every=30):
    return gold.run(spark, str(tmp_path / "silver"), str(tmp_path / "gold"), k=2, every=every)


def table(spark, tmp_path, name):
    return spark.read.format("delta").load(str(tmp_path / "gold" / name))


def test_rerunning_without_silver_changes_leaves_facts_unchanged(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("a2", "2026-10-01", "alpha"), video("b1", "2026-10-02", "beta")])
    assert "processed 3 videos" in go(spark, tmp_path)
    before = table(spark, tmp_path, "fact_video_added").orderBy("video_id").collect()
    again = go(spark, tmp_path)
    assert "processed 0 videos" in again and "facts total 3" in again and "videos embedded 0" in again
    assert table(spark, tmp_path, "fact_video_added").orderBy("video_id").collect() == before


def test_changed_video_updates_existing_fact(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("b1", "2026-10-02", "beta")])
    go(spark, tmp_path)
    silver = DeltaTable.forPath(spark, str(tmp_path / "silver"))
    silver.update("id = 'a1'", {"rev": "2", "listened_at": "TIMESTAMP '2026-11-02 00:00:00'",
                                "_loaded_at": "TIMESTAMP '2026-11-02 00:00:00'"})
    result = go(spark, tmp_path)
    assert "processed 1 videos" in result and "videos embedded 1" in result
    facts = table(spark, tmp_path, "fact_video_added").orderBy("video_id").collect()
    assert [(r.video_id, r.date_key, r.listened) for r in facts] == [
        ("a1", 20261001, True), ("b1", 20261002, False),
    ]


def test_batch_cap_resumes_within_the_same_silver_load(spark, tmp_path, monkeypatch):
    monkeypatch.setenv("GOLD_MAX_BATCH", "2")
    add(spark, tmp_path, [video("b1", "2026-10-01", "beta", T1), video("z1", "2026-10-02", "beta"),
                         video("a1", "2026-10-03", "alpha", T1)])
    first = go(spark, tmp_path)
    assert "processed 2 videos" in first and "videos embedded 2" in first
    assert {r.video_id for r in table(spark, tmp_path, "fact_video_added").collect()} == {"a1", "z1"}
    second = go(spark, tmp_path)
    assert "processed 1 videos" in second and "videos embedded 1" in second
    assert {r.video_id for r in table(spark, tmp_path, "fact_video_added").collect()} == {"a1", "b1", "z1"}


def test_batch_cap_keeps_channel_referenced_by_pending_fact(spark, tmp_path, monkeypatch):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"),
                         video("b1", "2026-10-02", "beta", channel="Old channel")])
    go(spark, tmp_path)
    silver = DeltaTable.forPath(spark, str(tmp_path / "silver"))
    silver.update(set={"rev": "2", "_loaded_at": "TIMESTAMP '2026-11-02 00:00:00'"})
    silver.update("id = 'b1'", {"channel": "'New channel'"})
    monkeypatch.setenv("GOLD_MAX_BATCH", "1")

    assert "processed 1 videos" in go(spark, tmp_path)
    facts = table(spark, tmp_path, "fact_video_added").where("video_id = 'b1'")
    channels = table(spark, tmp_path, "dim_channel")
    assert [row.channel for row in facts.join(channels, "channel_key").collect()] == ["Old channel"]

    assert "processed 1 videos" in go(spark, tmp_path)
    facts = table(spark, tmp_path, "fact_video_added").where("video_id = 'b1'")
    channels = table(spark, tmp_path, "dim_channel")
    assert [row.channel for row in facts.join(channels, "channel_key").collect()] == ["New channel"]
    assert not channels.where("channel = 'Old channel'").take(1)


def test_video_deleted_from_silver_is_removed_from_facts(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("b1", "2026-10-02", "beta")])
    go(spark, tmp_path)
    DeltaTable.forPath(spark, str(tmp_path / "silver")).delete("id = 'a1'")
    assert "facts total 1" in go(spark, tmp_path)
    assert [r.video_id for r in table(spark, tmp_path, "fact_video_added").collect()] == ["b1"]


def test_retrain_at_threshold_keeps_old_topic_versions(spark, tmp_path):
    add(spark, tmp_path, [video("a1", "2026-10-01", "alpha"), video("b1", "2026-10-01", "beta")])
    assert "topics v1 (retrained: yes)" in go(spark, tmp_path, every=2)
    add(spark, tmp_path, [video("a2", "2026-10-02", "alpha", T1)])
    assert "topics v1 (retrained: no)" in go(spark, tmp_path, every=2)
    add(spark, tmp_path, [video("b2", "2026-10-03", "beta", datetime(2026, 11, 3))])
    assert "topics v2 (retrained: yes)" in go(spark, tmp_path, every=2)
    topics = {(r.topic_version, r.is_current) for r in table(spark, tmp_path, "dim_topic").collect()}
    assert topics == {(1, False), (2, True)}
    assert table(spark, tmp_path, "topic_models").count() == 2
    # every fact row, also from earlier days, points at the v2 topics
    assert {r.topic_key // 1000 for r in table(spark, tmp_path, "fact_video_added").collect()} == {2}


def test_october_query_returns_top_topic(spark, tmp_path):
    add(spark, tmp_path, [video(f"a{i}", "2026-10-05", "alpha") for i in range(3)] + [video("b0", "2026-10-06", "beta")]
        + [video(f"n{i}", "2026-11-05", "beta") for i in range(5)])
    go(spark, tmp_path)
    gold.views(spark, str(tmp_path / "gold"))
    rows = spark.sql(gold.TOP_TOPICS_SQL, year=2026, month=10).collect()
    assert [(r.topic, r.videos) for r in rows] == [("Alpha Things", 3), ("Beta Things", 1)]
