"""Incremental embedding: unchanged chunks are never re-embedded; a changed rev swaps only that video."""
import gemini
import gold_vectors


class FakePinecone:
    def __init__(self):
        self.vectors, self.deleted = {}, []

    def upsert(self, vectors):
        self.vectors.update({v["id"]: v for v in vectors})

    def delete(self, ids):
        self.deleted += ids
        for i in ids:
            self.vectors.pop(i, None)


def setup(spark, tmp_path, monkeypatch):
    embedded = []

    def fake_embed(texts, task):
        embedded.extend(texts)
        return [[float(len(t))] * 3 for t in texts]

    monkeypatch.setattr(gemini, "embed", fake_embed)
    paths = [str(tmp_path / n) for n in ("videos", "chunks", "gold")]
    spark.createDataFrame([("a", "Title A", "ch"), ("b", "Title B", "ch")], "id string, title string, channel string") \
        .write.format("delta").save(paths[0])
    return embedded, paths


def write_chunks(spark, path, rows):
    spark.createDataFrame(rows, "video_id string, chunk_no int, text string, rev long").write.format("delta").mode("overwrite").save(path)


def test_rerun_embeds_nothing_and_changed_rev_replaces_only_that_video(spark, tmp_path, monkeypatch):
    embedded, (videos, chunks, gold) = setup(spark, tmp_path, monkeypatch)
    pc = FakePinecone()
    write_chunks(spark, chunks, [("a", 0, "a0", 1), ("a", 1, "a1", 1), ("a", 2, "a2", 1), ("b", 0, "b0", 1)])

    assert gold_vectors.run(spark, chunks, videos, gold, pc) == (4, 0, 4)
    assert set(pc.vectors) == {"a:0", "a:1", "a:2", "b:0"}
    assert pc.vectors["a:1"]["metadata"]["title"] == "Title A"

    embedded.clear()
    assert gold_vectors.run(spark, chunks, videos, gold, pc) == (0, 0, 4)  # (a) nothing new
    assert embedded == []

    write_chunks(spark, chunks, [("a", 0, "a0 edited", 2), ("b", 0, "b0", 1)])  # video a: new rev, 3 chunks -> 1
    assert gold_vectors.run(spark, chunks, videos, gold, pc) == (1, 3, 2)  # (b) only a re-embedded
    assert embedded == ["a0 edited"]
    assert sorted(pc.deleted) == ["a:1", "a:2"]  # a:0 is overwritten, not deleted
    assert set(pc.vectors) == {"a:0", "b:0"}
    assert pc.vectors["a:0"]["metadata"]["text"] == "a0 edited"
    assert {(r.video_id, r.rev) for r in spark.read.format("delta").load(gold).collect()} == {("a", 2), ("b", 1)}


class FlakyPinecone(FakePinecone):
    def __init__(self):
        super().__init__()
        self.fail_next_delete = False

    def delete(self, ids):
        if self.fail_next_delete:
            self.fail_next_delete = False
            raise OSError("pinecone unavailable")
        super().delete(ids)


def test_failed_pinecone_delete_is_retried_on_the_next_run(spark, tmp_path, monkeypatch):
    # Bug: Delta rows were removed before the Pinecone delete, so a failed delete left stale vectors forever.
    embedded, (videos, chunks, gold) = setup(spark, tmp_path, monkeypatch)
    pc = FlakyPinecone()
    write_chunks(spark, chunks, [("a", 0, "a0", 1), ("a", 1, "a1", 1), ("b", 0, "b0", 1)])
    gold_vectors.run(spark, chunks, videos, gold, pc)

    write_chunks(spark, chunks, [("a", 0, "a0 edited", 2)])  # a: new rev, a:1 gone; b removed
    pc.fail_next_delete = True
    try:
        gold_vectors.run(spark, chunks, videos, gold, pc)
        raise AssertionError("the failing delete should surface")
    except OSError:
        pass

    gold_vectors.run(spark, chunks, videos, gold, pc)
    assert sorted(pc.deleted) == ["a:1", "b:0"]
    assert set(pc.vectors) == {"a:0"}
    assert pc.vectors["a:0"]["metadata"]["text"] == "a0 edited"
    assert {(r.video_id, r.rev) for r in spark.read.format("delta").load(gold).collect()} == {("a", 2)}
