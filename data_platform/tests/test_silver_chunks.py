"""Chunking rules (pure Python) and the Spark rebuild (overwrite, not append)."""
import re

import silver_chunks
from silver_chunks import chunk

SENT = [f"Sentence number {i} says something useful about topic {i}." for i in range(60)]


def test_pieces_fit_and_consecutive_pieces_share_the_overlap_sentence():
    pieces = chunk(" ".join(SENT), size=200)
    assert len(pieces) > 3
    assert all(len(p) <= 200 for p in pieces)
    for a, b in zip(pieces, pieces[1:]):
        assert re.split(r"(?<=[.!?])\s+", a)[-1] == re.split(r"(?<=[.!?])\s+", b)[0]


def test_no_sentence_is_lost():
    pieces = chunk(" ".join(SENT), size=200)
    assert all(any(s in p for p in pieces) for s in SENT)


def test_empty_and_none_give_no_chunks():
    assert chunk("") == [] and chunk(None) == [] and chunk("   ") == []


def test_overlong_sentence_is_split_at_spaces_and_oversized_word_is_cut():
    words = " ".join(["word"] * 100)  # 499 chars, no sentence end
    pieces = chunk(words, size=100)
    assert len(pieces) > 1 and all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces).split() == words.split()
    assert [len(p) for p in chunk("x" * 250, size=100)] == [100, 100, 50]


def test_rebuild_writes_chunks_and_drops_a_removed_videos_chunks(spark, tmp_path):
    videos, out = str(tmp_path / "videos"), str(tmp_path / "chunks")
    long_text = " ".join(SENT)
    rows = [("a", long_text, 5), ("b", "Short one. Two.", 7)]
    spark.createDataFrame(rows, "id string, transcript string, rev long").write.format("delta").save(videos)

    n, v = silver_chunks.build(spark, videos, out)
    got = spark.read.format("delta").load(out)
    assert v == 2 and n == got.count()
    assert [(r.chunk_no, r.rev, r.text) for r in got.where("video_id = 'b'").collect()] == [(0, 7, "Short one. Two.")]
    a = sorted(r.chunk_no for r in got.where("video_id = 'a'").collect())
    assert len(a) == len(chunk(long_text)) and a == list(range(len(a)))

    spark.createDataFrame(rows[:1], "id string, transcript string, rev long").write.format("delta").mode("overwrite").save(videos)
    silver_chunks.build(spark, videos, out)
    assert spark.read.format("delta").load(out).where("video_id = 'b'").count() == 0
