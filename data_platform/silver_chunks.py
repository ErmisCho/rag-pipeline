"""Silver chunks: split each live video's transcript into ~1,000-character pieces for embedding.

Pieces hold whole sentences; the last sentence of a piece is repeated at the start of the next one,
so a thought cut at a boundary is still whole in one piece. Each chunk carries its video's `rev`,
so the embedding job can re-embed only videos that changed.
Full rebuild every run: one atomic Delta overwrite, so chunks of deleted videos disappear by themselves.
"""
import os
import re
import sys

from delta.tables import DeltaTable
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType

import spark as spark_session
from paths import table

SIZE = 1000
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_long(sentence: str, size: int) -> list[str]:
    """Cut an over-long sentence at spaces; a word longer than size is cut hard."""
    parts, cur = [], ""
    for word in sentence.split(" "):
        while len(word) > size:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(word[:size])
            word = word[size:]
        if cur and len(cur) + 1 + len(word) > size:
            parts.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    return parts + [cur] if cur else parts


def chunk(text: str, size: int = SIZE) -> list[str]:
    if not text or not text.strip():
        return []
    sentences = []
    for s in SENTENCE_END.split(text.strip()):
        sentences.extend([s] if len(s) <= size else _split_long(s, size))
    pieces, cur = [], [sentences[0]]
    for s in sentences[1:]:
        if len(" ".join(cur)) + 1 + len(s) <= size:
            cur.append(s)
            continue
        pieces.append(" ".join(cur))
        # overlap: repeat the last sentence, unless that would push the new piece past the limit
        cur = [cur[-1], s] if len(cur[-1]) + 1 + len(s) <= size else [s]
    pieces.append(" ".join(cur))
    return pieces


# Python UDF ships rows to Python; fine at this size, a Scala UDF or built-ins would avoid it at scale.
chunk_udf = F.udf(chunk, ArrayType(StringType()))


def build(spark: SparkSession, videos_path: str, chunks_path: str) -> tuple[int, int]:
    videos = spark.read.format("delta").load(videos_path)
    chunks = (
        videos.select("id", "rev", F.posexplode(chunk_udf("transcript")).alias("chunk_no", "text"))
        .select(F.col("id").alias("video_id"), F.col("chunk_no").cast("int"), "text", "rev")
    )
    # shortcut: full rebuild is fine at ~5k chunks; switch to incremental (by rev) past ~100k videos.
    chunks.write.format("delta").mode("overwrite").save(chunks_path)
    return spark.read.format("delta").load(chunks_path).count(), videos.count()


def main(s):
    videos_path = os.environ.get("SILVER_VIDEOS", table("silver", "videos"))
    chunks_path = os.environ.get("SILVER_CHUNKS", table("silver", "chunks"))
    if not DeltaTable.isDeltaTable(s, videos_path):
        print(f"silver.videos not found at {videos_path}; run the Scala silver job first")
        sys.exit(1)
    n, v = build(s, videos_path, chunks_path)
    print(f"silver.chunks: {n} chunks from {v} videos")


if __name__ == "__main__":
    s = spark_session.session("silver_chunks")
    try:
        main(s)
    finally:
        s.stop()
