"""Gold chunk embeddings: one Gemini vector per silver chunk, kept in Delta and mirrored to Pinecone.

Incremental: only (video_id, rev, chunk_no) not yet embedded are sent to Gemini. Rows whose video/rev
is gone from silver.chunks are deleted from Pinecone, then from Delta (MERGE). Each batch is upserted to
Pinecone before it is written to Delta, so a crash re-embeds that batch instead of losing it.
"""
import json
import os
import sys
import urllib.error
import urllib.request

from delta.tables import DeltaTable
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, FloatType, StructField, StructType

import gemini
import spark as spark_session
from paths import table

INDEX = "gist-videos"
BATCH = 100  # one Gemini call per step; the free tier allows ~1000 texts/day, so a 429 must keep earlier batches
KEYS = ["video_id", "rev", "chunk_no"]


class Pinecone:
    """Plain REST. PINECONE_CONTROL / PINECONE_HOST point at Pinecone Local instead of the cloud."""

    def __init__(self, key):
        self.key = key
        self.control = os.environ.get("PINECONE_CONTROL", "https://api.pinecone.io")
        host = self._call(f"{self.control}/indexes/{INDEX}", allow_404=True)
        if host is None:
            spec = {"serverless": {"cloud": "aws", "region": "us-east-1"}}
            self._call(f"{self.control}/indexes", {"name": INDEX, "dimension": gemini.DIM, "metric": "cosine", "spec": spec})
            host = self._call(f"{self.control}/indexes/{INDEX}")
        self.host = os.environ.get("PINECONE_HOST") or f"https://{host['host']}"

    def _call(self, url, body=None, allow_404=False):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                    method="POST" if body is not None else "GET",
                                    headers={"Api-Key": self.key, "X-Pinecone-API-Version": "2025-10",
                                             "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            if allow_404 and e.code == 404:
                return None
            raise

    def upsert(self, vectors):
        for i in range(0, len(vectors), 100):
            self._call(f"{self.host}/vectors/upsert", {"vectors": vectors[i:i + 100]})

    def delete(self, ids):
        for i in range(0, len(ids), 1000):
            self._call(f"{self.host}/vectors/delete", {"ids": ids[i:i + 1000]})


def _id(video_id, chunk_no):
    return f"{video_id}:{chunk_no}"


def _vector(row, vec, meta):
    title, channel = meta.get(row.video_id, (None, None))
    return {"id": _id(row.video_id, row.chunk_no), "values": vec,
            "metadata": {"video_id": row.video_id, "title": title or "", "channel": channel or "",
                         "chunk_no": row.chunk_no, "text": row.text[:1000]}}


def run(spark, chunks_path, videos_path, out_path, pc=None, resync=False):
    silver = spark.read.format("delta").load(chunks_path)
    meta = {r.id: (r.title, r.channel) for r in spark.read.format("delta").load(videos_path).select("id", "title", "channel").collect()}
    exists = DeltaTable.isDeltaTable(spark, out_path)
    if exists:
        gold = spark.read.format("delta").load(out_path)
        removed = gold.join(silver, KEYS, "left_anti").select("video_id", "chunk_no").collect()
        new = silver.join(gold.select(*KEYS), KEYS, "left_anti")
    else:
        removed, new = [], silver
    # shortcut: new rows are collected to the driver; fine for ~10k chunks, use mapInPandas or a stream past ~1M.
    rows = new.orderBy("video_id", "chunk_no").collect()

    # a changed video keeps ids for chunk_no it still has (upserted over below); only ids that vanished are deleted
    stale = [_id(r.video_id, r.chunk_no) for r in removed]
    still_live = {_id(r.video_id, r.chunk_no) for r in rows}
    stale = [i for i in stale if i not in still_live]
    # Pinecone first: if it fails, the Delta rows stay, so the next run finds the same stale ids and retries
    if pc and stale:
        pc.delete(stale)
    if removed:
        DeltaTable.forPath(spark, out_path).alias("t").merge(silver.select(*KEYS).alias("s"), " AND ".join(f"t.{k} = s.{k}" for k in KEYS)) \
            .whenNotMatchedBySourceDelete().execute()

    schema = StructType(silver.schema.fields + [StructField("embedding", ArrayType(FloatType()))])
    upserted = 0
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        vecs = gemini.embed([r.text for r in batch], "RETRIEVAL_DOCUMENT")
        if pc:
            pc.upsert([_vector(r, v, meta) for r, v in zip(batch, vecs)])
            upserted += len(batch)
        spark.createDataFrame([(*[r[c] for c in silver.columns], v) for r, v in zip(batch, vecs)], schema) \
            .write.format("delta").mode("append").save(out_path)
        print(f"  embedded {min(i + BATCH, len(rows))}/{len(rows)}", flush=True)

    total = spark.read.format("delta").load(out_path).count() if DeltaTable.isDeltaTable(spark, out_path) else 0
    if pc and resync:  # e.g. rows were embedded while PINECONE_API_KEY was unset
        full = spark.read.format("delta").load(out_path).collect()
        pc.upsert([_vector(r, list(r.embedding), meta) for r in full])
        upserted = len(full)
    sync = f"pinecone upserted {upserted}, deleted {len(stale) if pc else 0}" if pc else "pinecone: skipped (no PINECONE_API_KEY)"
    print(f"gold.chunk_embeddings: embedded {len(rows)}, removed {len(removed)}, total {total}; {sync}")
    return len(rows), len(removed), total


def main(s, resync=False):
    lake = os.environ.get("LAKE", "/app/data/lake")
    key = gemini.secret("PINECONE_API_KEY") if os.environ.get("KEY_VAULT_URL") or os.environ.get("PINECONE_API_KEY") else None
    run(s, table("silver", "chunks", f"{lake}/silver"), table("silver", "videos", f"{lake}/silver"),
        table("gold", "chunk_embeddings", f"{lake}/gold"), Pinecone(key) if key else None, resync=resync)


if __name__ == "__main__":
    s = spark_session.session("gold_vectors")
    try:
        main(s, resync="--resync" in sys.argv)
    finally:
        s.stop()
