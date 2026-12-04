"""Gold layer: a small star schema over silver.videos, plus topics found by clustering video embeddings.

Tables under GOLD (Delta):
  fact_video_added  one row per video, on the day it was added (created_at, UTC)
  dim_date, dim_channel, dim_topic
  video_embeddings  (id, rev, embedding): only videos whose (id, rev) is new get embedded (Gemini)
  topic_models      training log: version, trained_at, k, n_videos
  _state            last processed silver load timestamp and video id
  _models/topics/v{n}  the saved Spark MLlib KMeans models

`python gold.py` merges the oldest pending silver changes, up to GOLD_MAX_BATCH videos per run.
Topics are retrained (KMeans, K=TOPIC_K) when none exist or TOPIC_RETRAIN_EVERY videos were added since the last
training. A retrain creates a new topic version, names the clusters with Gemini, keeps old dim_topic rows with
is_current=false and re-assigns every fact row. Between retrains new videos use the saved current model.
"""
import argparse
import os
from datetime import datetime, timezone

from delta.tables import DeltaTable
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.functions import array_to_vector
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import gemini
import spark as spark_session
from paths import table, model as model_path

MAX_BATCH = 2000
TOPIC_SCHEMA = ("topic_key int, topic_version int, cluster_id int, name string, "
                "is_current boolean, trained_at timestamp")

# What did I watch most in October? One query on the star schema (run with spark.sql(TOP_TOPICS_SQL, year=2026, month=10)):
TOP_TOPICS_SQL = """
SELECT t.name AS topic, COUNT(*) AS videos
FROM fact_video_added f
JOIN dim_date d ON d.date_key = f.date_key
JOIN dim_topic t ON t.topic_key = f.topic_key AND t.is_current
WHERE d.year = {year} AND d.month = {month}
GROUP BY t.name
ORDER BY videos DESC
"""


def _read(spark, root, name):
    return spark.read.format("delta").load(table("gold", name, root))


def _exists(spark, root, name):
    return DeltaTable.isDeltaTable(spark, table("gold", name, root))


def _write(df, root, name, mode="append"):
    df.write.format("delta").mode(mode).save(table("gold", name, root))


def views(spark, root):
    """Register the gold tables as SQL views so TOP_TOPICS_SQL runs as written."""
    for name in ("fact_video_added", "dim_date", "dim_channel", "dim_topic"):
        _read(spark, root, name).createOrReplaceTempView(name)


def embed_new(spark, videos, root):
    """Embed videos whose (id, rev) is not in video_embeddings yet; returns how many."""
    text = F.concat_ws("\n", "title", "lesson", F.concat_ws("\n", "key_points")).alias("text")
    todo = videos.select("id", "rev", text)
    if _exists(spark, root, "video_embeddings"):
        todo = todo.join(_read(spark, root, "video_embeddings").select("id", "rev"), ["id", "rev"], "left_anti")
    rows = todo.collect()  # shortcut: driver-side batch is fine for hundreds of videos, use mapInPandas past ~50k
    if not rows:
        return 0
    for i in range(0, len(rows), 25):  # small saved batches: a rate-limit failure keeps the progress, the re-run resumes
        batch = rows[i:i + 25]
        vectors = gemini.embed([r.text for r in batch], "CLUSTERING")
        new = spark.createDataFrame([(r.id, r.rev, [float(x) for x in v]) for r, v in zip(batch, vectors)],
                                    "id string, rev long, embedding array<float>")
        if _exists(spark, root, "video_embeddings"):  # a changed video replaces its old embedding
            (DeltaTable.forPath(spark, table("gold", "video_embeddings", root)).alias("e").merge(new.alias("n"), "e.id = n.id")
             .whenMatchedUpdateAll().whenNotMatchedInsertAll().execute())
        else:
            _write(new, root, "video_embeddings")
    return len(rows)


def assign(model, embeddings, version):
    """(video id, topic_key) for every embedding; topic_key = version * 1000 + cluster_id."""
    feats = embeddings.select("id", array_to_vector("embedding").alias("features"))
    return model.transform(feats).select("id", (F.lit(version * 1000) + F.col("prediction")).cast("int").alias("topic_key"))


def name_topic(rows, center, used):
    sample = sorted(rows, key=lambda r: sum((x - y) ** 2 for x, y in zip(r.embedding, center)))[:8]
    prompt = (f"These {len(rows)} videos belong to one topic. Give a 2-4 word name that covers ALL "
              "the given titles, using plain words and no quotes. Reply with the name only.\n"
              + "\n".join(f"- {r.title}" for r in sample))
    name = gemini.generate(prompt).strip(" \"'*.")
    if name.casefold() in {n.casefold() for n in used}:
        name = gemini.generate(prompt + "\nAlready-used names: " + ", ".join(sorted(used))
                               + "\nChoose a different name.").strip(" \"'*.")
    base = name
    suffix = 2
    while name.casefold() in {n.casefold() for n in used}:
        name = f"{base} {suffix}"
        suffix += 1
    return name


def retrain(spark, videos, root, k, version):
    emb = _read(spark, root, "video_embeddings")
    n = emb.count()
    feats = emb.select("id", array_to_vector("embedding").alias("features"))
    model = KMeans(k=min(k, n), seed=42, featuresCol="features").fit(feats)
    model.write().overwrite().save(model_path(f"topics/v{version}", root))
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    titles = (assign(model, emb, version).join(emb.select("id", "embedding"), "id")
              .join(videos.select("id", "title"), "id").orderBy("id").collect())
    centers = model.clusterCenters()
    topics = []
    used = set()
    for c, center in enumerate(centers):
        rows = [r for r in titles if r.topic_key == version * 1000 + c]
        name = name_topic(rows, center, used)
        used.add(name)
        topics.append((version * 1000 + c, version, c, name, True, now))
    topic_rows = spark.createDataFrame(topics, TOPIC_SCHEMA)
    if _exists(spark, root, "dim_topic"):
        (DeltaTable.forPath(spark, table("gold", "dim_topic", root)).alias("t")
         .merge(topic_rows.alias("s"), "t.topic_key = s.topic_key")
         .whenMatchedUpdateAll().whenNotMatchedInsertAll()
         .whenNotMatchedBySourceUpdate(condition="t.is_current", set={"is_current": "false"}).execute())
    else:
        _write(topic_rows, root, "dim_topic")
    if _exists(spark, root, "fact_video_added"):  # every video moves to the new topics
        (DeltaTable.forPath(spark, table("gold", "fact_video_added", root)).alias("f")
         .merge(assign(model, emb, version).alias("a"), "f.video_id = a.id")
         .whenMatchedUpdate(set={"topic_key": "a.topic_key"}).execute())
    _write(spark.createDataFrame([(version, now, len(centers), n)],
                                 "version int, trained_at timestamp, k int, n_videos long"), root, "topic_models")
    return model


def channel_key(col):
    # shortcut: 32-bit hash as key, collisions are possible but unlikely under ~10k channels; use a mapping table beyond that.
    return F.hash(F.coalesce(col, F.lit("unknown")))


def build_dims(videos, facts, root):
    dates = videos.select(F.to_date("created_at").alias("date")).union(
        facts.select(F.to_date(F.col("date_key").cast("string"), "yyyyMMdd").alias("date")))
    bounds = dates.agg(F.min("date").alias("lo"), F.max("date").alias("hi"))
    days = bounds.select(F.explode(F.sequence("lo", "hi")).alias("date"))
    _write(days.select(F.date_format("date", "yyyyMMdd").cast("int").alias("date_key"), "date",
                       F.year("date").alias("year"), F.month("date").alias("month"),
                       F.date_format("date", "MMMM").alias("month_name"), F.weekofyear("date").alias("iso_week"),
                       F.date_format("date", "EEEE").alias("weekday")), root, "dim_date", "overwrite")
    channels = videos.select(channel_key(F.col("channel")).alias("channel_key"),
                             F.coalesce("channel", F.lit("unknown")).alias("channel")).distinct()
    spark = videos.sparkSession
    if _exists(spark, root, "dim_channel"):
        # A capped batch can leave facts pointing at channels that Silver has already replaced.
        previous = _read(spark, root, "dim_channel")
        retained = (previous.join(facts.select("channel_key"), "channel_key", "left_semi")
                    .join(channels.select("channel_key"), "channel_key", "left_anti"))
        channels = channels.unionByName(retained)
    _write(channels, root, "dim_channel", "overwrite")


def run(spark: SparkSession, silver: str, root: str, k: int = 12, every: int = 30) -> str:
    max_batch = int(os.environ.get("GOLD_MAX_BATCH", MAX_BATCH))
    if max_batch < 1:
        raise ValueError("GOLD_MAX_BATCH must be positive")
    videos = spark.read.format("delta").load(silver)
    pending = videos
    if _exists(spark, root, "_state"):
        cursor = _read(spark, root, "_state").first()
        loaded_at = F.timestamp_micros(F.lit(cursor.loaded_us))
        # A bronze load can share a timestamp across multiple silver rows.
        pending = videos.filter((F.col("_loaded_at") > loaded_at) |
                                ((F.col("_loaded_at") == loaded_at) & (F.col("id") > cursor.id)))
    batch = pending.orderBy("_loaded_at", "id").limit(max_batch)
    changes = batch.select(F.unix_micros("_loaded_at").alias("loaded_us"), "id").collect()
    embedded = embed_new(spark, batch, root) if changes else 0
    embeddings = _read(spark, root, "video_embeddings") if _exists(spark, root, "video_embeddings") else None
    total = embeddings.count() if embeddings is not None else 0
    last = (_read(spark, root, "topic_models").orderBy(F.desc("version")).first()
            if _exists(spark, root, "topic_models") else None)
    # KMeans needs at least two videos to train the first version.
    retrained = total >= 2 and (last is None or total - last.n_videos >= every)
    version = (last.version if last else 0) + int(retrained)
    if retrained:
        model = retrain(spark, videos, root, k, version)
    elif version and changes:
        model = KMeansModel.load(model_path(f"topics/v{version}", root))

    if not version and not _exists(spark, root, "dim_topic"):
        _write(spark.createDataFrame([], TOPIC_SCHEMA), root, "dim_topic")

    facts_exist = _exists(spark, root, "fact_video_added")
    if facts_exist:
        target = DeltaTable.forPath(spark, table("gold", "fact_video_added", root)).alias("f")
        # Silver physically deletes rows, so there is no tombstone in the batch.
        (target.merge(videos.select("id").alias("s"), "f.video_id = s.id")
         .whenNotMatchedBySourceDelete().execute())
    if changes or not facts_exist:
        if version and changes:
            topics = assign(model, embeddings.join(batch.select("id"), "id"), version)
            batch = batch.join(topics, "id", "left")
        else:
            batch = batch.withColumn("topic_key", F.lit(None).cast("int"))
        fact = batch.select(
            F.col("id").alias("video_id"),  # silver `video_id` is the YouTube id
            F.date_format("created_at", "yyyyMMdd").cast("int").alias("date_key"),
            channel_key(F.col("channel")).alias("channel_key"), "topic_key",
            "duration_seconds", "is_short", F.col("listened_at").isNotNull().alias("listened"),
        )
        if facts_exist:
            (target.merge(fact.alias("s"), "f.video_id = s.video_id")
             .whenMatchedUpdateAll().whenNotMatchedInsertAll().execute())
        else:
            _write(fact, root, "fact_video_added")

    facts = _read(spark, root, "fact_video_added")
    build_dims(videos, facts, root)
    total_facts = facts.count()
    if changes:
        _write(spark.createDataFrame([changes[-1]], "loaded_us long, id string"), root, "_state", "overwrite")
    topic_version = f"v{version}" if version else "none"
    return (f"gold: processed {len(changes)} videos (max {max_batch}), facts total {total_facts}, "
            f"topics {topic_version} (retrained: {'yes' if retrained else 'no'}), videos embedded {embedded}")


def main(s):
    silver = os.environ.get("SILVER_VIDEOS", table("silver", "videos"))
    root = os.environ.get("GOLD", "/app/data/lake/gold")
    k, every = int(os.environ.get("TOPIC_K", 12)), int(os.environ.get("TOPIC_RETRAIN_EVERY", 30))
    print(run(s, silver, root, k, every))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    s = spark_session.session("gold")
    try:
        main(s)
    finally:
        s.stop()
