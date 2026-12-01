"""Gold layer: a small star schema over silver.videos, plus topics found by clustering video embeddings.

Tables under GOLD (Delta):
  fact_video_added  one row per video, on the day it was added (created_at, UTC)
  dim_date, dim_channel, dim_topic
  video_embeddings  (id, rev, embedding): only videos whose (id, rev) is new get embedded (Gemini)
  topic_models      training log: version, trained_at, k, n_videos
  _models/topics/v{n}  the saved Spark MLlib KMeans models

`python gold.py --date 2026-11-30` rebuilds only that day's fact rows (replaceWhere on date_key), so re-runs and
Airflow backfills are idempotent. Default date is yesterday UTC; `--all` runs every day found in silver.
Topics are retrained (KMeans, K=TOPIC_K) when none exist or TOPIC_RETRAIN_EVERY videos were added since the last
training. A retrain creates a new topic version, names the clusters with Gemini, keeps old dim_topic rows with
is_current=false and re-assigns every fact row. Between retrains new videos use the saved current model.
"""
import argparse
import os
from datetime import datetime, timedelta, timezone

from delta.tables import DeltaTable
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.functions import array_to_vector
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import gemini
import spark as spark_session
from paths import table, model as model_path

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
    for c in range(model.getK()):
        rows = [r for r in titles if r.topic_key == version * 1000 + c]
        name = name_topic(rows, centers[c], used)
        used.add(name)
        topics.append((version * 1000 + c, version, c, name, True, now))
    if _exists(spark, root, "dim_topic"):
        DeltaTable.forPath(spark, table("gold", "dim_topic", root)).update(set={"is_current": F.lit(False)})
    _write(spark.createDataFrame(topics, "topic_key int, topic_version int, cluster_id int, name string, "
                                         "is_current boolean, trained_at timestamp"), root, "dim_topic")
    _write(spark.createDataFrame([(version, now, model.getK(), n)],
                                 "version int, trained_at timestamp, k int, n_videos long"), root, "topic_models")
    if _exists(spark, root, "fact_video_added"):  # every video moves to the new topics
        (DeltaTable.forPath(spark, table("gold", "fact_video_added", root)).alias("f")
         .merge(assign(model, emb, version).alias("a"), "f.video_id = a.id")
         .whenMatchedUpdate(set={"topic_key": "a.topic_key"}).execute())
    return model


def channel_key(col):
    # shortcut: 32-bit hash as key, collisions are possible but unlikely under ~10k channels; use a mapping table beyond that.
    return F.hash(F.coalesce(col, F.lit("unknown")))


def build_dims(spark, videos, root):
    bounds = videos.agg(F.min(F.to_date("created_at")).alias("lo"), F.max(F.to_date("created_at")).alias("hi"))
    days = bounds.select(F.explode(F.sequence("lo", "hi")).alias("date"))
    _write(days.select(F.date_format("date", "yyyyMMdd").cast("int").alias("date_key"), "date",
                       F.year("date").alias("year"), F.month("date").alias("month"),
                       F.date_format("date", "MMMM").alias("month_name"), F.weekofyear("date").alias("iso_week"),
                       F.date_format("date", "EEEE").alias("weekday")), root, "dim_date", "overwrite")
    channels = videos.select(channel_key(F.col("channel")).alias("channel_key"),
                             F.coalesce("channel", F.lit("unknown")).alias("channel")).distinct()
    _write(channels, root, "dim_channel", "overwrite")


def run(spark: SparkSession, day: str, silver: str, root: str, k: int = 12, every: int = 30) -> str:
    videos = spark.read.format("delta").load(silver)
    embedded = embed_new(spark, videos, root)
    total = _read(spark, root, "video_embeddings").count()
    last = (_read(spark, root, "topic_models").orderBy(F.desc("version")).first()
            if _exists(spark, root, "topic_models") else None)
    retrained = last is None or total - last.n_videos >= every
    version = 1 if last is None else last.version + (1 if retrained else 0)
    if retrained:
        model = retrain(spark, videos, root, k, version)
    else:
        model = KMeansModel.load(model_path(f"topics/v{version}", root))

    build_dims(spark, videos, root)
    key = int(day.replace("-", ""))
    topics = assign(model, _read(spark, root, "video_embeddings"), version)
    fact = (videos.filter(F.to_date("created_at") == F.lit(day).cast("date"))
            .join(topics, "id", "left")
            .select(F.col("id").alias("video_id"),  # silver `id` is the unique key (silver `video_id` is the YouTube id)
                    F.lit(key).alias("date_key"), channel_key(F.col("channel")).alias("channel_key"), "topic_key",
                    "duration_seconds", "is_short", F.col("listened_at").isNotNull().alias("listened")))
    if _exists(spark, root, "fact_video_added"):
        fact.write.format("delta").mode("overwrite").option("replaceWhere", f"date_key = {key}").save(table("gold", "fact_video_added", root))
    else:
        _write(fact, root, "fact_video_added")
    facts = _read(spark, root, "fact_video_added").filter(F.col("date_key") == key).count()
    return f"gold: date {day}, facts {facts}, topics v{version} (retrained: {'yes' if retrained else 'no'}), videos embedded {embedded}"


def main(s, date=None, all_days=False):
    silver = os.environ.get("SILVER_VIDEOS", table("silver", "videos"))
    root = os.environ.get("GOLD", "/app/data/lake/gold")
    k, every = int(os.environ.get("TOPIC_K", 12)), int(os.environ.get("TOPIC_RETRAIN_EVERY", 30))
    days = [date or (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")]
    if all_days:
        days = [r[0] for r in s.read.format("delta").load(silver)
                .select(F.date_format(F.to_date("created_at"), "yyyy-MM-dd")).distinct().orderBy(1).collect()]
    for d in days:
        print(run(s, d, silver, root, k, every))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--all", action="store_true", help="run every created_at day found in silver")
    args = ap.parse_args()
    s = spark_session.session("gold")
    try:
        main(s, args.date, args.all)
    finally:
        s.stop()
