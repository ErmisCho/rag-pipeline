package gist

import io.delta.tables.DeltaTable
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.{DataFrame, SparkSession}

/** The fields the quality rules look at. */
case class VideoFields(id: String, title: String, durationSeconds: Option[Int],
                       transcriptComplete: Boolean, cleanedTranscript: String)

/** Pure rules: None = pass, Some(reason) = reject. */
object Rules {
  def idPresent(v: VideoFields): Option[String] =
    if (v.id == null || v.id.trim.isEmpty) Some("id missing") else None
  def titlePresent(v: VideoFields): Option[String] =
    if (v.title == null || v.title.trim.isEmpty) Some("title empty") else None
  def durationValid(v: VideoFields): Option[String] =
    if (v.durationSeconds.exists(_ < 0)) Some("duration negative") else None
  def transcriptPresent(v: VideoFields): Option[String] =
    if (v.transcriptComplete && (v.cleanedTranscript == null || v.cleanedTranscript.isEmpty)) Some("complete transcript empty")
    else None
  val all: Seq[VideoFields => Option[String]] = Seq(idPresent, titlePresent, durationValid, transcriptPresent)
  def check(v: VideoFields): Option[String] = all.view.flatMap(_(v)).headOption
}

object SilverVideos {
  def main(args: Array[String]): Unit = {
    val bronzePath = sys.env.getOrElse("BRONZE_VIDEOS", "/app/data/lake/bronze/videos")
    val silverPath = sys.env.getOrElse("SILVER_VIDEOS", "/app/data/lake/silver/videos")
    val rejectedPath = sys.env.getOrElse("SILVER_REJECTED", "/app/data/lake/silver/_rejected")
    val spark = SparkSession.builder().appName("silver-videos").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    val code = try run(spark, bronzePath, silverPath, rejectedPath) finally spark.stop()
    sys.exit(code)
  }

  def run(spark: SparkSession, bronzePath: String, silverPath: String, rejectedPath: String): Int = {
    import spark.implicits._
    val silverExists = DeltaTable.isDeltaTable(spark, silverPath)
    val bronze = spark.read.format("delta").load(bronzePath)
    // Bookmark: only bronze loads newer than silver's newest. Quirk: if the newest batch held only
    // deletions or rejects, silver's max stays older and those rows are re-read next run; harmless, every write is idempotent.
    val bookmark = if (silverExists) spark.read.format("delta").load(silverPath).agg(max("_loaded_at")).as[java.sql.Timestamp].head() else null
    val fresh = if (bookmark == null) bronze else bronze.filter(col("_loaded_at") > lit(bookmark))
    val latest = fresh.withColumn("_rn", row_number().over(Window.partitionBy("id").orderBy(col("rev").desc)))
      .filter(col("_rn") === 1).drop("_rn")
      .withColumn("title", trim(col("title")))
      .withColumn("transcript", trim(regexp_replace(regexp_replace(col("transcript"), """\[[^\]]*\]""", ""), """\s+""", " ")))
      .cache()
    if (latest.select("id").distinct().count() != latest.count())
      throw new IllegalStateException("duplicate ids after dedupe: code bug")

    val (deleted, live) = (latest.filter(col("deleted_at").isNotNull), latest.filter(col("deleted_at").isNull))
    val reasons = live.collect().flatMap { r =>
      val v = VideoFields(r.getAs[String]("id"), r.getAs[String]("title"),
        Option(r.getAs[java.lang.Integer]("duration_seconds")).map(_.intValue),
        Option(r.getAs[java.lang.Boolean]("transcript_complete")).exists(_.booleanValue), r.getAs[String]("transcript"))
      Rules.check(v).map(reason => (r.getAs[String]("id"), r.getAs[java.lang.Long]("rev").longValue, reason))
    }
    // shortcut: rules run on the driver (collect); fine for one user's videos (thousands), move to a typed Dataset beyond ~1M rows.
    val rejectedKeys = reasons.toSeq.toDF("id", "rev", "reason")
    val rejected = live.join(rejectedKeys, Seq("id", "rev")).withColumn("_rejected_at", current_timestamp())
    val rejectedCount = reasons.length

    if (rejectedCount > 0) {
      val rj = rejected.cache()
      if (!DeltaTable.isDeltaTable(spark, rejectedPath)) rj.limit(0).write.format("delta").save(rejectedPath)
      DeltaTable.forPath(spark, rejectedPath).as("t").merge(rj.as("s"), "t.id = s.id AND t.rev = s.rev")
        .whenNotMatched().insertAll().execute()
    }
    // Owner decision: never stop the pipeline for bad rows; they're kept in _rejected and reported grouped by reason.
    val grouped = if (rejectedCount == 0) "" else
      reasons.groupBy(_._3).toSeq.sortBy(_._1).map { case (k, v) => s"$k: ${v.length}" }.mkString(" (", ", ", ")")

    val ok = live.join(rejectedKeys, Seq("id", "rev"), "left_anti")
    val source = ok.unionByName(deleted)
    val sourceCols = source.columns.filterNot(_ == "deleted_at")
    if (!silverExists) source.filter(col("deleted_at").isNull).drop("deleted_at").limit(0).write.format("delta").save(silverPath)
    val target = DeltaTable.forPath(spark, silverPath)
    val setExprs = sourceCols.map(c => c -> s"s.$c").toMap
    val versionBefore = target.history(1).select("version").as[Long].head()
    target.as("t").merge(source.as("s"), "t.id = s.id")
      .whenMatched("s.deleted_at IS NOT NULL").delete()
      .whenMatched("s.rev > t.rev").updateExpr(setExprs)
      .whenNotMatched("s.deleted_at IS NULL").insertExpr(setExprs)
      .execute()
    // Counts from the Delta log; a merge that changed nothing may commit nothing, so same version = zeros.
    val last = target.history(1)
    val m = if (last.select("version").as[Long].head() == versionBefore) Map.empty[String, String]
            else last.select("operationMetrics").as[Map[String, String]].head()
    def n(k: String) = m.getOrElse(k, "0")
    val total = spark.read.format("delta").load(silverPath).count()
    println(s"silver.videos: merged ${n("numTargetRowsInserted").toLong + n("numTargetRowsUpdated").toLong}, deleted ${n("numTargetRowsDeleted")}, rejected $rejectedCount, total $total$grouped")
    0
  }
}
