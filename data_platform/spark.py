"""One place that builds the Spark session with Delta Lake and the Postgres JDBC driver."""
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

POSTGRES_JDBC = "org.postgresql:postgresql:42.7.7"


def session(app: str) -> SparkSession:
    builder = (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
    )
    return configure_spark_with_delta_pip(builder, extra_packages=[POSTGRES_JDBC]).getOrCreate()
