# Backfill (Airflow 3, date-based), run inside any airflow container, e.g.
#   docker compose exec airflow-scheduler airflow backfill create \
#     --dag-id gist_platform --from-date 2026-11-01 --to-date 2026-11-07
# Tasks run in the rag-data-platform:local image; Airflow only schedules.
import os
import posixpath
from datetime import datetime

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from docker.types import Mount

SPARK = (
    "spark-submit --master local[*] --packages io.delta:delta-spark_2.13:4.2.0 "
    "--conf spark.sql.extensions=io.delta.sql.DeltaSparkSessionExtension "
    "--conf spark.sql.catalog.spark_catalog=org.apache.spark.sql.delta.catalog.DeltaCatalog "
    "--conf spark.ui.enabled=false --class SilverVideos /opt/silver/silver-videos.jar"
)
DATA = os.environ["PLATFORM_DATA_DIR"]  # host path (Docker Desktop: C:/.../data_platform/data)
# Manual runs in Airflow 3 have no logical date (ds is empty); then gold.py defaults to yesterday UTC.
DAY = "{% if ds %}--date {{ ds }}{% endif %}"



class Docker(DockerOperator):
    template_ext = ()  # else Airflow reads any string ending in ".env" (our mount path) as a template file


def task(task_id, command, **kw):
    return Docker(
        task_id=task_id,
        image="rag-data-platform:local",
        command=["sh", "-c", f"set -a && . /run/secrets/platform.env && set +a && {command}"],
        mounts=[
            Mount(source=DATA, target="/app/data", type="bind"),
            # Keys reach the job as a read-only file, never through Airflow (no rendered template, no XCom).
            Mount(source=posixpath.join(posixpath.dirname(DATA), ".env"), target="/run/secrets/platform.env",
                  type="bind", read_only=True),
        ],
        auto_remove="success",
        mount_tmp_dir=False,
        docker_url="unix://var/run/docker.sock",
        **kw,
    )


with DAG(
    "gist_platform",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,  # two runs writing the same Delta table conflict (ConcurrentAppendException)
):
    bronze = task(
        "bronze",
        "python bronze.py",
        network_mode=os.environ.get("GIST_NETWORK", "gist-dev_default"),
        environment={
            "GIST_JDBC_URL": "jdbc:postgresql://db:5432/gist",
            "GIST_DB_USER": "platform_reader",
        },
    )
    silver_videos = task("silver_videos", SPARK)
    silver_chunks = task("silver_chunks", "python silver_chunks.py")
    gold = task("gold", f"python gold.py {DAY}", environment={"TOPIC_K": os.environ.get("TOPIC_K", "12")})
    gold_vectors = task("gold_vectors", "python gold_vectors.py")
    bronze >> silver_videos >> silver_chunks >> gold >> gold_vectors
