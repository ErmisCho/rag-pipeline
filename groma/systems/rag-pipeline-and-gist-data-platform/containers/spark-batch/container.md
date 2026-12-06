---
type: C4 Container
title: Gist Spark batch jobs
status: stable
groma:
  id: spark-batch
  parent: rag-pipeline-and-gist-data-platform
  technology: Spark / Scala / PySpark / Delta Lake
description: Builds Delta analytics and publishes video vectors.
---

Runs as sequential job invocations in local Airflow containers or Fabric notebooks. Local Bronze appends revisions; Fabric Copy supplies a snapshot. The batch jobs share storage conventions and write local Delta or OneLake tables.
