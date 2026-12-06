---
type: C4 Container
title: Local workflow scheduler
status: stable
groma:
  id: airflow
  parent: rag-pipeline-and-gist-data-platform
  technology: Apache Airflow
description: Schedules the Gist batch sequence.
---

The repository defines the gist_platform daily DAG. DockerOperator tasks start the batch runtime with one active DAG run at a time.
