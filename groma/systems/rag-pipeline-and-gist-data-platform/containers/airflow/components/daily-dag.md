---
type: C4 Component
title: Gist daily DAG
status: stable
groma:
  id: daily-dag
  parent: airflow
  code:
    - scanner: python
      file: data_platform/airflow/dags/gist_platform.py
description: Runs Bronze, Silver videos, Silver chunks, Gold analytics, and Gold vectors in order.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/airflow/dags/gist_platform.py](../../../../../../data_platform/airflow/dags/gist_platform.py) | [data_platform/bronze.py](../../../../../../data_platform/bronze.py) | Starts the Bronze load | Airflow DockerOperator |
| [data_platform/airflow/dags/gist_platform.py](../../../../../../data_platform/airflow/dags/gist_platform.py) | [data_platform/scala/src/main/scala/SilverVideos.scala](../../../../../../data_platform/scala/src/main/scala/SilverVideos.scala) | Starts Silver video merge | Airflow DockerOperator |
| [data_platform/airflow/dags/gist_platform.py](../../../../../../data_platform/airflow/dags/gist_platform.py) | [data_platform/silver_chunks.py](../../../../../../data_platform/silver_chunks.py) | Starts Silver chunking | Airflow DockerOperator |
| [data_platform/airflow/dags/gist_platform.py](../../../../../../data_platform/airflow/dags/gist_platform.py) | [data_platform/gold.py](../../../../../../data_platform/gold.py) | Starts Gold analytics | Airflow DockerOperator |
| [data_platform/airflow/dags/gist_platform.py](../../../../../../data_platform/airflow/dags/gist_platform.py) | [data_platform/gold_vectors.py](../../../../../../data_platform/gold_vectors.py) | Starts Gold vector publication | Airflow DockerOperator |
