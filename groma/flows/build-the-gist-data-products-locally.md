---
type: Groma Flow
title: Build the Gist data products locally
groma:
  id: build-the-gist-data-products-locally
---

The local Airflow DAG runs one batch at a time and publishes separate analytics and transcript outputs.

## Steps

| From | To | Action |
| --- | --- | --- |
| [Platform Operator](../actors/platform-operator.md "platform-operator") | [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | Start or monitor the daily run. |
| [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | [Bronze revision loads](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/bronze.md "bronze") | Start the incremental Bronze load. |
| [Bronze revision loads](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/bronze.md "bronze") | [Gist Postgres](../externals/gist-postgres.md "gist-postgres") | Read video rows within the revision window. |
| [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | [Silver video validation and merge](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/silver-videos.md "silver-videos") | Start the Scala validation and merge. |
| [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | [Silver transcript chunks](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/silver-chunks.md "silver-chunks") | Build chunks for live transcripts. |
| [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | [Gold analytics and topics](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/gold.md "gold") | Build analytics facts and dimensions. |
| [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | [Gold transcript vectors](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/gold-vectors.md "gold-vectors") | Embed new chunks and reconcile the index. |
| [Gold transcript vectors](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/components/gold-vectors.md "gold-vectors") | [Pinecone Gist Videos](../externals/pinecone-gist-videos.md "pinecone-gist-videos") | Upsert current vectors and delete stale IDs. |
