---
type: C4 System
title: Microsoft Fabric
status: stable
groma:
  id: microsoft-fabric
  technology: Fabric / OneLake
---

Runs the daily Copy and notebook pipeline, with Delta tables in the OneLake Lakehouse.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [Microsoft Fabric](microsoft-fabric.md "microsoft-fabric") | [Gist Postgres](gist-postgres.md "gist-postgres") | Copies the source video snapshot | Fabric Copy via gateway |
| [Microsoft Fabric](microsoft-fabric.md "microsoft-fabric") | [Gist Spark batch jobs](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/container.md "spark-batch") | Runs packaged Silver and Gold workloads | Fabric notebooks |
