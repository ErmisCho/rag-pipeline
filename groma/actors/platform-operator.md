---
type: C4 Actor
title: Platform Operator
status: stable
groma:
  id: platform-operator
---

Runs the Gist batch workloads and checks the results.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [Platform Operator](platform-operator.md "platform-operator") | [Gist daily DAG](../systems/rag-pipeline-and-gist-data-platform/containers/airflow/components/daily-dag.md "daily-dag") | Monitors and triggers local runs | Airflow UI |
| [Platform Operator](platform-operator.md "platform-operator") | [Microsoft Fabric](../externals/microsoft-fabric.md "microsoft-fabric") | Monitors and triggers Fabric runs | Fabric UI |
