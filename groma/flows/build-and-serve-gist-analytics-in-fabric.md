---
type: Groma Flow
title: Build and serve Gist analytics in Fabric
groma:
  id: build-and-serve-gist-analytics-in-fabric
---

Fabric snapshots the source, runs the shared Spark jobs from notebooks, and serves the Gold star through Power BI Direct Lake.

## Steps

| From | To | Action |
| --- | --- | --- |
| [Platform Operator](../actors/platform-operator.md "platform-operator") | [Microsoft Fabric](../externals/microsoft-fabric.md "microsoft-fabric") | Trigger or monitor gist_daily. |
| [Microsoft Fabric](../externals/microsoft-fabric.md "microsoft-fabric") | [Gist Postgres](../externals/gist-postgres.md "gist-postgres") | Copy the latest source snapshot through the gateway. |
| [Microsoft Fabric](../externals/microsoft-fabric.md "microsoft-fabric") | [Gist Spark batch jobs](../systems/rag-pipeline-and-gist-data-platform/containers/spark-batch/container.md "spark-batch") | Run Silver videos, Silver chunks, Gold analytics, and Gold vectors in order. |
| [Gist Analyst](../actors/gist-analyst.md "gist-analyst") | [Power BI](../externals/power-bi.md "power-bi") | Open the gist_learning report. |
| [Power BI](../externals/power-bi.md "power-bi") | [Microsoft Fabric](../externals/microsoft-fabric.md "microsoft-fabric") | Read the Gold fact and dimensions from OneLake. |
