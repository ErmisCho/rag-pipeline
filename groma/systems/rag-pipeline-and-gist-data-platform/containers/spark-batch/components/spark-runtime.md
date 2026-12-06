---
type: C4 Component
title: Spark session and table locations
status: stable
groma:
  id: spark-runtime
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/spark.py
      symbol: session
    - scanner: python
      file: data_platform/paths.py
description: Configures local Spark with Delta and resolves Fabric table paths.
---
