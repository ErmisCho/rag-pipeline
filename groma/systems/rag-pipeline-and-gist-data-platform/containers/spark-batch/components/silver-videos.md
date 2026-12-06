---
type: C4 Component
title: Silver video validation and merge
status: stable
groma:
  id: silver-videos
  parent: spark-batch
  code:
    - scanner: scala
      file: data_platform/scala/src/main/scala/SilverVideos.scala
  technology: Scala / Spark / Delta Lake
description: Quarantines invalid rows and applies higher revisions and soft deletes.
---

The Scala Spark job feeds video analytics and transcript chunking.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/scala/src/main/scala/SilverVideos.scala](../../../../../../data_platform/scala/src/main/scala/SilverVideos.scala) | [data_platform/bronze.py](../../../../../../data_platform/bronze.py) | Reads persisted Bronze rows | Delta tables |
