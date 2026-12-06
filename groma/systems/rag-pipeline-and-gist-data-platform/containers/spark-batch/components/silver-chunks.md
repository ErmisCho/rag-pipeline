---
type: C4 Component
title: Silver transcript chunks
status: stable
groma:
  id: silver-chunks
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/silver_chunks.py
description: Rebuilds sentence-aware fixed-size chunks for live videos.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/silver_chunks.py](../../../../../../data_platform/silver_chunks.py) | [data_platform/scala/src/main/scala/SilverVideos.scala](../../../../../../data_platform/scala/src/main/scala/SilverVideos.scala) | Reads live Silver videos | Delta tables |
