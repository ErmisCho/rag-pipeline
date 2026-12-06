---
type: C4 Component
title: Gold analytics and topics
status: stable
groma:
  id: gold
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/gold.py
  draft: gold-channel-referential-integrity
description: Builds the video star schema and versions the topic model.
---

A Delta watermark and capped batches govern fact updates. Fabric serves the fact and dimensions through Direct Lake.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/gold.py](../../../../../../data_platform/gold.py) | [data_platform/gemini.py](../../../../../../data_platform/gemini.py) | Embeds and labels topics | Python |
| [data_platform/gold.py](../../../../../../data_platform/gold.py) | [data_platform/scala/src/main/scala/SilverVideos.scala](../../../../../../data_platform/scala/src/main/scala/SilverVideos.scala) | Reads changed Silver videos | Delta tables |
