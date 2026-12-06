---
type: C4 Component
title: Batch embedding and generation
status: stable
groma:
  id: gemini
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/gemini.py
  draft: video-embedding-contract
description: Calls Gemini for transcript embeddings and topic labelling.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/gemini.py](../../../../../../data_platform/gemini.py) | [Google Gemini](../../../../../externals/google-gemini.md "google-gemini") | Embeds content and generates labels | Google Gemini REST |
