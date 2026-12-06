---
type: C4 Component
title: Gold transcript vectors
status: stable
groma:
  id: gold-vectors
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/gold_vectors.py
  draft: recoverable-transcript-deletion
description: Stores Gemini chunk embeddings in Delta and synchronizes gist-videos.
---

Tracks embedding work by video, revision, and chunk number. Pinecone vector IDs use video and chunk number so replacements can upsert over previous revisions.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/gold_vectors.py](../../../../../../data_platform/gold_vectors.py) | [Pinecone Gist Videos](../../../../../externals/pinecone-gist-videos.md "pinecone-gist-videos") | Publishes transcript vectors | Pinecone REST |
| [data_platform/gold_vectors.py](../../../../../../data_platform/gold_vectors.py) | [data_platform/gemini.py](../../../../../../data_platform/gemini.py) | Embeds new transcript chunks | Python |
| [data_platform/gold_vectors.py](../../../../../../data_platform/gold_vectors.py) | [data_platform/silver_chunks.py](../../../../../../data_platform/silver_chunks.py) | Reads current Silver chunks | Delta tables |
| [data_platform/gold_vectors.py](../../../../../../data_platform/gold_vectors.py) | [data_platform/scala/src/main/scala/SilverVideos.scala](../../../../../../data_platform/scala/src/main/scala/SilverVideos.scala) | Reads titles and channels | Delta tables |
