---
type: C4 Component
title: Document indexing
status: stable
groma:
  id: ingestion
  parent: ingestion-worker
  code:
    - scanner: python
      file: backend/ingestion.py
description: Cleans and chunks text, then embeds and writes document vectors.
---

Crawl jobs fetch candidate pages from Tavily and restrict content to the source domain. Direct ingestion starts with submitted text.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [backend/ingestion.py](../../../../../../backend/ingestion.py) | [Tavily](../../../../../externals/tavily.md "tavily") | Crawls documentation | HTTPS |
| [backend/ingestion.py](../../../../../../backend/ingestion.py) | [Pinecone Documents](../../../../../externals/pinecone-documents.md "pinecone-documents") | Indexes document chunks | Pinecone SDK |
| [backend/ingestion.py](../../../../../../backend/ingestion.py) | [Google Gemini](../../../../../externals/google-gemini.md "google-gemini") | Embeds document chunks when configured | Google Gemini API |
| [backend/ingestion.py](../../../../../../backend/ingestion.py) | [Ollama](../../../../../externals/ollama.md "ollama") | Embeds document chunks when configured | Ollama HTTP API |
