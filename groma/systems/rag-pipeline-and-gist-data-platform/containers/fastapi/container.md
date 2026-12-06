---
type: C4 Container
title: RAG and video search API
status: stable
groma:
  id: fastapi
  parent: rag-pipeline-and-gist-data-platform
  technology: FastAPI / Uvicorn
description: Serves document and Gist API clients.
---

Accepts document ingestion jobs, exposes Redis-backed job status, and serves document search and Q&A. The same process serves Gist transcript retrieval via POST /videos/search.
