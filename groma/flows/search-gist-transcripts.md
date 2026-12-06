---
type: Groma Flow
title: Search Gist transcripts
groma:
  id: search-gist-transcripts
---

The Gist app requests ranked transcript snippets from the shared FastAPI process. The query vector matches the format used by the batch writer.

## Steps

| From | To | Action |
| --- | --- | --- |
| [Gist App](../externals/gist-app.md "gist-app") | [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | Call POST /videos/search. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Google Gemini](../externals/google-gemini.md "google-gemini") | Embed the question as a normalized 768-dimensional retrieval query. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Pinecone Gist Videos](../externals/pinecone-gist-videos.md "pinecone-gist-videos") | Find the closest chunks and return their metadata and snippets. |
