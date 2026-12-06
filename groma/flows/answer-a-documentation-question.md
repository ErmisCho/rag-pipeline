---
type: Groma Flow
title: Answer a documentation question
groma:
  id: answer-a-documentation-question
---

The document API retrieves evidence for an answer with citations and can return a fallback when evidence is weak.

## Steps

| From | To | Action |
| --- | --- | --- |
| [Documentation Reader](../actors/documentation-reader.md "documentation-reader") | [Document interaction](../systems/rag-pipeline-and-gist-data-platform/containers/streamlit/components/document-ui.md "document-ui") | Enter a question. |
| [Document interaction](../systems/rag-pipeline-and-gist-data-platform/containers/streamlit/components/document-ui.md "document-ui") | [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | Call POST /ask. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Document retrieval and answer generation](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/core.md "core") | Run retrieval and answer selection. |
| [Document retrieval and answer generation](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/core.md "core") | [Pinecone Documents](../externals/pinecone-documents.md "pinecone-documents") | Retrieve matching document chunks. |
| [Document retrieval and answer generation](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/core.md "core") | [Google Gemini](../externals/google-gemini.md "google-gemini") | Generate the answer when Gemini is configured. Ollama is also supported. |
