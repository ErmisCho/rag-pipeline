---
type: C4 Component
title: Document retrieval and answer generation
status: stable
groma:
  id: core
  parent: fastapi
  code:
    - scanner: python
      file: backend/core.py
    - scanner: python
      file: backend/selection.py
description: Searches document vectors and selects evidence for cited answers.
---

Uses configured Ollama or Gemini providers. Retrieval selection and retries handle weak evidence and produce a fallback when needed.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [backend/core.py](../../../../../../backend/core.py) | [Pinecone Documents](../../../../../externals/pinecone-documents.md "pinecone-documents") | Retrieves document evidence | Pinecone SDK |
| [backend/core.py](../../../../../../backend/core.py) | [Google Gemini](../../../../../externals/google-gemini.md "google-gemini") | Embeds queries and generates answers when configured | Google Gemini API |
| [backend/core.py](../../../../../../backend/core.py) | [Ollama](../../../../../externals/ollama.md "ollama") | Embeds queries and generates answers when configured | Ollama HTTP API |
