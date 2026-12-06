---
type: C4 Component
title: HTTP endpoints and schemas
status: stable
groma:
  id: http-endpoints
  parent: fastapi
  code:
    - scanner: python
      file: api/main.py
    - scanner: python
      file: api/schemas.py
  draft: video-embedding-contract
description: Validates and routes document and video requests.
---

The document API delegates grounded answer selection to the retrieval module. Video search embeds a question with Gemini and reads gist-videos directly.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [api/main.py](../../../../../../api/main.py) | [Document Job Queues](../../rabbitmq-broker/components/document-job-queues.md "document-job-queues") | Publishes ingestion jobs | AMQP |
| [api/main.py](../../../../../../api/main.py) | [Document Job Records](../../redis-store/components/document-job-records.md "document-job-records") | Creates and reads job state | Redis protocol |
| [api/main.py](../../../../../../api/main.py) | [backend/core.py](../../../../../../backend/core.py) | Searches and generates answers | Python |
| [api/main.py](../../../../../../api/main.py) | [Google Gemini](../../../../../externals/google-gemini.md "google-gemini") | Embeds video search questions | Google Gen AI SDK |
| [api/main.py](../../../../../../api/main.py) | [Pinecone Gist Videos](../../../../../externals/pinecone-gist-videos.md "pinecone-gist-videos") | Queries transcript vectors | Pinecone SDK |
