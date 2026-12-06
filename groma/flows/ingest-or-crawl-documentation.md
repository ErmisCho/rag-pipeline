---
type: Groma Flow
title: Ingest or crawl documentation
groma:
  id: ingest-or-crawl-documentation
---

The API accepts a job and the worker indexes the resulting document chunks. The UI polls Redis-backed status through the API.

## Steps

| From | To | Action |
| --- | --- | --- |
| [Documentation Reader](../actors/documentation-reader.md "documentation-reader") | [Document interaction](../systems/rag-pipeline-and-gist-data-platform/containers/streamlit/components/document-ui.md "document-ui") | Submit text or a documentation URL. |
| [Document interaction](../systems/rag-pipeline-and-gist-data-platform/containers/streamlit/components/document-ui.md "document-ui") | [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | Call POST /ingest or POST /crawl. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Document Job Records](../systems/rag-pipeline-and-gist-data-platform/containers/redis-store/components/document-job-records.md "document-job-records") | Create a queued job status. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Document Job Queues](../systems/rag-pipeline-and-gist-data-platform/containers/rabbitmq-broker/components/document-job-queues.md "document-job-queues") | Publish the job and return its ID. |
| [Document Job Queues](../systems/rag-pipeline-and-gist-data-platform/containers/rabbitmq-broker/components/document-job-queues.md "document-job-queues") | [Delivery execution](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/worker.md "worker") | Deliver the job. |
| [Delivery execution](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/worker.md "worker") | [Document indexing](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/ingestion.md "ingestion") | Dispatch direct or crawl ingestion. |
| [Document indexing](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/ingestion.md "ingestion") | [Tavily](../externals/tavily.md "tavily") | Fetch source-domain pages for a crawl job. |
| [Document indexing](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/ingestion.md "ingestion") | [Pinecone Documents](../externals/pinecone-documents.md "pinecone-documents") | Index embedded chunks in the document index. |
| [Delivery execution](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/worker.md "worker") | [Job state client](../systems/rag-pipeline-and-gist-data-platform/containers/ingestion-worker/components/jobs.md "jobs") | Mark the job complete after indexing. |
| [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | [Document Job Records](../systems/rag-pipeline-and-gist-data-platform/containers/redis-store/components/document-job-records.md "document-job-records") | Return status on the client's next poll. |
