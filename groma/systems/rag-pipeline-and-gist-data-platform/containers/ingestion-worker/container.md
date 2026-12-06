---
type: C4 Container
title: Document ingestion worker
status: stable
groma:
  id: ingestion-worker
  parent: rag-pipeline-and-gist-data-platform
  technology: Python / Pika
description: Processes queued document and crawl jobs.
---

Consumes RabbitMQ deliveries and updates job status. Re-publishes retryable deliveries and rejects exhausted deliveries for dead-letter routing. The Redis and RabbitMQ client modules are also imported by the API process.
