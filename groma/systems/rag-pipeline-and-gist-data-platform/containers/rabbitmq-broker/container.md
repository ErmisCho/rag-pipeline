---
type: C4 Container
title: Document job broker
status: stable
groma:
  id: rabbitmq-broker
  parent: rag-pipeline-and-gist-data-platform
  technology: RabbitMQ
description: Buffers ingestion and crawl deliveries.
---

The root Compose stack runs RabbitMQ with a durable ingestion queue and a dead-letter exchange and queue.
