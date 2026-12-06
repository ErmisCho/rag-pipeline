---
type: C4 Component
title: Document Job Queues
status: stable
groma:
  id: document-job-queues
  parent: rabbitmq-broker
  technology: AMQP
---

The durable ingestion queue feeds one worker. Exhausted or rejected jobs route through the dead-letter exchange to the failed queue.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [Document Job Queues](document-job-queues.md "document-job-queues") | [backend/worker.py](../../../../../../backend/worker.py) | Delivers queued ingestion jobs | AMQP |
