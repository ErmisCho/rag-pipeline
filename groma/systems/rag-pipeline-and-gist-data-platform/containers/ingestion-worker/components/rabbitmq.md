---
type: C4 Component
title: Job messaging client
status: stable
groma:
  id: rabbitmq
  parent: ingestion-worker
  code:
    - scanner: python
      file: backend/rabbitmq.py
description: Defines message formats and topology for the API publisher and worker.
---
