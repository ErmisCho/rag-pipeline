---
type: C4 Component
title: Delivery execution
status: stable
groma:
  id: worker
  parent: ingestion-worker
  code:
    - scanner: python
      file: backend/worker.py
description: Tracks attempts, acknowledges completion, and dead-letters exhausted jobs.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [backend/worker.py](../../../../../../backend/worker.py) | [backend/jobs.py](../../../../../../backend/jobs.py) | Updates delivery status | Python |
| [backend/worker.py](../../../../../../backend/worker.py) | [backend/ingestion.py](../../../../../../backend/ingestion.py) | Dispatches indexing work | Python |
