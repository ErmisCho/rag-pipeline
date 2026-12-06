---
type: C4 Component
title: Job state client
status: stable
groma:
  id: jobs
  parent: ingestion-worker
  code:
    - scanner: python
      file: backend/jobs.py
description: Reads and writes Redis job records from both the API and worker.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [backend/jobs.py](../../../../../../backend/jobs.py) | [Document Job Records](../../redis-store/components/document-job-records.md "document-job-records") | Persists job state | Redis protocol |
