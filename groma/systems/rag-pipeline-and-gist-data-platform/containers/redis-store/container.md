---
type: C4 Container
title: Document job state
status: stable
groma:
  id: redis-store
  parent: rag-pipeline-and-gist-data-platform
  technology: Redis
description: Stores job status for clients that poll the API.
---

The API records submitted jobs. The worker updates execution state, and the API reads state for GET /jobs/{job_id}.
