---
id: TASK-15
title: Retry stale Pinecone deletes when the delete fails (architecture plan 1)
status: In Progress
assignee: []
created_date: '2026-12-06 16:54'
updated_date: '2026-12-06 17:09'
labels:
  - data-platform
dependencies: []
priority: high
ordinal: 15000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
gold_vectors.run deletes removed rows from Delta before deleting their Pinecone IDs. If the Pinecone delete fails, the next run no longer sees those rows as removed and the stale vectors stay searchable forever.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Spark test that fails the first Pinecone delete, then reruns, sees the same stale IDs deleted on the rerun (fails on the old code)
- [x] #2 A changed revision keeps retained chunk IDs pointing at the new revision text
- [x] #3 Full data-platform suite passes in the Compose test image
<!-- AC:END -->
