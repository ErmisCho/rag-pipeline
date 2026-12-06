---
type: Draft
title: Recoverable Transcript Deletion
groma:
  id: recoverable-transcript-deletion
---

Before committing removal of stale Delta embedding rows, complete the corresponding Pinecone deletion so a failed run can identify the same IDs on retry. Verify recovery after a failed delete and verify that an updated revision preserves the IDs for live chunks. See the [architecture plan](../../docs/architecture-plan.md).
