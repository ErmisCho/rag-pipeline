---
id: TASK-7
title: Keep dim_channel rows still referenced by facts (gold P2)
status: Done
assignee: []
created_date: '2026-12-03 16:12'
updated_date: '2026-12-04 16:55'
labels:
  - gold
  - bug
dependencies: []
references:
  - gold
modified_files:
  - data_platform/tests/test_gold.py
  - data_platform/gold.py
priority: medium
ordinal: 7000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
codex review of incremental gold: build_dims overwrites dim_channel from current silver, so if a video changes channel and its update is beyond GOLD_MAX_BATCH, its fact can point at a channel row that no longer exists until the next run. Keep channel rows referenced by facts. Add a test that fails on the current code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Test with a capped batch keeps the old channel row
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
PASS. Docker test image, pytest -q --tb=line tests/test_gold.py::test_batch_cap_keeps_channel_referenced_by_pending_fact: original code 1 failed (assert [] == ['Old channel']); fixed code 1 passed. The test also verifies removal after the pending fact updates. Full suite in the Compose test service: 45 passed, 1 warning.
<!-- SECTION:NOTES:END -->
