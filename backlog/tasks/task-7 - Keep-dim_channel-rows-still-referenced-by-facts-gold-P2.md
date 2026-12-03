---
id: TASK-7
title: Keep dim_channel rows still referenced by facts (gold P2)
status: To Do
assignee: []
created_date: '2026-12-03 16:12'
labels:
  - gold
  - bug
dependencies: []
priority: medium
ordinal: 7000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
codex review of incremental gold: build_dims overwrites dim_channel from current silver, so if a video changes channel and its update is beyond GOLD_MAX_BATCH, its fact can point at a channel row that no longer exists until the next run. Keep channel rows referenced by facts. Add a test that fails on the current code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Test with a capped batch keeps the old channel row
<!-- AC:END -->
