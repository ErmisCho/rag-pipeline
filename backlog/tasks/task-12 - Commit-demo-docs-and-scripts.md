---
id: TASK-12
title: Commit demo docs and scripts
status: In Progress
assignee: []
created_date: '2026-12-04 16:10'
updated_date: '2026-12-04 16:55'
labels:
  - docs
dependencies: []
modified_files:
  - docs/demo-script.md
  - docs/interview-day-checklist.md
  - scripts/open-demo.ps1
  - scripts/gold-views.ps1
priority: medium
ordinal: 12000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Uncommitted in rag-pipeline-gold (main): docs/demo-script.md (Steps section, Airflow login note), docs/interview-day-checklist.md, scripts/open-demo.ps1, scripts/gold-views.ps1, backlog tasks 10-13. Commit on a branch and open a PR (pushing to main triggers the Fabric deploy job). Stage files one by one. Claude or owner does the git part, not Codex.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 PR merged with the four files and CI green
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The four demo files and Backlog tasks 10–13 are included on chore/demo-prep along with the TASK-7 and TASK-10 changes. The demo PowerShell scripts parse and the data-platform suite reports 45 passed. Track the PR via gh pr list --repo ErmisCho/rag-pipeline --head chore/demo-prep and verify CI via gh pr checks. Acceptance criterion #1 remains open until the owner merges after green CI.
<!-- SECTION:NOTES:END -->
