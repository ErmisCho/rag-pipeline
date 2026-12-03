---
id: TASK-1
title: Fix deploy.py rejecting the Fabric publish status URL
status: To Do
assignee: []
created_date: '2026-12-03 16:11'
labels:
  - cd
  - fabric
dependencies: []
priority: high
ordinal: 1000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CI run 47145092702 (2026-12-03): delete + upload of 0.1.2 worked, then deploy.py stopped with 'Unexpected Fabric publish operation URL' (wait_for_publish requires Location to start with https://api.fabric.microsoft.com/v1/operations/). Fabric likely returned a regional host. The publish itself was probably accepted. Fix: accept any https Location on a *.fabric.microsoft.com host (or just poll GET environment publishDetails, ignore Location), log the host. Add a test with a regional Location. Then rerun: gh workflow run data-platform.yml --ref main (needs capacity gistcapfr Active).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Deploy run on main ends with 'Publish succeeded.'
<!-- AC:END -->

**Implementation notes** Poll the Fabric Environment for the new publish and log only the Location host. Fake responses cover both Location hosts and stale publish state.
