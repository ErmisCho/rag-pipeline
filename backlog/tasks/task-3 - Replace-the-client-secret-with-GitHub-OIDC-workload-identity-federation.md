---
id: TASK-3
title: Replace the client secret with GitHub OIDC (workload identity federation)
status: To Do
assignee: []
created_date: '2026-12-03 16:12'
labels:
  - cd
  - security
dependencies: []
priority: medium
ordinal: 3000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Entra app gist-deploy (client id in GitHub secret FABRIC_CLIENT_ID): Certificates & secrets > Federated credentials > GitHub Actions, org ErmisCho, repo rag-pipeline, entity Environment = fabric (deploy job uses environment: fabric). Workflow deploy job: permissions id-token: write. deploy.py: fetch GitHub OIDC token (ACTIONS_ID_TOKEN_REQUEST_URL/TOKEN, audience api://AzureADTokenExchange) and send client_assertion + client_assertion_type=urn:ietf:params:oauth:client-assertion-type:jwt-bearer instead of client_secret; keep secret as fallback only if set. Tests with fakes. Then delete the client secret in Entra and the FABRIC_CLIENT_SECRET GitHub secret (owner decision).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A deploy succeeds with FABRIC_CLIENT_SECRET removed
<!-- AC:END -->

**Implementation notes** Added GitHub OIDC when the client secret is empty, enabled job-level token permissions, and documented the Entra credential. Fake responses cover the exchange and credential redaction.
