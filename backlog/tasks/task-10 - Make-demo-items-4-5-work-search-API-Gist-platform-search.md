---
id: TASK-10
title: 'Make demo items 4-5 work: search API + Gist platform search'
status: In Progress
assignee: []
created_date: '2026-12-04 16:10'
updated_date: '2026-12-04 16:50'
labels:
  - demo
  - api
dependencies: []
references:
  - http-endpoints
  - gist-app
modified_files:
  - scripts/start-search.ps1
  - data_platform/README.md
priority: high
ordinal: 10000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Demo talk-track items 4 and 5 (docs/demo-script.md) are not ready (checked 2026-12-04): no root .env exists, so the search API (POST /videos/search, port 8000) is not running, and the gist-test stack (Docker Compose project gist-test, started from C:\Users\Administrator\Backup\Projects\gist-desktop\docker-compose.yml, port 8003) has no GIST_PLATFORM_URL, so Gist Ask uses the word-overlap fallback. CODEX PART: add scripts/start-search.ps1 that (1) checks the root .env exists and contains the key NAMES required by .env.example for the api service (never print values), (2) runs docker compose up -d --build api from the repo root, (3) waits for http://localhost:8000 health, (4) runs the item-4 curl and prints hit count. Document in data_platform/README.md how to restart gist-test with GIST_PLATFORM_URL=http://host.docker.internal:8000 (find how gist-test gets its env in gist-desktop; do not edit gist-desktop). OWNER PART: create the root .env with real Gemini + demo Pinecone keys and RabbitMQ settings; restart gist-test with GIST_PLATFORM_URL. No git writes by Codex.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 scripts/start-search.ps1 exists and fails with a clear message when a required key name is missing
- [ ] #2 curl from demo item 4 returns 5 hits with title, channel, score, snippet
- [ ] #3 Gist Ask on http://localhost:8003 shows sources from platform search (not word overlap)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
PASS: launcher rejects a missing root .env or required key name before Docker. Test doubles verified Compose up, health, and the item-4 query with five hits. Docker metadata confirmed gist-test api, port 8003, and its base Compose file. SPEC-GAP: owner must provide the root .env, run ./scripts/start-search.ps1, and apply the Gist override and Ask check in data_platform/README.md. Live criteria #2 and #3 remain open.

The README override was parsed with docker compose config on a fixture. It set GIST_PLATFORM_URL on api and preserved the base service environment.
<!-- SECTION:NOTES:END -->
