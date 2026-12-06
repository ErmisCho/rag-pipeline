---
id: TASK-16
title: >-
  Test the video embedding contract between Gold vectors and /videos/search
  (architecture plan 2)
status: In Progress
assignee: []
created_date: '2026-12-06 16:54'
updated_date: '2026-12-06 17:09'
labels:
  - data-platform
dependencies: []
priority: high
ordinal: 16000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The batch job (data_platform/gemini.py) and the API (api/main.py embed_question) embed with separate clients. A drift in model, task type, dimension, normalisation or Pinecone metadata fields would silently break search.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test checks both request configs: same model and 768 dims, RETRIEVAL_DOCUMENT for chunks and RETRIEVAL_QUERY for questions, unit-length output
- [x] #2 A test feeds vectors written by gold_vectors into the real /videos/search route and gets the expected video_id, chunk_no and snippet back
- [ ] #3 Deployment smoke: a known transcript chunk indexed in a separate Pinecone test index is returned by /videos/search over HTTP
<!-- AC:END -->
