---
type: C4 System
title: Gist App
status: stable
groma:
  id: gist-app
  technology: HTTPS
---

Calls the video search API for transcript excerpts that feed Ask about me.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [Gist App](gist-app.md "gist-app") | [HTTP endpoints and schemas](../systems/rag-pipeline-and-gist-data-platform/containers/fastapi/components/http-endpoints.md "http-endpoints") | Requests ranked transcript excerpts | HTTP JSON |
