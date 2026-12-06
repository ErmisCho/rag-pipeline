---
type: C4 Component
title: Bronze revision loads
status: stable
groma:
  id: bronze
  parent: spark-batch
  code:
    - scanner: python
      file: data_platform/bronze.py
description: Reads Gist Postgres over JDBC and appends unseen revision keys locally.
---

An overlap window catches late commits within the configured revision range. Fabric uses its Copy activity to supply Bronze instead.

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [data_platform/bronze.py](../../../../../../data_platform/bronze.py) | [Gist Postgres](../../../../../externals/gist-postgres.md "gist-postgres") | Reads source video revisions | PostgreSQL JDBC |
