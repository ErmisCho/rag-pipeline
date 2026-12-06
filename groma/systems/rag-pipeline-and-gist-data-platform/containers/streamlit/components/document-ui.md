---
type: C4 Component
title: Document interaction
status: stable
groma:
  id: document-ui
  parent: streamlit
  code:
    - scanner: python
      file: app/main.py
description: Submits jobs, polls status, and renders cited answers.
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [app/main.py](../../../../../../app/main.py) | [api/main.py](../../../../../../api/main.py) | Submits requests and polls jobs | HTTP JSON |
