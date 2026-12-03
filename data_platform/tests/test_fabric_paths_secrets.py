import sys
from types import SimpleNamespace

import gemini
import paths


def test_layouts(monkeypatch):
    monkeypatch.delenv("LAYOUT", raising=False)
    assert paths.table("gold", "dim_date") == "/app/data/lake/gold/dim_date"
    assert paths.table("gold", "dim_date", "/custom") == "/custom/dim_date"
    assert paths.model("topics/v1", "/custom") == "/custom/_models/topics/v1"
    monkeypatch.setenv("LAYOUT", "fabric")
    assert paths.table("silver", "_rejected") == "Tables/silver_rejected"
    assert paths.model("topics/v1") == "Files/_models/topics/v1"


def test_secrets(monkeypatch):
    monkeypatch.delenv("KEY_VAULT_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "local")
    assert gemini._keys() == ["local"]
    calls = []
    def get_secret(vault, name):
        calls.append((vault, name))
        return "one, two"
    monkeypatch.setitem(sys.modules, "notebookutils", SimpleNamespace(credentials=SimpleNamespace(getSecret=get_secret)))
    monkeypatch.setenv("KEY_VAULT_URL", "vault")
    assert gemini._keys() == ["one", "two"]
    gemini.secret("PINECONE_API_KEY")
    assert calls == [("vault", "GEMINI-API-KEYS"), ("vault", "PINECONE-API-KEY")]
