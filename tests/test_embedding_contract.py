"""The batch job (data_platform) writes chunk vectors and the API reads them: both sides must agree.

Bug class: a different model, task type, dimension, normalisation or metadata key on one side makes
/videos/search return nothing useful, with no error anywhere.
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_platform"))

import gemini  # noqa: E402  data_platform/gemini.py, stdlib only
from api import main as api_main  # noqa: E402

RAW = [3.0, 4.0] + [0.0] * (gemini.DIM - 2)  # Gemini returns unnormalised vectors below 3072 dims


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def test_batch_and_query_embeddings_share_model_dimension_and_unit_length(monkeypatch):
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    sent = {}

    def fake_post(url, body):
        sent.update(body["requests"][0])
        return {"embeddings": [{"values": RAW}]}

    monkeypatch.setattr(gemini, "_post", fake_post)
    doc = gemini.embed(["a transcript chunk"], "RETRIEVAL_DOCUMENT")[0]

    asked = {}

    class FakeClient:
        def __init__(self, api_key):
            self.models = self

        def embed_content(self, model, contents, config):
            asked.update(model=model, task=config.task_type, dim=config.output_dimensionality)
            return NS(embeddings=[NS(values=RAW)])

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr("google.genai.Client", FakeClient)
    query = api_main.embed_question("what is spark?")

    assert sent["model"] == f"models/{gemini.EMBED_MODEL}" and asked["model"] == gemini.EMBED_MODEL
    assert sent["outputDimensionality"] == asked["dim"] == gemini.DIM == 768
    assert (sent["taskType"], asked["task"]) == ("RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY")
    assert len(doc) == len(query) == 768
    assert norm(doc) == pytest.approx(1.0) and norm(query) == pytest.approx(1.0)


def test_chunk_written_by_gold_vectors_comes_back_through_videos_search(monkeypatch):
    for name in ("delta", "delta.tables", "pyspark", "pyspark.sql", "pyspark.sql.types"):
        monkeypatch.setitem(sys.modules, name, MagicMock())  # the writer's metadata needs no Spark
    monkeypatch.delitem(sys.modules, "gold_vectors", raising=False)
    import gold_vectors

    text = "Spark splits the job into stages. " * 20
    written = gold_vectors._vector(NS(video_id="v1", chunk_no=3, text=text), [1.0, 0.0], {"v1": ("Spark intro", "ch")})

    class Index:  # stands in for Pinecone: returns what the writer stored, as the SDK shapes it
        def query(self, vector, top_k, include_metadata):
            return NS(matches=[NS(metadata=written["metadata"], score=0.8)])

    monkeypatch.setenv("PINECONE_API_KEY", "k")
    monkeypatch.setattr(api_main, "embed_question", lambda q: [1.0, 0.0])
    monkeypatch.setattr(api_main, "video_index", lambda: Index())

    response = TestClient(api_main.app).post("/videos/search", json={"question": "spark?", "top_k": 1})

    assert response.status_code == 200
    hit = response.json()[0]
    assert written["id"] == "v1:3"
    assert (hit["video_id"], hit["chunk_no"], hit["title"], hit["channel"]) == ("v1", 3, "Spark intro", "ch")
    assert hit["snippet"] == text[:300]
