from eval_chunking import retrieval_metrics, semantic_chunk


def test_semantic_split_at_drop():
    sentences = ["One.", "Two.", "Three.", "Four."]
    vectors = [[1, 0], [1, 0], [0, 1], [0, 1]]
    assert semantic_chunk(sentences, vectors) == ["One. Two.", "Three. Four."]


def test_size_limit_preserves_sentences():
    sentences = ["First.", "Second.", "Third."]
    chunks = semantic_chunk(sentences, [[1, 0]] * 3, max_chars=10)
    assert all(len(chunk) <= 10 for chunk in chunks)
    assert " ".join(chunks) == " ".join(sentences)
    assert "".join(semantic_chunk(["abcdefghijk"], [[1, 0]], 4)) == "abcdefghijk"


def test_retrieval_metrics():
    rankings = [["x", "a"], ["x", "y", "z", "q", "r", "b"], ["x"]]
    metrics = retrieval_metrics(rankings, ["a", "b", "c"])
    assert metrics["hit_at_5"] == 1 / 3
    assert abs(metrics["mrr"] - (1 / 2 + 1 / 6) / 3) < 1e-12


def test_ollama_embedding_batches_prefixes_and_normalizes(monkeypatch):
    import io
    import json
    import eval_chunking

    requests = []

    def urlopen(request, **kwargs):
        payload = json.loads(request.data)
        requests.append((request.full_url, payload))
        return io.BytesIO(json.dumps({"embeddings": [[3, 4]] * len(payload["input"])}).encode())

    monkeypatch.setattr(eval_chunking, "urlopen", urlopen)
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434/")
    vectors = eval_chunking.ollama_embed(["text"] * 65, "RETRIEVAL_DOCUMENT")
    assert [len(payload["input"]) for _, payload in requests] == [64, 1]
    assert requests[0] == ("http://ollama:11434/api/embed", {
        "model": "nomic-embed-text", "input": ["search_document: text"] * 64})
    assert vectors == [[0.6, 0.8]] * 65
    eval_chunking.ollama_embed(["question"], "RETRIEVAL_QUERY")
    assert requests[-1][1]["input"] == ["search_query: question"]
