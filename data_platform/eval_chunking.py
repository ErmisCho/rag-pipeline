"""Compare fixed and semantic transcript chunks using video-level retrieval."""
import argparse
import hashlib
import json
import time
from urllib.error import HTTPError
import math
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
EVAL = Path("eval")


def semantic_chunk(sentences, vectors, max_chars=1000):
    if max_chars < 1 or len(sentences) != len(vectors):
        raise ValueError("positive max_chars and one vector per sentence required")
    if not sentences:
        return []
    similarities = [sum(a * b for a, b in zip(left, right))
                    for left, right in zip(vectors, vectors[1:])]
    ordered = sorted(similarities)
    position = 0.2 * (len(ordered) - 1)
    threshold = (ordered[math.floor(position)] * (1 - position % 1)
                 + ordered[math.ceil(position)] * (position % 1)) if ordered else 0
    pieces, current = [], ""
    for i, sentence in enumerate(sentences):
        if i and similarities[i - 1] < threshold and current:
            pieces.append(current)
            current = ""
        # shortcut: hard-split unusually long sentences, preserve words by upgrading to offset-based chunks.
        while len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = ""
        current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def retrieval_metrics(rankings, expected):
    if len(rankings) != len(expected):
        raise ValueError("one ranking per expected video required")
    if not expected:
        return {"hit_at_5": 0.0, "mrr": 0.0}
    hits = sum(video in ranking[:5] for ranking, video in zip(rankings, expected))
    reciprocal = sum(next((1 / (i + 1) for i, candidate in enumerate(ranking[:10])
                           if candidate == video), 0) for ranking, video in zip(rankings, expected))
    return {"hit_at_5": hits / len(expected), "mrr": reciprocal / len(expected)}


def retrieve(index, queries):
    # shortcut: exhaustive Python scoring fits this library, use a vector index for larger collections.
    return [[index[i]["video_id"] for i in sorted(
        range(len(index)), key=lambda i: sum(a * b for a, b in zip(queries_vector, index[i]["embedding"])),
        reverse=True)[:10]] for queries_vector in queries]


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def ollama_embed(texts, task):
    prefix = "search_query: " if task == "RETRIEVAL_QUERY" else "search_document: "
    vectors = []
    for start in range(0, len(texts), 64):
        data = json.dumps({"model": "nomic-embed-text", "input": [
            prefix + text for text in texts[start:start + 64]]}).encode("utf-8")
        request = Request(os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
                          + "/api/embed", data=data, headers={"Content-Type": "application/json"})
        for attempt in range(5):  # Ollama on Windows sometimes fails with a transient socket error
            try:
                with urlopen(request, timeout=300) as response:
                    batch = json.load(response)["embeddings"]
                break
            except HTTPError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        if len(batch) != len(texts[start:start + 64]):
            raise ValueError("Ollama returned the wrong number of embeddings")
        for vector in batch:
            norm = math.sqrt(sum(value * value for value in vector))
            if not norm:
                raise ValueError("Ollama returned a zero-length embedding")
            vectors.append([value / norm for value in vector])
    return vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft-questions", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    import gemini
    import spark

    embedder = os.environ.get("EVAL_EMBEDDER", "ollama").lower()
    if embedder not in ("ollama", "gemini"):
        raise ValueError("EVAL_EMBEDDER must be ollama or gemini")

    EVAL.mkdir(exist_ok=True)
    lake = Path(os.environ.get("LAKE", "/app/data/lake"))
    session = spark.session("eval_chunking")
    try:
        videos = [row.asDict(recursive=True) for row in session.read.format("delta").load(
            str(lake / "silver/videos")).select("id", "title", "transcript", "lesson", "key_points").collect()]
        videos.sort(key=lambda video: str(video["id"]))
        question_path = EVAL / "questions.json"
        if args.draft_questions:
            if question_path.exists() and not args.force:
                print(f"{question_path} exists; use --force to replace it")
                return
            selected = sorted(videos, key=lambda video: not bool((video["lesson"] or "").strip()))[:20]
            questions = []
            for video in selected:
                prompt = ("Write exactly one specific factual question answerable from this transcript, "
                          "but not from the title alone. Return only the question.\n"
                          f"Title: {video['title']}\nLesson: {video['lesson']}\n"
                          f"Key points: {json.dumps(video['key_points'], ensure_ascii=False)}\n"
                          f"Transcript: {(video['transcript'] or '')[:3000]}")
                questions.append({"video_id": video["id"], "title": video["title"],
                                  "question": gemini.generate(prompt)})
            write_json(question_path, questions)
            print(f"Wrote {len(questions)} questions to {question_path}")
            return
        if not question_path.exists():
            raise SystemExit("Run with --draft-questions first")
        questions = read_json(question_path, [])
        if not questions:
            raise SystemExit("No evaluation questions found")
        fixed = [row.asDict(recursive=True) for row in session.read.format("delta").load(
            str(lake / "gold/chunk_embeddings")).select("video_id", "text", "embedding").collect()]
        stats = {"fixed": {"calls": 0, "texts": 0}, "semantic": {"calls": 0, "texts": 0},
                 "queries": {"calls": 0, "texts": 0}}

        def embed(texts, task, category):
            if not texts:
                return []
            stats[category]["calls"] += math.ceil(len(texts) / (64 if embedder == "ollama" else 100))
            stats[category]["texts"] += len(texts)
            return ollama_embed(texts, task) if embedder == "ollama" else gemini.embed(texts, task)

        def cached(path, video_id, texts, category="semantic"):
            cache = read_json(path, {})
            key = str(video_id)
            fingerprint = hashlib.sha256(json.dumps(
                ["nomic-embed-text" if embedder == "ollama" else os.environ.get("EMBED_MODEL", "gemini-embedding-001"), texts],
                ensure_ascii=False).encode("utf-8")).hexdigest()
            if key not in cache or cache[key]["fingerprint"] != fingerprint:
                cache[key] = {"fingerprint": fingerprint,
                              "vectors": embed(texts, "RETRIEVAL_DOCUMENT", category)}
                write_json(path, cache)
            return cache[key]["vectors"]

        if embedder == "ollama":
            vectors = cached(EVAL / f"fixed_vectors.{embedder}.json", "fixed",
                             [row["text"] for row in fixed], "fixed")
            for row, vector in zip(fixed, vectors):
                row["embedding"] = vector

        semantic = []
        for video in videos:
            transcript = (video["transcript"] or "").strip()
            sentences = SENTENCE_END.split(transcript) if transcript else []
            vectors = cached(EVAL / f"sentence_vectors.{embedder}.json", video["id"], sentences)
            chunks = semantic_chunk(sentences, vectors)
            embeddings = cached(EVAL / f"semantic_vectors.{embedder}.json", video["id"], chunks)
            semantic.extend({"video_id": video["id"], "text": text, "embedding": vector}
                            for text, vector in zip(chunks, embeddings))
        queries = embed([q["question"] for q in questions], "RETRIEVAL_QUERY", "queries")
        expected = [q["video_id"] for q in questions]
        results = {"embedder": embedder}
        print(f"{'index':<10} {'hit@5':>7} {'MRR':>7} {'chunks':>8} {'mean chars':>11} {'calls':>7} {'texts':>7}")
        for name, index in (("fixed", fixed), ("semantic", semantic)):
            metrics = retrieval_metrics(retrieve(index, queries), expected)
            metrics.update(chunk_count=len(index), mean_chunk_length=(
                sum(len(row["text"]) for row in index) / len(index) if index else 0),
                embedding_usage=stats[name])
            results[name] = metrics
            print(f"{name:<10} {metrics['hit_at_5']:>7.2f} {metrics['mrr']:>7.2f} "
                  f"{len(index):>8} {metrics['mean_chunk_length']:>11.1f} "
                  f"{stats[name]['calls']:>7} {stats[name]['texts']:>7}")
        results["query_embedding_usage"] = stats["queries"]
        print(f"query embeddings: {stats['queries']['calls']} calls, {stats['queries']['texts']} texts")
        write_json(EVAL / "results.json", results)
        a, b = results["fixed"], results["semantic"]
        print(f"chunk eval ({embedder}): fixed hit@5 {a['hit_at_5']:.2f} MRR {a['mrr']:.2f} ({a['chunk_count']} chunks) | "
              f"semantic hit@5 {b['hit_at_5']:.2f} MRR {b['mrr']:.2f} ({b['chunk_count']} chunks)")
    finally:
        session.stop()


if __name__ == "__main__":
    main()
