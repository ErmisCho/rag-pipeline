"""The only place that talks to Gemini (plain REST, no SDK). Jobs call embed() and generate()."""
import json
import math
import os
import time
import urllib.error
import urllib.request

BASE = "https://generativelanguage.googleapis.com/v1beta/models"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
TEXT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DIM = 768  # Pinecone index and KMeans both use this size


def secret(name):
    if os.environ.get("KEY_VAULT_URL"):
        import notebookutils
        value = notebookutils.credentials.getSecret(
            os.environ["KEY_VAULT_URL"], name.replace("_", "-"))
    else:
        value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def _keys():
    if os.environ.get("KEY_VAULT_URL"):
        pool = secret("GEMINI_API_KEYS")
    else:
        pool = secret("GEMINI_API_KEYS" if os.environ.get("GEMINI_API_KEYS") else "GEMINI_API_KEY")
    return [k.strip() for k in pool.split(",") if k.strip()]


_current = 0  # index of the key in use; moves on when a key hits its quota


def _post(url, body, rounds=8):
    global _current
    keys = _keys()
    for attempt in range(rounds):
        for _ in range(len(keys)):  # 429 on one key: fail over to the next, like Gist's call_with_failover
            req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
                "Content-Type": "application/json", "x-goog-api-key": keys[_current % len(keys)]})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 503):
                    raise
                _current += 1
        if attempt == rounds - 1:
            raise RuntimeError(f"all {len(keys)} Gemini keys rate-limited or overloaded")
        time.sleep(min(60, 2 ** attempt * 15))  # every key refused (per-minute limits): wait 15, 30, then 60 s


def embed(texts, task="RETRIEVAL_DOCUMENT"):
    """One unit-length 768-d vector per text. task: RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY or CLUSTERING."""
    out = []
    for i in range(0, len(texts), 100):  # API maximum per batch
        reqs = [{"model": f"models/{EMBED_MODEL}", "content": {"parts": [{"text": t}]},
                 "taskType": task, "outputDimensionality": DIM} for t in texts[i:i + 100]]
        for e in _post(f"{BASE}/{EMBED_MODEL}:batchEmbedContents", {"requests": reqs})["embeddings"]:
            norm = math.sqrt(sum(v * v for v in e["values"])) or 1.0
            out.append([v / norm for v in e["values"]])  # below 3072 dims Gemini vectors aren't normalised
    return out


def generate(prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    r = _post(f"{BASE}/{TEXT_MODEL}:generateContent", body)
    return r["candidates"][0]["content"]["parts"][0]["text"].strip()
