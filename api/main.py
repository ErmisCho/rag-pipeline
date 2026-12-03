import contextvars
import logging
import os
import time
import uuid
from typing import List

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.jobs import RedisJobStatusStore
from backend.core import answer_with_docs, run_llm, search_docs
from backend.rabbitmq import (
    build_crawl_job_message,
    build_ingest_job_message,
    load_rabbitmq_settings,
    publish_crawl_job,
    publish_ingest_job,
)
from backend.selection import run_answer_with_selection_and_retry
from .schemas import (
    AskRequest,
    AskResponse,
    Citation,
    CrawlRequest,
    CrawlResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    JobStatusResponse,
    SearchRequest,
    SearchResponse,
    VideoHit,
    VideoSearchRequest,
)

request_id_var = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("api")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s request_id=%(request_id)s %(message)s"
    )
    handler.setFormatter(formatter)
    handler.addFilter(RequestIdFilter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logging()
app = FastAPI(title="RAG API", version="0.1.0")


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    token = request_id_var.set(request_id)
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["x-request-id"] = request_id
    return response


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse()


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str):
    store = RedisJobStatusStore()
    record = store.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**vars(record))


@app.post("/ingest", response_model=IngestResponse, status_code=202)
async def ingest(payload: IngestRequest):
    start = time.perf_counter()
    try:
        settings = load_rabbitmq_settings()
        message = build_ingest_job_message(
            doc_id=payload.doc_id,
            text=payload.text,
            metadata=payload.metadata,
        )
        logger.info(
            "stage=ingest job_create_start queue=%s doc_id=%s job_id=%s",
            settings.queue_ingest,
            payload.doc_id,
            message.job_id,
        )
        store = RedisJobStatusStore()
        record = store.create_job(
            job_id=message.job_id,
            kind=message.kind,
            queue=settings.queue_ingest,
        )
        logger.info(
            "stage=ingest job_created status=%s queue=%s doc_id=%s job_id=%s",
            record.status,
            record.queue,
            payload.doc_id,
            message.job_id,
        )
        try:
            logger.info(
                "stage=ingest publish_start queue=%s doc_id=%s job_id=%s",
                settings.queue_ingest,
                payload.doc_id,
                message.job_id,
            )
            publish_ingest_job(
                doc_id=payload.doc_id,
                text=payload.text,
                metadata=payload.metadata,
                settings=settings,
                job_id=message.job_id,
            )
            logger.info(
                "stage=ingest publish_complete queue=%s doc_id=%s job_id=%s",
                settings.queue_ingest,
                payload.doc_id,
                message.job_id,
            )
        except Exception as exc:
            store.update_job(job_id=message.job_id, status="failed", error=str(exc))
            logger.exception(
                "stage=ingest publish_failed queue=%s doc_id=%s job_id=%s",
                settings.queue_ingest,
                payload.doc_id,
                message.job_id,
            )
            raise
    except KeyError as e:
        logger.exception("stage=ingest error=missing_env")
        raise HTTPException(
            status_code=500, detail=f"Missing env var: {e}") from e
    except Exception as e:
        logger.exception("stage=ingest error=internal")
        raise HTTPException(status_code=500, detail="Ingest enqueue failed") from e

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "stage=ingest queued=true latency_ms=%s queue=%s doc_id=%s job_id=%s",
        latency_ms,
        settings.queue_ingest,
        payload.doc_id,
        message.job_id,
    )
    return IngestResponse(**vars(record))


@app.post("/search", response_model=SearchResponse)
async def search(payload: SearchRequest):
    start = time.perf_counter()
    try:
        results = search_docs(payload.query, top_k=payload.top_k)
    except Exception as e:
        logger.exception("stage=search error=internal")
        raise HTTPException(status_code=500, detail="Search failed") from e

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(f"stage=search latency_ms={latency_ms} top_k={payload.top_k}")

    citations: List[Citation] = []
    for i, (doc, score) in enumerate(results):
        metadata = doc.metadata or {}
        doc_id = str(metadata.get("doc_id")
                     or metadata.get("source") or "unknown")
        chunk_id = metadata.get("chunk_id", i)
        citations.append(
            Citation(
                doc_id=doc_id,
                chunk_id=chunk_id,
                score=float(score),
                text_snippet=doc.page_content[:200],
            )
        )
    return SearchResponse(results=citations)


def embed_question(question: str) -> list[float]:
    # Same model, 768 dims, RETRIEVAL_QUERY and unit length as data_platform/gemini.py embeds the chunks.
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])  # keep a reference: an inline Client closes mid-call
    res = client.models.embed_content(
        model=os.environ.get("EMBED_MODEL", "gemini-embedding-001"), contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768))
    values = res.embeddings[0].values
    norm = sum(v * v for v in values) ** 0.5 or 1.0  # below 3072 dims Gemini vectors aren't normalised
    return [v / norm for v in values]


def video_index():
    # PINECONE_HOST points at Pinecone Local; unset means the real index is looked up by name.
    from pinecone import Pinecone

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    return pc.Index(host=os.environ.get("PINECONE_HOST") or pc.describe_index("gist-videos").host)


@app.post("/videos/search", response_model=List[VideoHit])
async def videos_search(payload: VideoSearchRequest):
    if not os.environ.get("PINECONE_API_KEY"):
        raise HTTPException(status_code=503, detail="PINECONE_API_KEY is not set")
    try:
        res = video_index().query(vector=embed_question(payload.question), top_k=payload.top_k, include_metadata=True)
    except Exception:
        logger.exception("stage=videos_search error=internal")
        raise HTTPException(status_code=500, detail="video search failed")
    return [VideoHit(video_id=m.metadata["video_id"], title=m.metadata["title"], channel=m.metadata["channel"],
                     chunk_no=int(m.metadata["chunk_no"]), score=m.score, snippet=m.metadata["text"][:300])
            for m in res.matches]


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    search_start = time.perf_counter()
    try:
        results = search_docs(payload.query, top_k=payload.top_k)
    except Exception as e:
        logger.exception("stage=search error=internal")
        raise HTTPException(status_code=500, detail="Search failed") from e
    search_latency_ms = int((time.perf_counter() - search_start) * 1000)
    logger.info(
        f"stage=search latency_ms={search_latency_ms} top_k={payload.top_k}")
    if not results:
        logger.info(
            "stage=guardrail triggered=true reason=empty_results top_score=0 sources=0")
        return AskResponse(
            answer="Not enough evidence in the provided documents.",
            citations=[],
        )

    llm_start = time.perf_counter()
    try:
        note_threshold = float(os.environ.get("NOTE_SCORE_THRESHOLD", "0.6"))
        note_margin = float(os.environ.get("NOTE_SCORE_MARGIN", "0.05"))
        llm_result, docs_for_answer, results = run_answer_with_selection_and_retry(
            query=payload.query,
            results=results,
            note_threshold=note_threshold,
            note_margin=note_margin,
            max_docs=4,
            answer_fn=lambda docs: answer_with_docs(
                payload.query,
                documents=docs,
                chat_history=[],
            ),
            retry_search_fn=search_docs,
            retry_top_ks=[
                max(payload.top_k * 2, 20),
                max(payload.top_k * 3, 30),
            ],
            retry_max_docs=6,
            debug_log=logger.debug,
        )
    except KeyError as e:
        logger.exception("stage=llm error=missing_env")
        raise HTTPException(
            status_code=500, detail=f"Missing env var: {e}") from e
    except Exception as e:
        logger.exception("stage=llm error=internal")
        raise HTTPException(status_code=500, detail="LLM failed") from e

    llm_latency_ms = int((time.perf_counter() - llm_start) * 1000)
    logger.info(f"stage=llm latency_ms={llm_latency_ms}")

    docs_for_answer = llm_result.get("source_documents", docs_for_answer)
    allowed_ids = {id(doc) for doc in docs_for_answer}
    score_by_id = {id(doc): float(score) for doc, score in results}
    citations: List[Citation] = []
    for i, (doc, score) in enumerate(results):
        if id(doc) not in allowed_ids:
            continue
        metadata = doc.metadata or {}
        doc_id = str(metadata.get("doc_id")
                     or metadata.get("source") or "unknown")
        chunk_id = metadata.get("chunk_id", i)
        citations.append(
            Citation(
                doc_id=doc_id,
                chunk_id=chunk_id,
                score=float(score),
                text_snippet=doc.page_content[:200],
            )
        )

    note_docs_used = [
        doc for doc in docs_for_answer if (doc.metadata or {}).get("doc_id")
    ]
    if note_docs_used and not citations:
        doc = note_docs_used[0]
        metadata = doc.metadata or {}
        doc_id = str(metadata.get("doc_id")
                     or metadata.get("source") or "unknown")
        chunk_id = metadata.get("chunk_id", 0)
        score = score_by_id.get(id(doc), 1.0)
        citations.append(
            Citation(
                doc_id=doc_id,
                chunk_id=chunk_id,
                score=float(score),
                text_snippet=doc.page_content[:200],
            )
        )

    min_sources = int(os.environ.get("MIN_SOURCES", "1"))
    min_top_score = float(os.environ.get("MIN_TOP_SCORE", "0.3"))
    top_score = max((score for _, score in results), default=0.0)
    effective_min_sources = 1 if note_docs_used else min_sources
    if top_score < min_top_score or len(citations) < effective_min_sources:
        reason = "low_score" if top_score < min_top_score else "insufficient_sources"
        logger.info(
            "stage=guardrail triggered=true reason=%s top_score=%s sources=%s",
            reason,
            f"{top_score:.4f}",
            len(citations),
        )
        return AskResponse(
            answer="Not enough evidence in the provided documents.",
            citations=[],
        )

    answer = llm_result.get("result", "")
    return AskResponse(answer=answer, citations=citations)


@app.post("/crawl", response_model=CrawlResponse, status_code=202)
async def crawl(payload: CrawlRequest):
    start = time.perf_counter()
    try:
        settings = load_rabbitmq_settings()
        message = build_crawl_job_message(
            url=payload.url,
            max_depth=payload.max_depth,
            extract_depth=payload.extract_depth,
        )
        logger.info(
            "stage=crawl job_create_start queue=%s url=%s job_id=%s",
            settings.queue_ingest,
            payload.url,
            message.job_id,
        )
        store = RedisJobStatusStore()
        record = store.create_job(
            job_id=message.job_id,
            kind=message.kind,
            queue=settings.queue_ingest,
        )
        logger.info(
            "stage=crawl job_created status=%s queue=%s url=%s job_id=%s",
            record.status,
            record.queue,
            payload.url,
            message.job_id,
        )
        try:
            logger.info(
                "stage=crawl publish_start queue=%s url=%s job_id=%s",
                settings.queue_ingest,
                payload.url,
                message.job_id,
            )
            publish_crawl_job(
                url=payload.url,
                max_depth=payload.max_depth,
                extract_depth=payload.extract_depth,
                settings=settings,
                job_id=message.job_id,
            )
            logger.info(
                "stage=crawl publish_complete queue=%s url=%s job_id=%s",
                settings.queue_ingest,
                payload.url,
                message.job_id,
            )
        except Exception as exc:
            store.update_job(job_id=message.job_id, status="failed", error=str(exc))
            logger.exception(
                "stage=crawl publish_failed queue=%s url=%s job_id=%s",
                settings.queue_ingest,
                payload.url,
                message.job_id,
            )
            raise
    except Exception as e:
        logger.exception("stage=crawl error=internal")
        raise HTTPException(status_code=500, detail="Crawl enqueue failed") from e

    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info(
        "stage=crawl queued=true latency_ms=%s queue=%s url=%s job_id=%s",
        latency_ms,
        settings.queue_ingest,
        payload.url,
        message.job_id,
    )
    return CrawlResponse(**vars(record))


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
