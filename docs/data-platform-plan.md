# Interview plan: Gist + data platform (Zühlke, Advanced Data Engineer)

**Goal in one sentence:** show that I can build a real data pipeline (Spark, Delta Lake, Airflow,
medallion) on real messy data, and explain *why* each piece exists.

**Time:** one week. **Format:** live demo + talk.

---

## Context: why this plan exists

**Where things stand**
- **Gist** is my app: it summarizes YouTube videos, with a phone app and a desktop app. It's built and in use.
- **rag-pipeline** is an older project (April 2026): a document Q&A app.
- The job (Zühlke, Advanced Data Engineer) is about moving and cleaning large amounts of data, not about building apps.

**The gap.** The job ad asks for Spark, Delta Lake, Airflow, Fabric or Databricks, and Power BI. Neither my CV
nor Gist shows these yet.

**The idea.** Gist already holds real, messy data: 320 videos with transcripts and summaries. Build a data
pipeline on that data in rag-pipeline. That gives a real dataset and a real reason for every tool.

**Key terms in plain words**
- **Data pipeline:** a program that regularly copies data, cleans it and prepares it for use.
- **Medallion architecture:** three layers, each with one job. **Bronze** is a raw copy, **silver** is
  cleaned (duplicates removed, text split into chunks), **gold** is ready to use (analytics tables and
  embeddings, which turn text into numbers so it can be searched by meaning). When something breaks, I know
  which layer to look at.
- **Spark (PySpark / Scala):** processes data spread across many machines. The job ad wants both languages.
- **Delta Lake:** tables stored as files, with safe updates (`MERGE`), so a re-run never duplicates data.
- **Airflow:** a scheduler. "Run bronze, then silver, then gold every day, and retry if a step fails."
- **Microsoft Fabric:** Microsoft's cloud data platform. Spark, Delta tables and Power BI in one place.
  The demo runs on F2 capacity in France Central.
- **Power BI:** Microsoft's dashboard tool, used a lot by clients.

**Why these choices**
- **Why not Spark inside Gist?** I measured: all 320 summaries fit in one AI request. Gist doesn't need it.
  Measuring first and then choosing is the point.
- **Why rag-pipeline?** Gist stays simple, and the platform takes over only when the data grows.
- **Why Fabric?** One capacity covers Spark (Python and Scala), Delta and Power BI.
  Databricks Free Edition has no Scala and no Power BI.
- **Why batch first, Kafka last?** A daily run is enough for video summaries. Streaming adds risk in a
  one-week build, so I explain it in the talk instead.

**The pitch in one line:** "I built a simple app, measured when it would need a data platform, and built
that platform with the tools you use."

## Also good to know

- **Be honest about Spark.** It isn't on my CV. Say "I learned it for this project, and here is what
  surprised me" (e.g. lazy evaluation, shuffles). That beats pretending.
- **The data is small. Say it first.** 320 videos is tiny for Spark. Owning that ("I'd use DuckDB at this
  size, but here is the path to scale") shows judgement.
- **Privacy.** The data is my own watch history. Keep the repo's data files out of git, and show the
  interest profile only in the demo. The platform reads Gist's database through a **read-only user**. That's
  also a good security talking point.
- **The interview will go beyond my project.** Revise the basics:
  - **SQL:** window functions, joins, `GROUP BY`
  - **Spark:** partitions, shuffles, lazy evaluation, broadcast joins
  - **Delta:** the transaction log, time travel, `OPTIMIZE`
  - **Airflow:** idempotent tasks, backfills, retries
  - **Data modelling:** star schema, slowly changing dimensions
- **German is required.** Prepare the pitch and the trade-offs in German too.
- **Day 1 has to start now.** The week is tight. If time runs short, cut Kafka first, never the tests or the
  README.

---

## The story

> "Gist is a simple app: 320 videos fit in one AI request, so it needs no big-data tooling.
> When the data grows, rag-pipeline takes over as the data platform. Here is the measurement,
> here is the platform, and here is the switch."

```mermaid
flowchart LR
    subgraph GIST["Gist (exists, stays simple)"]
        PHONE["Android app<br/>Kotlin, Room"]
        WEB["Web UI<br/>Vue"]
        API["API + worker<br/>FastAPI, Gemini"]
        PG[("Postgres<br/>videos, transcripts,<br/>summaries, job queue")]
        ASK["Ask: video / folder / library<br/>(direct, no RAG)"]
        PHONE -- sync --> API
        WEB --> API --> PG
        API --> ASK
    end

    subgraph RAG["rag-pipeline (exists)"]
        DOC["Docs Q&A app<br/>FastAPI, RabbitMQ, Redis"]
        PC[("Pinecone<br/>vector store")]
        ST["Streamlit UI"]
        DOC --> PC
    end

    subgraph PLAT["rag-pipeline/data_platform (local)"]
        B["Day 1 BRONZE<br/>PySpark JDBC read<br/>→ Delta table"]
        S["Day 2 SILVER<br/>clean, chunk (PySpark)<br/>dedupe (Scala Spark)<br/>Delta MERGE + checks"]
        G["Day 3 GOLD<br/>analytics tables<br/>+ Gemini embeddings"]
        AF["Day 4 Airflow DAG<br/>daily + backfill"]
        B --> S --> G
        AF -. runs .-> B & S & G
    end

    subgraph FAB["Microsoft Fabric (F2, France Central)"]
        CP["Copy: full bronze snapshot"]
        NB["Sequential notebooks<br/>Spark Python + Scala"]
        OL[("OneLake<br/>Delta tables")]
        PBI["Power BI report<br/>gist_learning"]
        CP --> NB --> OL --> PBI
    end

    ABOUT["Day 5 'Ask about me' (#79)"]
    KF["Optional: Kafka<br/>'video summarized' events"]

    PG -- "revision watermark" --> B
    PG -- "full snapshot" --> CP
    G -- vectors --> PC
    NB -- vectors --> PC
    PC -- "search()" --> ABOUT
    ABOUT --> ASK
    API -. events .-> KF -. stream .-> B

    classDef exists fill:#e0e0e0,stroke:#757575,color:#000
    classDef bronze fill:#cd7f32,stroke:#8b5a2b,color:#fff
    classDef silver fill:#c0c0c0,stroke:#808080,color:#000
    classDef gold fill:#ffd700,stroke:#b8860b,color:#000
    classDef orch fill:#4a90d9,stroke:#2c5f99,color:#fff
    classDef payoff fill:#5cb85c,stroke:#3d8b3d,color:#fff
    classDef optional fill:#fff,stroke:#9b59b6,stroke-dasharray:5 5,color:#000
    class PHONE,WEB,API,PG,ASK,DOC,PC,ST exists
    class B bronze
    class S silver
    class G gold
    class AF orch
    class ABOUT,NB,OL,PBI payoff
    class KF optional
```

**Colours:** grey = exists today · bronze/silver/gold = days 1 to 3 · blue = day 4 ·
green = day 5 (Fabric, Power BI, Ask about me) · dashed = optional. (The diagram renders on GitHub and in VS Code's Markdown preview.)

**Rule:** the platform only reads from Gist. Gist works without it.

### Why this technology, and not the alternative

| Where | Use | Why | Not this, because |
|---|---|---|---|
| Processing | **PySpark** | Named in the job ad. The same code runs on Databricks and Fabric. | **pandas / DuckDB:** honestly fast enough at 320 videos, but single-machine with no path to a cluster. I say this in the talk. |
| One silver job | **Spark in Scala** (clean, dedupe, validate, merge) | Typed `VideoFields` keep the quality rules small and testable. Fabric runs the same Scala job. | **Everything in Python:** simpler, but doesn't show Scala. |
| Storage | **Delta Lake** | `MERGE` makes re-runs safe. It enforces the schema and keeps old versions (time travel). It's the native format of Databricks and Fabric. | **Plain Parquet:** no `MERGE` and no transactions. **Iceberg:** equally good, but Delta is what both platforms in the ad use natively. |
| Ingestion | **Local JDBC + `rev` watermark and overlap. Fabric Copy + full snapshot overwrite.** | Incremental reads preserve observed revisions locally. The small Fabric source is cheap to copy in full. | **CDC with Debezium:** row-level change streams are overkill for one database and a daily run. |
| Data quality | **Typed Scala rules and a rejected-rows table** | Good rows keep flowing while bad rows retain a reason for review. | **Great Expectations:** a large framework for a handful of rules. |
| Orchestration | **Airflow locally, Fabric Data Pipeline in the cloud** | Airflow schedules the daily Docker jobs and shows their logs. Fabric runs Copy and the notebooks in order. | **cron:** lacks task dependencies and run history out of the box. |
| Embeddings | **Gemini embeddings** (Ollama when offline) | Already used in rag-pipeline, and the free tier is enough. | **OpenAI:** another paid account for no gain. |
| Vector store | **Pinecone** | Already in rag-pipeline, managed, your earlier choice. | **pgvector:** would also work, but it would put load on Gist's database, which should stay simple. |
| Dashboard | **Power BI Direct Lake** (in Fabric) | Reads the Gold Delta tables in OneLake directly. | **Streamlit:** already in rag-pipeline, but clients ask for Power BI. **Superset:** another server to run. |
| Runtime | **Docker Compose** | Spark on Windows is painful, and one command starts everything. | **Local install:** breaks across machines. |
| Streaming (optional) | **Kafka** | A replayable log that Spark Structured Streaming reads natively. In the ad. | **RabbitMQ (already there):** deletes messages once read, so you can't replay or re-process them. |
| Cloud | **Microsoft Fabric F2** (France Central) | One capacity runs Spark, stores Delta tables in OneLake and serves Power BI. Pause the capacity when idle. | **Separate Spark and BI services:** more setup for this demo. |

---

## Day by day

Each day has a "done when" test. If it isn't met, the day isn't done.

| Day | Build | Done when |
|---|---|---|
| 1 | **Bronze.** Set up `data_platform/` in rag-pipeline. A PySpark job copies videos, transcripts and summaries from Gist's Postgres into Delta tables, loading unseen revisions. | Running it twice gives the same row count. A test proves it. |
| 2 | **Silver.** Clean, dedupe and validate in a **Scala** Spark job that writes with `MERGE`. Split transcripts into chunks in PySpark. | Rerunning creates no duplicates. Bad rows are quarantined with a reason while good rows continue. |
| 3 | **Gold.** (a) Analytics: videos per channel and topic per week, plus an "interest profile" over time. (b) A chunk + embedding table. | You can answer "what did I watch most in October?" with one SQL query. |
| 4 | **Airflow.** A DAG runs Bronze through Gold vectors daily. Gold resumes from its own watermark on every run. pytest runs on local Spark in Compose. | The DAG runs green in the Airflow UI. All tests pass. |
| 5 | **Cloud + payoff.** Run the same Silver and Gold jobs on Fabric F2, writing OneLake Delta tables. Build a **Power BI** report on the Gold tables. Gist's "Ask about me" uses the platform when it's configured. | The pipeline runs in Fabric, the Power BI report shows video counts and watch time, and a question in Gist cites videos found through the platform. |
| 6 | **Demo prep.** README with an architecture diagram, plus what, why and how. A 5-minute demo script. A recorded backup video. | The demo runs start to finish in under 5 minutes, twice in a row. |
| 7 | **Practice.** Mock questions on Spark, Delta, medallion, batch vs. streaming, and the project. Practise the pitch in German too. | You can explain every box in the diagram without notes, in English and German. |

---

## The 5-minute demo

1. **(30 s)** The problem: I watch many videos and forget them, so Gist summarizes them.
2. **(60 s)** Live in Gist: add a video, see the summary, ask a question.
3. **(90 s)** The platform: the Airflow DAG run, then Bronze, Silver and Gold tables, then how a bad row is quarantined.
4. **(60 s)** The same pipeline in Fabric, then the `gist_learning` Power BI report, then "Ask about me" answered with cited videos.
5. **(60 s)** The trade-offs (below).

## The trade-offs to say out loud

- **Why not Spark from the start?** 320 videos is about 214k characters. One request handles it. I measured before building.
- **Why Delta Lake?** Safe re-runs (`MERGE`), schema enforcement, and time travel for debugging.
- **Why medallion?** Each layer has one job, so a bug is easy to locate and a re-run is cheap.
- **Batch or streaming?** Batch is enough for daily summaries. Kafka would matter if answers had to be fresh within seconds.
- **What changes at 1,000 times the data?** It already runs on Fabric. Scale the capacity, partition by date, and keep the embeddings in Pinecone.
- **Why Fabric and not Databricks or Snowflake?** One capacity covers Spark, Delta and Power BI. The Delta tables are an open format, so Databricks or Snowflake could read compatible tables.

## Things that can go wrong

- **The live demo breaks:** use the recorded backup video.
- **Spark on Windows is painful:** run everything in Docker from day 1.
- **Capacity availability varies by region.** The demo uses F2 in France Central for Lakehouse, Spark and Power BI.
- **The Fabric capacity may be paused before the demo.** Resume it before showing the pipeline or the report.
- **The week runs short:** cut Kafka and Databricks first (they're optional). Never cut the tests or the README.

## Job ad to project mapping

| Job ad asks for | Where I show it |
|---|---|
| Spark (Python and Scala), Delta Lake, medallion | Days 1 to 3 |
| Fabric capacity, Power BI | Day 5 |
| Databricks, Snowflake | In the talk: the same Delta and Spark code |
| Airflow, batch vs. streaming | Day 4 batch. Kafka is not built |
| FastAPI, Python, SQL, relational + non-relational | Gist API, Postgres, gold SQL, Pinecone |
| Unstructured data (text) | Transcripts, chunks, embeddings |
| Explaining what, why and how to stakeholders | The trade-offs above |
| Agile, DevOps, AI-assisted engineering | Daily increments, CI, tests, Claude/Codex workflow |
| German + English | Practise the pitch in both |

## Architecture decisions: what to say in the interview

Gist's decisions are recorded in its ADRs (`gist-desktop/docs/adr/`) and checked against the code.
The data platform runs locally and in Fabric. See the [architecture decisions study guide](architecture-decisions.md).

**The one idea:** "Gist is deliberately simple: one database, no extra services. I measured that the
whole library fits in one AI request, so it needs no big-data tooling. When it grows, rag-pipeline
becomes the data platform."

### Gist (built)

| Decision | Why | Rejected alternative |
|---|---|---|
| Postgres holds everything: library, job queue, settings (ADR-0001) | Saving a transcript and moving its status commit in one transaction | Celery + Redis/RabbitMQ: two more services, job state split across two systems |
| Job queue in Postgres: `FOR UPDATE SKIP LOCKED` + 60 s leases (ADR-0002) | Each job runs on exactly one worker; a crash resumes without refetching; 3 workers in parallel | Holding the row lock for the whole job: a transaction open for minutes |
| Fenced writes (a write only lands if the worker still holds the lease) | A worker that lost its job can't overwrite it, so duplicate runs are harmless | None recorded; the standard fix for "zombie workers" |
| One image, two roles: API and worker | One Dockerfile; scale with `--scale worker=N` | Microservices / Kubernetes: far too much for one user |
| Live status by polling every 2 s (ADR-0003) | Jobs take minutes, so 2 s of delay doesn't matter; nothing to keep in sync | SSE / WebSocket: lots of machinery to save under 2 s |
| Gemini fast mode (ADR-0009) | Measured: one request summarizes a 15-min talk in 34 s, versus minutes before | Ollama by default: data stays local, but slow. Now the fallback without keys |
| "Ask" by word overlap, no embeddings (ADR-0005) | Measured: 320 videos = 214k characters, which fits in one request | pgvector embeddings: better recall, one more pipeline. Named as the upgrade |
| API keys write-only, never logged or put in a URL (ADR-0007) | A test checks every response and log for a test key | Encryption with a key in the same env file: protects nothing |
| Azure hosting (ADR-0008) | **Proposed, not built.** Don't present it as running | |

### Data platform (built)

| Decision | Why |
|---|---|
| Medallion: bronze (raw), silver (clean), gold (ready to use) | Each layer can be rebuilt from the one below; when something breaks, you know where to look |
| PySpark + one Scala job | The job ad asks for both. Be honest: pandas/DuckDB would do at this size; Spark is the path to scale |
| Delta Lake with `MERGE` (update or insert) | Re-running a load creates no duplicates; history lets you view past versions |
| Local `rev` watermark and Fabric Copy snapshot | Read unseen revisions locally and use Overwrite in Fabric. Silver updates existing live rows only for a higher `rev` |
| Airflow | Daily Docker jobs, run history, and task logs |
| Microsoft Fabric (F2, France Central) | Copy, Spark (Python + Scala), Delta and Power BI on one capacity |
| Batch | Daily is enough for video summaries. Kafka streaming is not built |
| Read-only database user for Gist's data | Gist stays untouched; also a security talking point |

### Likely questions

1. **"Why Postgres as the queue when rag-pipeline uses RabbitMQ?"** Different constraints. Gist needs
   job state and data to commit together. rag-pipeline separates ingestion from querying, so the API
   never waits. This is the easiest trap they can set.
2. **"Why not Spark inside Gist?"** "I measured it: 320 videos, 214k characters. Choosing Spark
   without measuring would be the wrong call."
3. **"What happens at 100x?"** Ollama runs one call at a time behind a database lock. Gemini jobs
   already run in parallel, limited by API quota. "Ask" would need embeddings and the platform.
4. **"What if a job runs twice?"** Fenced writes and Delta `MERGE` make it safe.
5. **"How much did AI write?"** Honestly: you decided what to measure and what to reject. Only
   ADR-0009 records the decision as yours; confirm to yourself which others you'd say "I decided" about.

### Study first

- **P0 (must know):** the one-idea pitch, Postgres queue vs RabbitMQ, the 320-videos measurement, and the verified Fabric run.
- **P1 (should know):** how leases and fencing work, medallion + `MERGE`, why Fabric.
- **P2 (nice to know):** polling vs SSE, how keys are handled.

## Day 2 decisions: silver (decided 2026-11-30)

| Decision | Choice | Why (interview line) | Rejected alternative |
|---|---|---|---|
| Tables | `silver.videos` (one row per video, latest version) and `silver.chunks` (one row per transcript piece) | Each table has one grain (what one row means), so counts stay right | Chunk later in gold: blurs preparation and analytics |
| Scala | Scala builds `silver.videos` end to end (read new bronze rows, keep newest per video, clean, typed rules, quarantine, MERGE); Python builds `silver.chunks` from it, fully rebuilt each run | Same Spark engine and speed as Python; Scala's real wins are typed Datasets, faster custom functions and existing Scala codebases. Here: the job ad asks for it | All Python: simpler, no Scala to show |
| Deletes | Tombstoned videos are removed from silver (MERGE delete) | Silver and gold match what Gist shows. Local Bronze keeps the revisions it observed | Keep with a flag: every gold query must remember to filter |
| Bad rows | Quarantined in `silver._rejected`; the pipeline never stops, each run reports rejects grouped by reason | Good videos keep flowing; the grouped report is the safeguard. Trade-off: if the source breaks fully, gold runs on partial data | 5% circuit breaker: with ~3 videos a day one bad video stops everything |
| Alert | Airflow failure email plus the grouped reject report (email setup is a later task) | Standard, no coupling between Gist and the platform | Banner in Gist |
| Rules | id present and unique, title not empty, duration not negative (null allowed), transcript not empty when marked complete | Each one maps to a real way the import can break | |
| Cleaning | Light: remove `[Music]`-style tags, collapse whitespace, trim | Embeddings work best on natural text | Heavy (lowercase, drop fillers): hurts embeddings and citations |
| Bookmark | Silver reads only bronze rows that arrived after the newest `_loaded_at` stamp it already has, stored as a column, not a separate table | Can't drift from the data; Gist's `rev` can arrive late in bronze, arrival time can't | Separate state table: a second write that can disagree after a crash |
| Chunking | Whole sentences packed up to 1,000 characters, last sentence repeated in the next piece where it fits | Transcripts are punctuated (296 of 313 from Gemini). A piece is ~1 minute of speech, so most sit inside one topic | Semantic chunking was measured against fixed on 20 test questions |
| Build | sbt | `sbt test package` tests the rules and builds a thin jar. Spark and Delta are marked `provided` | scala-cli: right for one-off scripts and prototypes |

## Days 3 to 5 decisions (decided 2026-12-01)

| Decision | Choice | Why (interview line) | Rejected alternative |
|---|---|---|---|
| Topics | Spark MLlib KMeans on video embeddings into 12 groups, named by Gemini; retrained every 30 new videos (both numbers configurable); on retrain all videos are re-assigned and old versions kept | Topics come from the data; frozen between retrains so charts stay stable | LLM label per video (~460 calls, drifts); retrain every run (charts reshuffle) |
| Gold model | Star schema: `fact_video_added` + `dim_date`, `dim_topic`, `dim_channel` | Power BI's preferred shape; any new question without new tables | One table per question |
| Gold timing | Incremental: Delta watermark in `gold/_state`, up to `GOLD_MAX_BATCH` changed videos per run (default 2,000), `MERGE` on `video_id`, delete facts absent from Silver. No date argument | Bound the changed-video work and resume it on the next run | Date-based backfills or full rebuilds |
| Chunk eval | 20 test questions drafted by Claude, skimmed by the owner; fixed vs semantic chunking measured | Add cost only after a measurement shows it pays | |
| Airflow | Official CeleryExecutor setup (workers via Redis) | Hands-on with what companies run; explain Local/Kubernetes as alternatives | LocalExecutor light setup |
| Airflow tasks | DockerOperator runs the platform image per task | Airflow only schedules; jobs run exactly as in tests. Trade-off: Docker access (Kubernetes pods in production) | Spark inside the Airflow image; separate Spark cluster |
| Kafka | Skipped; future task | Batch is enough for daily summaries | |
| Fabric account | Free work account (Entra); steps researched by Claude, created by the owner | The trial needs a work or school account | |
| Data into Fabric | On-premises data gateway + full Postgres snapshot into `bronze_videos` in Overwrite mode. Copy casts `id::text`, uses `array_to_string` for `key_points`, and adds `now() AS _loaded_at` | Lakehouse needs compatible types. A small full snapshot is simple to operate | Upload local bronze files |
| Code in Fabric | Python wheel + Scala jar in a Fabric Environment; notebooks are thin callers | One tested codebase, no drift | Git-synced notebooks; copy-paste |
| Fabric schedule | `gist_daily`: `copy_bronze` -> `silver_videos` -> `silver_chunks` -> `gold` -> `gold_vectors`, each after the previous step succeeds | Airflow locally, Fabric pipelines in the cloud, same Silver and Gold jobs | Manual runs |
| Secrets | Local `.env` now; Azure Key Vault in Fabric on day 5, behind one function | No secret in code or notebooks | Fabric environment variable (readable by the workspace) |
| Ask about me | Gist calls a rag-pipeline search endpoint (embeds the question, queries Pinecone), falls back to word overlap | Gist works without the platform; keys stay out of Gist | Gist queries Pinecone directly |

## Outcomes (2026-12-02 and 2026-12-03)

- The working demo used a separate Gist instance with 30 fresh videos from Fireship, AI Engineer, The Pragmatic Engineer, How Money Works, Kurzgesagt, and TED. The demo notes record a green Airflow 3.4.0 backfill. Bronze appended 30 rows, Silver merged 30 videos and built 2,099 chunks, and Gold built 30 facts for 2026-12-01 with topics v1. The vector job embedded 2,099 chunks. The demo recorded 2,099 Pinecone upserts into `gist-videos` (768-dimensional cosine, `gemini-embedding-001`).
- The topic retrain produced v2 and kept v1 with `is_current=false`. Search found The Pragmatic Engineer for Anthropic, How Money Works for debt default, and the TED talk for friendship. Gist's **Ask about me** uses `POST /videos/search` when `GIST_PLATFORM_URL` is set and falls back to word overlap (Gist Desktop PR #81).
- The 20-question chunking evaluation used local Ollama `nomic-embed-text` after the Gemini daily embedding quota ran out. Fixed and semantic both scored 1.00 hit@5 and 0.97 MRR (0.975 in the saved results). Fixed produced 2,099 chunks versus 3,508 for semantic. Keep fixed for about 40% fewer chunks and chunk embeddings. [Saved results](../data_platform/eval/results.json)
- Fabric ran end to end on F2 in France Central in `gist-platform`. Copy took 39 seconds. Silver merged 30 videos, rejected zero, and produced 2,099 chunks from 30 videos. Gold built 30 facts, and `gold_vectors` embedded and upserted 2,099 vectors to Pinecone. [Fabric README](../data_platform/fabric/README.md)
- The `gist_gold` Direct Lake semantic model relates `gold_fact_video_added` to `gold_dim_date`, `gold_dim_channel`, and `gold_dim_topic` via three many-to-one relationships on their respective keys. It omits embeddings and model tables. The `gist_learning` report shows videos per topic and channel, watch time by channel (sum of `duration_seconds`), and total video count.
- Starting a second Spark session immediately on F2 returned HTTP 430 `TooManyRequestsForCapacity`, so the pipeline runs notebooks sequentially. Scala cells use `%%spark`, and the REPL needs classes in a named package, so the jar uses `package gist`. Fabric Environment matches libraries by filename, so bump versions on every build. The verified build used wheel version `0.1.1` and jar `silver-videos-0.1.1.jar`.
- CI packages the wheel and jar after testing. Deployment is a manual Environment upload and publish. Next steps are deployment from CI with the Fabric REST API or `fabric-cicd`, Fabric Git integration for notebooks, monitoring and alerts for failed runs, and infrastructure as code. [Data platform workflow](../.github/workflows/data-platform.yml)
