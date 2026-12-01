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
- **Microsoft Fabric:** Microsoft's cloud data platform. Spark, Delta tables and Power BI in one place, with
  a free 60-day trial.
- **Power BI:** Microsoft's dashboard tool, used a lot by clients.

**Why these choices**
- **Why not Spark inside Gist?** I measured: all 320 summaries fit in one AI request. Gist doesn't need it.
  Measuring first and then choosing is the point.
- **Why rag-pipeline?** Gist stays simple, and the platform takes over only when the data grows.
- **Why Fabric?** One free trial covers Spark (Python and Scala), Delta, Power BI and Fabric itself.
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

    subgraph PLAT["rag-pipeline/platform (new)"]
        B["Day 1 BRONZE<br/>PySpark JDBC read<br/>→ Delta table"]
        S["Day 2 SILVER<br/>clean, chunk (PySpark)<br/>dedupe (Scala Spark)<br/>Delta MERGE + checks"]
        G["Day 3 GOLD<br/>analytics tables<br/>+ Gemini embeddings"]
        AF["Day 4 Airflow DAG<br/>daily + backfill"]
        B --> S --> G
        AF -. runs .-> B & S & G
    end

    subgraph FAB["Day 5 Microsoft Fabric (60-day free trial)"]
        NB["Same notebooks<br/>Spark Python + Scala"]
        OL[("OneLake<br/>Delta tables")]
        PBI["Power BI report<br/>interest profile"]
        NB --> OL --> PBI
    end

    ABOUT["Day 5 'Ask about me' (#79)"]
    KF["Optional: Kafka<br/>'video summarized' events"]

    PG -- "only new/changed rows" --> B
    G -- vectors --> PC
    PC -- "search()" --> ABOUT
    G -- tables --> ABOUT
    ABOUT --> ASK
    API -. events .-> KF -. stream .-> B
    G -- "same code, cloud run" --> NB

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
| One silver job | **Spark in Scala** (dedupe) | The job ad asks for Python *and* Scala. Typed Datasets catch schema mistakes when the code compiles, not when it runs. Fabric runs Scala notebooks. | **Everything in Python:** simpler, but doesn't show Scala. **Databricks Free Edition:** can't run Scala at all. |
| Storage | **Delta Lake** | `MERGE` makes re-runs safe. It enforces the schema and keeps old versions (time travel). It's the native format of Databricks and Fabric. | **Plain Parquet:** no `MERGE` and no transactions. **Iceberg:** equally good, but Delta is what both platforms in the ad use natively. |
| Ingestion | **JDBC read + `updated_at` watermark** | Simple loading of only new or changed rows, enough for a daily batch. | **CDC with Debezium:** row-level change streams are overkill for one database and a daily run. |
| Data quality | **Delta CHECK constraints + PySpark assertions** | A handful of rules, no new dependency. | **Great Expectations:** a large framework for about 5 rules. |
| Orchestration | **Airflow** | In the job ad. Retries, backfills and a UI. Common in client projects. | **cron:** no retries, backfill or visibility. **Dagster / Prefect:** good, but less common at clients. |
| Embeddings | **Gemini embeddings** (Ollama when offline) | Already used in rag-pipeline, and the free tier is enough. | **OpenAI:** another paid account for no gain. |
| Vector store | **Pinecone** | Already in rag-pipeline, managed, your earlier choice. | **pgvector:** would also work, but it would put load on Gist's database, which should stay simple. |
| Dashboard | **Power BI** (in Fabric) | Named in the job ad. Reads the gold Delta tables in OneLake directly. Desktop is free, and sharing is included in the Fabric trial. | **Streamlit:** already in rag-pipeline, but clients ask for Power BI. **Superset:** another server to run. |
| Runtime | **Docker Compose** | Spark on Windows is painful, and one command starts everything. | **Local install:** breaks across machines. |
| Streaming (optional) | **Kafka** | A replayable log that Spark Structured Streaming reads natively. In the ad. | **RabbitMQ (already there):** deletes messages once read, so you can't replay or re-process them. |
| Cloud | **Microsoft Fabric** (60-day trial, then the smallest paid capacity, F2, which can be paused) | One free trial covers Spark (Python and Scala), Delta in OneLake and Power BI. No credit card needed. | **Databricks Free Edition:** free forever, but no Scala and no Power BI, and not for commercial use. **Snowflake:** a 30-day trial ($400 credit) and a third platform. Both get mentioned in the talk as "same Delta and Spark code". |

---

## Day by day

Each day has a "done when" test. If it isn't met, the day isn't done.

| Day | Build | Done when |
|---|---|---|
| 1 | **Bronze.** Set up `platform/` in rag-pipeline. A PySpark job copies videos, transcripts and summaries from Gist's Postgres into Delta tables, loading only rows changed since the last run. | Running it twice gives the same row count. A test proves it. |
| 2 | **Silver.** Clean the text, enforce the schema and split into chunks in PySpark. Remove duplicates in a **Scala** Spark job. Data-quality checks fail the run loudly. Writes use `MERGE`. | Re-running a day creates no duplicates. A bad row stops the run with a clear message. |
| 3 | **Gold.** (a) Analytics: videos per channel and topic per week, plus an "interest profile" over time. (b) A chunk + embedding table. | You can answer "what did I watch most in October?" with one SQL query. |
| 4 | **Airflow.** A DAG runs bronze, silver, gold daily, with a backfill for past days. pytest runs on local Spark. Everything starts with one `docker compose` command. | The DAG runs green in the Airflow UI. All tests pass. |
| 5 | **Cloud + payoff.** Start the Fabric trial. Run the same notebooks there (Python and Scala) into OneLake Delta tables. Build a **Power BI** report on the gold tables. Gist's "Ask about me" uses the platform when it's configured. *If time allows:* Kafka. | The pipeline runs in Fabric, the Power BI report shows the interest profile, and a question in Gist cites videos found through the platform. |
| 6 | **Demo prep.** README with an architecture diagram, plus what, why and how. A 5-minute demo script. A recorded backup video. | The demo runs start to finish in under 5 minutes, twice in a row. |
| 7 | **Practice.** Mock questions on Spark, Delta, medallion, batch vs. streaming, and the project. Practise the pitch in German too. | You can explain every box in the diagram without notes, in English and German. |

---

## The 5-minute demo

1. **(30 s)** The problem: I watch many videos and forget them, so Gist summarizes them.
2. **(60 s)** Live in Gist: add a video, see the summary, ask a question.
3. **(90 s)** The platform: the Airflow DAG run, then bronze, silver and gold tables, then one quality check failing on purpose.
4. **(60 s)** The same pipeline in Fabric, then the Power BI interest-profile report, then "Ask about me" answered with cited videos.
5. **(60 s)** The trade-offs (below).

## The trade-offs to say out loud

- **Why not Spark from the start?** 320 videos is about 214k characters. One request handles it. I measured before building.
- **Why Delta Lake?** Safe re-runs (`MERGE`), schema enforcement, and time travel for debugging.
- **Why medallion?** Each layer has one job, so a bug is easy to locate and a re-run is cheap.
- **Batch or streaming?** Batch is enough for daily summaries. Kafka would matter if answers had to be fresh within seconds.
- **What changes at 1,000 times the data?** It already runs on Fabric. Scale the capacity, partition by date, and keep the embeddings in Pinecone.
- **Why Fabric and not Databricks or Snowflake?** One trial covers Spark, Delta and Power BI. The Delta tables are an open format, so Databricks or Snowflake could read the same data.

## Things that can go wrong

- **The live demo breaks:** use the recorded backup video.
- **Spark on Windows is painful:** run everything in Docker from day 1.
- **The Fabric trial needs a work or school (Entra) account,** not Gmail. Try a user in your Azure directory on day 1 so a blocker shows up early. Start the trial on day 4 or 5: it lasts 60 days, then the notebooks go inactive until you assign a paid capacity.
- **Free tiers aren't production** (no SLA, they expire). Production readiness comes from the tests, CI, monitoring and code-defined setup. Going paid is then only a switch to F2.
- **The week runs short:** cut Kafka and Databricks first (they're optional). Never cut the tests or the README.

## Job ad to project mapping

| Job ad asks for | Where I show it |
|---|---|
| Spark (Python and Scala), Delta Lake, medallion | Days 1 to 3 |
| Fabric capacity, Power BI | Day 5 |
| Databricks, Snowflake | In the talk: the same Delta and Spark code |
| Airflow, batch vs. streaming | Day 4, Kafka on day 5 |
| FastAPI, Python, SQL, relational + non-relational | Gist API, Postgres, gold SQL, Pinecone |
| Unstructured data (text) | Transcripts, chunks, embeddings |
| Explaining what, why and how to stakeholders | The trade-offs above |
| Agile, DevOps, AI-assisted engineering | Daily increments, CI, tests, Claude/Codex workflow |
| German + English | Practise the pitch in both |

## Architecture decisions: what to say in the interview

Gist's decisions are recorded in its ADRs (`gist-desktop/docs/adr/`) and checked against the code.
The data platform is a **plan, not built yet**: say "planned" until it exists.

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

### Data platform (planned)

| Decision | Why |
|---|---|
| Medallion: bronze (raw), silver (clean), gold (ready to use) | Each layer can be rebuilt from the one below; when something breaks, you know where to look |
| PySpark + one Scala job | The job ad asks for both. Be honest: pandas/DuckDB would do at this size; Spark is the path to scale |
| Delta Lake with `MERGE` (update or insert) | Re-running a load creates no duplicates; history lets you view past versions |
| Incremental load with an `updated_at` watermark | Reads only changed rows. CDC (Debezium) is overkill for one database and a daily run |
| Airflow | Daily schedule, retries, backfills; cron can't retry or show what failed |
| Microsoft Fabric (60-day trial) | One place for Spark (Python + Scala), Delta and Power BI. Databricks Free has no Scala and no Power BI |
| Batch first, Kafka later | Daily is enough for video summaries; streaming adds risk in a one-week build |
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

- **P0 (must know):** the one-idea pitch, Postgres queue vs RabbitMQ, the 320-videos measurement, built vs planned.
- **P1 (should know):** how leases and fencing work, medallion + `MERGE`, why Fabric.
- **P2 (nice to know):** polling vs SSE, how keys are handled.

## Day 2 decisions: silver (decided 2026-11-30)

| Decision | Choice | Why (interview line) | Rejected alternative |
|---|---|---|---|
| Tables | `silver.videos` (one row per video, latest version) and `silver.chunks` (one row per transcript piece) | Each table has one grain (what one row means), so counts stay right | Chunk later in gold: blurs preparation and analytics |
| Scala | Scala builds `silver.videos` end to end (read new bronze rows, keep newest per video, clean, typed rules, quarantine, MERGE); Python builds `silver.chunks` from it, fully rebuilt each run | Same Spark engine and speed as Python; Scala's real wins are typed Datasets, faster custom functions and existing Scala codebases. Here: the job ad asks for it | All Python: simpler, no Scala to show |
| Deletes | Tombstoned videos are removed from silver (MERGE delete) | Silver and gold match what Gist shows; history stays in bronze | Keep with a flag: every gold query must remember to filter |
| Bad rows | Quarantined in `silver._rejected`; the pipeline never stops, each run reports rejects grouped by reason | Good videos keep flowing; the grouped report is the safeguard. Trade-off: if the source breaks fully, gold runs on partial data | 5% circuit breaker: with ~3 videos a day one bad video stops everything |
| Alert | Airflow failure email plus the grouped reject report (email setup is a later task) | Standard, no coupling between Gist and the platform | Banner in Gist |
| Rules | id present and unique, title not empty, duration not negative (null allowed), transcript not empty when marked complete | Each one maps to a real way the import can break | |
| Cleaning | Light: remove `[Music]`-style tags, collapse whitespace, trim | Embeddings work best on natural text | Heavy (lowercase, drop fillers): hurts embeddings and citations |
| Bookmark | Silver reads only bronze rows that arrived after the newest `_loaded_at` stamp it already has, stored as a column, not a separate table | Can't drift from the data; Gist's `rev` can arrive late in bronze, arrival time can't | Separate state table: a second write that can disagree after a crash |
| Chunking | Whole sentences packed up to ~1,000 characters, last sentence repeated in the next piece | Transcripts are punctuated (296 of 313 from Gemini). A piece is ~1 minute of speech, so most sit inside one topic | Semantic chunking: built in gold on day 3 and **measured** against fixed on 20 test questions |
| Build | sbt | Standard in client codebases; Spark marked `provided` plus an assembly jar; multi-module and cross-building if it grows | scala-cli: right for one-off scripts and prototypes |

## Days 3 to 5 decisions (decided 2026-12-01)

| Decision | Choice | Why (interview line) | Rejected alternative |
|---|---|---|---|
| Topics | Spark MLlib KMeans on video embeddings into 12 groups, named by Gemini; retrained every 30 new videos (both numbers configurable); on retrain all videos are re-assigned and old versions kept | Topics come from the data; frozen between retrains so charts stay stable | LLM label per video (~460 calls, drifts); retrain every run (charts reshuffle) |
| Gold model | Star schema: `fact_video_added` + `dim_date`, `dim_topic`, `dim_channel` | Power BI's preferred shape; any new question without new tables | One table per question |
| Gold timing | Date-based: each run computes the day it is given, so Airflow backfill works | Shows backfill as companies run it. Trade-off to say: at my size a rebuild from bronze is cheaper | Rebuild-only |
| Chunk eval | 20 test questions drafted by Claude, skimmed by the owner; fixed vs semantic chunking measured | Add cost only after a measurement shows it pays | |
| Airflow | Official CeleryExecutor setup (workers via Redis) | Hands-on with what companies run; explain Local/Kubernetes as alternatives | LocalExecutor light setup |
| Airflow tasks | DockerOperator runs the platform image per task | Airflow only schedules; jobs run exactly as in tests. Trade-off: Docker access (Kubernetes pods in production) | Spark inside the Airflow image; separate Spark cluster |
| Kafka | Skipped; future task | Batch is enough for daily summaries | |
| Fabric account | Free work account (Entra); steps researched by Claude, created by the owner | The trial needs a work or school account | |
| Data into Fabric | On-premises data gateway + pipeline Copy from Postgres into bronze | How companies connect on-premise sources | Upload local bronze files |
| Code in Fabric | Python wheel + Scala jar in a Fabric Environment; notebooks are thin callers | One tested codebase, no drift | Git-synced notebooks; copy-paste |
| Fabric schedule | Fabric Data Pipeline: Copy, Scala silver, Python chunks, gold | Airflow locally, Fabric pipelines in the cloud, same jobs | Manual runs |
| Secrets | Local `.env` now; Azure Key Vault in Fabric on day 5, behind one function | No secret in code or notebooks | Fabric environment variable (readable by the workspace) |
| Ask about me | Gist calls a rag-pipeline search endpoint (embeds the question, queries Pinecone), falls back to word overlap | Gist works without the platform; keys stay out of Gist | Gist queries Pinecone directly |
