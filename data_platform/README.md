# Gist data platform

The platform reads Gist's Postgres library. It builds SQL tables for analysing what was added and when, and a transcript search index for Gist's **Ask about me**. The demo runs Spark and Delta Lake locally under Airflow and in Microsoft Fabric, with Gemini for embeddings and Pinecone for search. It uses a separate 30-video Gist instance.

```mermaid
flowchart LR
    PG["Gist Postgres"] --> B["Bronze: local revisions or Fabric snapshot"]
    B --> V["Silver: videos"]
    V --> C["Silver: transcript chunks"]
    V --> G["Gold: star schema + topics"]
    G -. "runs before" .-> E["Gold: chunk embeddings"]
    G --> BI["Power BI in Fabric: gist_learning"]
    C --> E
    V -->|title and channel| E
    E --> P["Pinecone: gist-videos"]
    P --> S["FastAPI: POST /videos/search"]
    S --> A["Gist: Ask about me"]
```

## Layers

| Layer | What it produces | Technology | Key design choice | Why |
|---|---|---|---|---|
| Bronze | Raw video rows, including soft deletes | Postgres JDBC or Fabric Copy, Delta | Append unseen `(id, rev)` pairs locally. Overwrite with a full snapshot in Fabric | Preserve observed revisions locally and keep Fabric ingestion simple |
| Silver videos | One clean row per accepted video, plus a reject table | Scala Spark, Delta `MERGE` | Read new Bronze loads, keep the highest revision per video in that batch, and quarantine invalid rows | Keep good rows flowing and retain rejection reasons |
| Silver chunks | Transcript pieces up to 1,000 characters, with sentence overlap where it fits | PySpark, Delta | Rebuild chunks from live videos in one overwrite | Chunks from deleted videos disappear on the next run |
| Gold analytics | `fact_video_added` and date, channel, and topic dimensions | PySpark, Delta, Spark MLlib KMeans, Gemini | Resume from a watermark, merge facts by `video_id`, and version the topic model | Process changes safely and keep topic labels stable between retrains |
| Gold vectors | `gold.chunk_embeddings` and the `gist-videos` index | PySpark, Delta, Gemini, Pinecone | Embed new `(video_id, rev, chunk_no)` keys and remove stale keys | Save embedding work and keep search results current |
| Search | Ranked chunks with titles, channels, scores, and snippets | FastAPI, Gemini, Pinecone | Embed the question and query by cosine similarity | Gist can retrieve relevant passages for its answer |

Airflow 3.4.0 uses `CeleryExecutor`. The daily `gist_platform` DAG runs five DockerOperator tasks in sequence, one container per task. The [DAG](airflow/dags/gist_platform.py) defines the order, and the [Compose file](airflow/compose.yml) defines the scheduler, workers, and UI. See the [API implementation](../api/main.py) for the search request path.

## Run locally

Commands use PowerShell and Docker Desktop. Start the separate Gist test instance on port `8003` with its 30 videos and the `gist-test_default` Docker network. Give the Postgres role `platform_reader` read access to `videos` in the `gist` database. The platform connects to `db:5432` on that network.

1. From the repository root, create `data_platform/.env` with `GIST_DB_PASSWORD`, `GEMINI_API_KEYS` (comma-separated, or `GEMINI_API_KEY` for one key), and `PINECONE_API_KEY`. The file must use LF line endings because the Airflow DAG sources it with `sh`, which retains `\r` in values such as the password when the file uses CRLF. Use a demo Pinecone project so the fixed `gist-videos` index contains the test library.

   ```powershell
   Set-Location data_platform
   docker compose build bronze
   New-Item -ItemType Directory -Force data-test
   ```

2. From `data_platform`, copy the Airflow settings template on first setup. Edit `airflow/.env` so `PLATFORM_DATA_DIR` is the absolute host path to `data_platform/data-test` using forward slashes and `GIST_NETWORK=gist-test_default`. Keep the Docker provider setting from the template and use its Python command to generate `FERNET_KEY`.

   ```powershell
   Copy-Item airflow/.env.example airflow/.env
   Set-Location airflow
   docker compose up airflow-init
   docker compose up -d
   ```

3. Open [Airflow](http://localhost:8088), select `gist_platform`, and open Graph. Unpause the DAG if needed. From `data_platform/airflow`, create a one-day backfill for the demo date.

   ```powershell
   docker compose exec airflow-scheduler airflow backfill create --dag-id gist_platform --from-date 2026-12-01 --to-date 2026-12-01
   ```

   The Airflow date selects the DAG run. Gold takes no date argument and processes pending changes from the current Silver table. Airflow allows one active DAG run at a time to avoid concurrent Delta writes.

To run Bronze or Silver directly, or run the tests against a throwaway Postgres, use these commands from `data_platform`.

```powershell
$env:PLATFORM_DATA = './data-test'
$env:GIST_NETWORK = 'gist-test_default'
docker compose run --rm bronze
docker compose run --rm silver
docker compose run --rm test
```

The [Data platform workflow](../.github/workflows/data-platform.yml) runs the Scala rule tests during the image build and runs the same Compose pytest suite with a throwaway Postgres and fake Gemini and Pinecone calls. After tests pass, it packages the wheel and jar as `fabric-libs`.

### Demo search API and Gist Ask

Set up the repository root `.env` from `.env.example` with the API's Gemini and demo Pinecone keys and RabbitMQ settings. From the repository root, run `./scripts/start-search.ps1`. It starts the API with Docker Compose, waits for `/health`, then prints the hit count for item 4 of the [demo script](../docs/demo-script.md). Expect `Demo search hits: 5`.

The running `gist-test` project uses the Gist Desktop `docker-compose.yml` and publishes its `api` service on port `8003`. From the directory holding that Compose file, apply the following override to the API service. Compose keeps the base service settings and passes the platform URL into the recreated container.

```powershell
@'
services:
  api:
    environment:
      GIST_PLATFORM_URL: http://host.docker.internal:8000
'@ | docker compose -p gist-test -f docker-compose.yml -f - up -d --no-deps --force-recreate api
```

Repeat the override when recreating the Gist API for the demo. Open [Gist](http://localhost:8003), select **Ask about me**, ask the Anthropic question from item 4, and show the sources. Gist uses word overlap when platform retrieval is unavailable. From this repository's root, confirm a successful platform request immediately after asking.

```powershell
docker compose logs --since 2m api 2>&1 | Select-String '"POST /videos/search HTTP/[^"]+" 200'
```

## Results (2026-12-01 and 2026-12-02)

The separate Gist test instance held 30 fresh videos from Fireship, AI Engineer, The Pragmatic Engineer, How Money Works, Kurzgesagt, and TED. The demo notes record a green Airflow backfill.

| Step | Result |
|---|---|
| Bronze | Appended 30 rows |
| `silver.videos` | Merged 30 videos |
| `silver.chunks` | Produced 2,099 chunks from 30 videos |
| Gold analytics | Built 30 facts for 2026-12-01 with topics v1 |
| `gold_vectors` | Embedded 2,099 chunks |
| Pinecone | Demo check recorded 2,099 upserts into `gist-videos`, using 768-dimensional cosine vectors from `gemini-embedding-001` |

The topic retrain produced v2 and retained v1 with `is_current=false`. The demo search checks found The Pragmatic Engineer for Anthropic, How Money Works for debt default, and the TED talk for friendship.

The [20-question evaluation](eval/questions.json) used local Ollama `nomic-embed-text` for both methods after the Gemini daily embedding quota ran out. Hit@5 checks whether the expected video appears among the first five chunk hits. MRR averages the reciprocal rank of its first hit within the top ten. The [saved results](eval/results.json) contain the exact MRR of 0.975 for both methods, displayed below as printed by the evaluation script.

| Chunking | Hit@5 | MRR | Chunks |
|---|---:|---:|---:|
| Fixed length, sentence-aware | 1.00 | 0.97 | 2,099 |
| Semantic | 1.00 | 0.97 | 3,508 |

Keep fixed chunking. It matched both scores on this set and produced about 40% fewer chunks and chunk embeddings.

## Microsoft Fabric

The Spark jobs are packaged as the `gist_platform` wheel and a versioned `silver-videos` jar. Deployment is a manual upload and publish to a Fabric Environment. Thin notebooks run the same Silver and Gold jobs on an attached Lakehouse and read API credentials from Azure Key Vault. The `gist_daily` pipeline runs `copy_bronze` -> `silver_videos` -> `silver_chunks` -> `gold` -> `gold_vectors`, each after the previous step succeeds. Copy overwrites `bronze_videos` with a full Postgres snapshot through an on-premises gateway. Silver updates existing live rows only for a higher `rev`. See the [Fabric packaging and pipeline instructions](fabric/README.md).

Verified on 2026-12-02 and 2026-12-03 on F2 capacity in France Central, workspace `gist-platform`. Copy took 39 seconds. Silver merged 30 videos, rejected zero, and produced 2,099 chunks. Gold built 30 facts, and `gold_vectors` embedded and upserted 2,099 vectors to Pinecone.

The `gist_gold` Direct Lake semantic model relates the Gold fact to the date, channel, and topic dimensions and omits embedding and model tables. The `gist_learning` report shows videos per topic and channel, watch time by channel (sum of `duration_seconds`), and total video count.

## Key decisions

- **Append-only local Bronze.** Read above the maximum stored `rev` minus a 1,000-revision overlap to catch late commits, then use an anti-join on `(id, rev)` to skip repeats. Commits outside that overlap can be missed. [Bronze code](bronze.py)
- **Scala for Silver videos.** Keep cleanup, deduplication, typed quality rules, and the Delta merge in one Spark job, with a small Scala surface. [Silver job](scala/src/main/scala/SilverVideos.scala)
- **Incremental Gold.** Resume from the Delta watermark in `gold/_state`, process up to `GOLD_MAX_BATCH` changed videos (2,000 by default), merge facts on `video_id`, and delete facts removed from Silver. A topic retrain can reassign facts across dates. [Gold code](gold.py)
- **Versioned `dim_topic`.** Keep previous labels and models for inspection while current facts use the latest topic assignments. [Gold code](gold.py)
- **Vector `MERGE` with `whenNotMatchedBySourceDelete`.** Drop Delta embeddings absent from Silver. Upsert Pinecone batches by stable video and chunk IDs, and delete IDs whose chunks vanished. [Vector job](gold_vectors.py)
- **Read-only Postgres role.** Give ingestion enough access to read Gist's source rows while protecting the application database from writes. [Local Compose](compose.yml)
- **Read-only secret mount.** Airflow passes the file path and the job sources the file inside its container, keeping secret values out of rendered task templates and XCom. [DAG](airflow/dags/gist_platform.py)

## Next steps

- Deploy from CI using the Fabric REST API or `fabric-cicd`, and set up Fabric Git integration for notebooks.
- Add infrastructure as code, monitoring and alerts for failed runs, and surface the grouped Silver rejection counts.
- Evaluate Postgres change data capture (CDC) with Kafka if freshness requirements exceed daily batch.
