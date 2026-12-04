# Gist data platform demo

**Zühlke Vienna, Advanced Data Engineer. Five minutes.**

Before the interview, open the completed Airflow run, the separate Gist test library, and `gist_learning` in Fabric. Start the API and prepare the Gold query output. [Airflow UI](http://localhost:8088), [Gist test library](http://localhost:8003), [local setup](../data_platform/README.md#run-locally)

**Airflow login:** `data_platform/airflow/.env` does not set `_AIRFLOW_WWW_USER_USERNAME` or `_AIRFLOW_WWW_USER_PASSWORD`, so the defaults in `data_platform/airflow/compose.yml` lines 301-302 apply (the `:-` value after each variable name). The running stack was started from `C:\Users\Administrator\Backup\Projects\rag-pipeline\data_platform\airflow`. Log in once before the interview.

## Steps

Do these before the call. Each step matches the talk-track item with the same number. The demo data
lives in the old checkout, so run local commands from
`C:\Users\Administrator\Backup\Projects\rag-pipeline\data_platform` (it has `data-test` and `.env`).

1. **Gist test library:** open http://localhost:8003 (Docker stack `gist-test`, 30 videos). If it is
   down: start Docker Desktop, then run `docker compose up -d` in the Gist test folder.
2. **Airflow:** open http://localhost:8088 and log in (see Airflow login above). Click **Dags** →
   `gist_platform` → the latest green run (1 December) → **Graph**. Click a task box (for example
   `gold`) → **Logs** to show the row counts. Keep a PowerShell window open in
   `...\rag-pipeline\data_platform\airflow` with the backfill command pasted, not run.
3. **Gold SQL views:** in PowerShell run
   `powershell -File C:\Users\Administrator\Backup\Projects\rag-pipeline-gold\scripts\gold-views.ps1`
   once before the call (about 1 min). Keep the output on screen.
4. **Search API:** NOT READY as of 2026-12-04. No root `.env` exists, so the API container is not
   running. To prepare: create the root `.env` from `.env.example` (Gemini key, demo Pinecone key,
   RabbitMQ settings), then run `docker compose up -d --build api` from the repository root and try
   the curl command once. If there is no time, skip this item and say what it does.
5. **Gist Ask with platform search:** NOT READY as of 2026-12-04. The `gist-test` stack has no
   `GIST_PLATFORM_URL`, so Ask uses the word-overlap fallback. Ask still works: open
   http://localhost:8003 → **Ask about me** → ask the Anthropic question → show the sources. Say
   that the platform search plugs in through `GIST_PLATFORM_URL`.
6. **Fabric:** do step A of `docs/interview-day-checklist.md` first (capacity running). Then
   app.fabric.microsoft.com → **Workspaces** → `gist-platform` → open the report `gist_learning`.
7. **CI/CD (extra, 30 s):** https://github.com/ErmisCho/rag-pipeline/actions → workflow
   **Data platform** → the latest run on `main` → show the jobs test, build and deploy, all green.
   Say: "Every push to main is tested, builds the wheel and jar, and deploys them to Fabric."

## Talk track

1. **0:00 to 0:35 | Gist test library.** "Gist summarises videos. This separate 30-video library shows how I track what was added and find relevant passages for questions."

2. **0:35 to 1:45 | Airflow → `gist_platform` → completed run → Graph → task logs.** "Airflow runs five containers in order, and the logs show 30 rows appended, 30 videos merged, and 2,099 chunks embedded. The date selects the Airflow run. Gold resumes from its own watermark and merges by video ID, so a rerun keeps one fact per video."

   Show the backfill command from `data_platform/airflow`.

   ```powershell
   docker compose exec airflow-scheduler airflow backfill create --dag-id gist_platform --from-date 2026-12-01 --to-date 2026-12-01
   ```

3. **1:45 to 2:50 | Delta tables → Gold SQL views.** "Bronze keeps the revisions we read, and Silver cleans the latest accepted videos and splits their transcripts into 2,099 pieces. Gold has 30 facts for 1 December, with date, channel, and topic dimensions, and the topic view shows that v2 is current while v1 is still available."

   Prepare the topic version check and December topic ranking from `data_platform`.

   ```powershell
   $env:PLATFORM_DATA = './data-test'
   $env:GIST_NETWORK = 'gist-test_default'
   @'
   import gold
   import spark

   s = spark.session("demo")
   gold.views(s, "/app/data/lake/gold")
   s.sql("""
       SELECT topic_version, is_current, COUNT(*) AS topics
       FROM dim_topic
       GROUP BY topic_version, is_current
       ORDER BY topic_version
   """).show()
   s.sql(gold.TOP_TOPICS_SQL, year=2026, month=12).show(truncate=False)
   s.stop()
   '@ | docker compose run --rm --no-deps -T silver python -
   ```

4. **2:50 to 3:45 | Terminal → `POST /videos/search`.** "The API embeds the question and asks Pinecone for the closest transcript chunks. Each hit includes a video title, channel, score, and snippet, so I can see what the search retrieved."

   ```powershell
   '{"question":"How long did it take Anthropic to rewrite its API layer from Python to Rust?","top_k":5}' | curl.exe --fail-with-body --json '@-' http://localhost:8000/videos/search
   ```

5. **3:45 to 4:30 | Gist → Ask about me → ask about Anthropic → show sources.** "With `GIST_PLATFORM_URL` set, Gist uses the search endpoint to rank videos for the answer. It falls back to word overlap when the platform is unavailable."

6. **4:30 to 5:00 | Fabric → `gist_learning`.** "The same Silver and Gold jobs ran on F2 in France Central. This Direct Lake report shows videos by topic and channel, watch time by channel, and 30 videos total. On 20 questions, fixed and semantic chunking tied, so I kept fixed with about 40% fewer chunks."

## Likely questions

**Why medallion?** Bronze gives me the source revisions I actually loaded. Silver gives analytics and search a clean common input. Gold has tables shaped for the two uses, so I can trace a bad result back to the layer that produced it. [Platform architecture](../data_platform/README.md#layers)

**Why Delta?** Delta adds a transaction log to Parquet files. This project uses it for atomic Silver chunk overwrites and keyed merges in Silver and Gold. The log also exposes Silver merge counts. [Silver job](../data_platform/scala/src/main/scala/SilverVideos.scala), [Gold job](../data_platform/gold.py)

**Why Scala for one job?** I wanted to show Scala and PySpark on the same pipeline. Silver videos was a bounded job with typed validation rules and an sbt-built jar. The rules collect rows on the Spark driver today, which is fine for this demo and would need to move to distributed execution at scale. [Silver job](../data_platform/scala/src/main/scala/SilverVideos.scala)

**What happens on a retry or backfill?** Local Bronze skips existing `(id, rev)` pairs. Silver updates live videos only for a higher revision. Gold takes no date, processes up to 2,000 changed videos by default from `gold/_state`, merges facts by `video_id`, and removes facts missing from Silver. Vectors reuse existing chunk keys, and Pinecone upserts use stable IDs. Delta and Pinecone write separately. [Bronze](../data_platform/bronze.py), [Gold](../data_platform/gold.py), [vectors](../data_platform/gold_vectors.py)

**What if the source schema changes?** Bronze names every JDBC column. An added column stays out until we opt in, and a renamed or removed column fails the read. I would make an intentional schema change with a migration and a JDBC contract test. Invalid Silver rows are quarantined with reasons. [Bronze column list](../data_platform/bronze.py), [JDBC test](../data_platform/tests/test_bronze_jdbc.py)

**What drives cost?** Calls to embed text and the vectors we store grow with chunk count. The Ollama evaluation tied at 1.00 hit@5 and 0.97 MRR, and fixed needed 2,099 chunks versus 3,508. The daily job embeds only new chunk keys. [Evaluation results](../data_platform/eval/results.json), [vector job](../data_platform/gold_vectors.py)

**How did you test it?** Tests use local Spark and Delta, a throwaway Postgres for JDBC, and the real Scala jar for cleaning, deduplication, and rejects. The retraining test fakes Gemini, and the vector update test fakes Gemini and Pinecone. I then checked the separate test library through the full Airflow and search flow. [Tests](../data_platform/tests/)

**What would you do with more time?** Automate the manual Fabric publish from CI with the Fabric REST API or `fabric-cicd`, sync notebooks through Fabric Git integration, define infrastructure as code, and alert on failed runs and Silver rejects. Evaluate Postgres CDC with Kafka if daily refresh stops meeting the need. [Platform next steps](../data_platform/README.md#next-steps)

**What actually ran in Fabric?** On 2026-12-02 and 2026-12-03, `gist_daily` ran end to end on F2 in France Central in `gist-platform`. Copy overwrote `bronze_videos` with a full Postgres snapshot in 39 seconds. The notebooks ran in order on success. Silver merged 30 videos with zero rejects and produced 2,099 chunks. Gold built 30 facts, and `gold_vectors` embedded and upserted 2,099 vectors. The F2 run could use one Spark session at a time, so the notebooks run sequentially. [Fabric instructions](../data_platform/fabric/README.md)

**How much was AI-assisted?** AI helped write code and draft evaluation questions. I decided what to measure, what evidence to trust, and what to refuse to ship. For example, I kept fixed chunking after semantic chunking added 1,409 chunks with no gain on our two metrics. [Evaluation results](../data_platform/eval/results.json)
