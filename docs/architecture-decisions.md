# Data platform architecture decisions

Gist stores its video library in Postgres. The data platform reads it without writing back, cleans the rows, and produces two outputs. Power BI shows what was added to the library, and Gist's Ask about me retrieves transcript passages by meaning. Airflow schedules Docker jobs locally. Fabric uses a Copy activity and thin notebooks that call the same Silver and Gold code. Both paths ran on the 30-video demo library. [Platform README](../data_platform/README.md), [Fabric run](../data_platform/fabric/README.md)

```text
Local:  Airflow schedules Docker jobs, starting with JDBC ingestion.
Fabric: gist_daily starts with Copy, then runs the notebooks in order.

Gist Postgres -> Bronze -> Silver -> Gold facts and dimensions -> Power BI (Fabric)
                              |
                              +---> Gold chunk vectors -> Pinecone -> /videos/search
```

## Medallion layers

- **Decision** Keep raw source rows in Bronze, cleaned and deduplicated rows in Silver, and modelled analytics and search data in Gold.
- **Why** Reporting and search share one clean input, and each stage has an output you can inspect when a result looks wrong.
- **Example** Local Bronze appends observed `(id, rev)` pairs. Silver keeps one accepted live row per video. Gold turns it into a row in `fact_video_added`. [Bronze](../data_platform/bronze.py), [Silver](../data_platform/scala/src/main/scala/SilverVideos.scala), [Gold](../data_platform/gold.py)
- **Alternative and why not** One job straight from Postgres to the report and index saves tables but makes it harder to replay processing and trace bad rows.
- **Trade-off / what changes at scale** Each layer adds storage and reads. Set retention by layer and rebuild only the data that changed where possible.

## Delta Lake

- **Decision** Store each layer in Delta Lake. It adds a transaction log to Parquet files for ACID transactions, keyed `MERGE`, and time travel to retained table versions. [Delta Lake documentation](https://docs.delta.io/)
- **Why** Readers see a consistent table version while a job updates it. The log also shows what changed.
- **Example** Silver reads the Delta history to report how many videos its merge inserted, updated, or deleted. [Silver merge and metrics](../data_platform/scala/src/main/scala/SilverVideos.scala)
- **Alternative and why not** Plain Parquet or CSV can hold a snapshot. Handling upserts, concurrent reads, and old versions would fall to the application.
- **Trade-off / what changes at scale** Updates can rewrite files. Tune file sizes and retain enough history for recovery. Delta transactions cover an individual table. Publishing vectors to Pinecone is a separate write.

## Bronze ingestion

- **Decision** Locally, read Postgres over JDBC using a `rev` watermark with overlap and append unseen `(id, rev)` pairs. In Fabric, use Copy to overwrite `bronze_videos` with a full snapshot.
- **Why** The local path reads fewer rows and keeps observed revisions. The small Fabric source is cheap to copy, so the cloud activity needs no ingestion watermark.
- **Example** Local JDBC rereads the last 1,000 revisions and uses an anti-join to skip pairs already stored. Fabric Copy took 39 seconds and casts `id::text`, converts `key_points` with `array_to_string`, and adds `now() AS _loaded_at`. [Bronze job](../data_platform/bronze.py), [Fabric Copy](../data_platform/fabric/README.md)
- **Alternative and why not** Postgres change data capture (CDC) could stream committed changes. It adds infrastructure and operational work for a library refreshed daily.
- **Trade-off / what changes at scale** Commits later than the local overlap can be missed, and a Fabric snapshot keeps only the current source rows in the latest table version. Switch Fabric Copy to an incremental load with explicit delete handling when full copies strain the source or miss the refresh window.

## Scala rules and rejected rows

- **Decision** Clean and deduplicate Silver videos in Scala Spark. Validate typed `VideoFields` with pure rules, unit tested in `RulesSpec`, and quarantine bad rows.
- **Why** Small functions make the checks easy to test, and one bad source row need not stop publication of good rows.
- **Example** A negative `duration_seconds` produces `duration negative`. Silver writes the row and its reason to `silver/_rejected` and reports counts by reason. [Silver rules](../data_platform/scala/src/main/scala/SilverVideos.scala), [RulesSpec](../data_platform/scala/src/test/scala/RulesSpec.scala)
- **Alternative and why not** Failing the whole run on one bad video makes the problem visible but withholds all good videos in the batch.
- **Trade-off / what changes at scale** A source failure can leave partial data. Alert on rejection counts and move today's driver-side validation to distributed Spark execution as volume grows.

## Silver revision guard

- **Decision** Read Bronze rows newer than Silver's latest `_loaded_at`, keep the highest revision per ID in that batch, and update a matched live row only for a higher `rev`. Soft-delete markers take the delete branch.
- **Why** A repeated snapshot or late older revision cannot overwrite an accepted live row with stale content.
- **Example** If Silver already has revision 8, a newly loaded live row at revision 7 or 8 leaves it alone. Revision 9 updates it. [Silver merge](../data_platform/scala/src/main/scala/SilverVideos.scala)
- **Alternative and why not** Updating every match by arrival time can overwrite newer content with a late older revision and create unnecessary writes.
- **Trade-off / what changes at scale** Snapshot copy still reads the whole source before the revision check. A batch that only deletes or rejects may be read again because the bookmark comes from retained Silver rows.

## Incremental Gold

- **Decision** Store the cursor in Delta table `gold/_state` (`gold_state` in Fabric), merge facts on `video_id`, and delete facts whose IDs are absent from Silver. Gold takes no date argument.
- **Why** Each run can resume where it stopped and handle new or edited videos regardless of their creation dates.
- **Example** `GOLD_MAX_BATCH` defaults to 2,000. With 2,001 changed videos at the same `_loaded_at`, the ID breaks ties so the next run picks up the last video. [Gold job](../data_platform/gold.py), [Batch test](../data_platform/tests/test_gold.py)
- **Alternative and why not** Rebuilding one creation date at a time requires knowing which dates changed, including when a video from months ago is edited or deleted.
- **Trade-off / what changes at scale** The cap bounds changed-video processing. Delete detection, dimension rebuilds, and topic retrains can still touch more data. An explicit stream of changes and deletes could reduce those scans.

## Kimball star schema

- **Decision** Use a Kimball star schema with one `fact_video_added` row per video and `dim_date`, `dim_channel`, and `dim_topic` for the descriptive attributes. Keep earlier topic versions with `is_current=false`.
- **Why** One fact table supports many ways to group a video count or sum a duration, and labelled dimensions give those groupings consistent names.
- **Example** Power BI groups `duration_seconds` by channel through `channel_key`. In the local demo a retrain kept topic v1 and pointed current facts to the new v2 assignments (Fabric has trained only v1 so far). [Gold job](../data_platform/gold.py), [Fabric report](../data_platform/fabric/README.md)
- **Alternative and why not** A single wide table is easy to query at 30 rows, but duplicates labels and mixes measures with attributes that have their own updates and history.
- **Trade-off / what changes at scale** Maintain key integrity and a clear fact grain. Keeping old topic rows preserves old labels. Reproducing an old report also requires its historical fact assignments.

## Chunking, embeddings, and Pinecone

- **Decision** Pack sentences into fixed-size chunks of up to 1,000 characters, with sentence overlap where it fits. Embed new `(video_id, rev, chunk_no)` keys with Gemini and publish to Pinecone. The API embeds the question in the same vector space and returns the nearest chunks.
- **Why** A short passage can match a specific question while keeping enough context for an answer. One vector for a full transcript can bury a brief mention.
- **Example** The 20-question Ollama eval gave fixed and semantic chunking the same Hit@5 (1.00) and MRR (0.975). The expected video was in the top five for every question, and the two methods tied on how early it appeared. Fixed produced 2,099 chunks versus 3,508 for semantic. [Saved results](../data_platform/eval/results.json), [Eval script](../data_platform/eval_chunking.py)
- **Alternative and why not** Semantic boundaries use sentence embeddings to find topic changes. The measured version added work and index entries for the same scores. A separate one-sentence-per-chunk baseline is not built.
- **Trade-off / what changes at scale** Chunk count drives embedding and index costs. Silver chunks currently rebuild in full even though vectors are updated incrementally. Make chunking incremental and reevaluate on a larger question set as the library grows. [Chunks](../data_platform/silver_chunks.py), [Vectors](../data_platform/gold_vectors.py), [API search](../api/main.py)

## Airflow, Fabric, and CI/CD

- **Decision** Run the local data jobs as DockerOperator tasks in Airflow. In Fabric, run Copy and the notebooks as Data Pipeline activities. Use GitHub Actions to test, package, and deploy the Fabric libraries.
- **Why** Orchestration controls which data job runs next and exposes its logs. CI checks whether a code change is ready to package.
- **Example** `gist_platform` schedules five local tasks. `gist_daily` runs `copy_bronze`, `silver_videos`, `silver_chunks`, `gold`, and `gold_vectors` on success of the previous activity. [Airflow DAG](../data_platform/airflow/dags/gist_platform.py), [Fabric pipeline](../data_platform/fabric/README.md), [CI workflow](../.github/workflows/data-platform.yml)
- **Alternative and why not** A cron script can run commands in order but leaves task status and per-step logs to the script and host.
- **Trade-off / what changes at scale** There are two orchestrator configurations to maintain. Share the job code and keep the order and dependencies explicit in each.

## Power BI Direct Lake

- **Decision** Build the `gist_gold` Direct Lake semantic model over the four Gold star tables in OneLake. Leave embeddings and topic model tables out of the model.
- **Why** Direct Lake can load columns from Delta as queries need them, which avoids maintaining a full imported copy. [Microsoft Direct Lake documentation](https://learn.microsoft.com/en-us/fabric/fundamentals/direct-lake-how-it-works)
- **Example** `gist_learning` shows videos per topic and channel, total videos, and watch time by channel. The fact has many-to-one relationships on `date_key`, `channel_key`, and `topic_key`. [Fabric report](../data_platform/fabric/README.md)
- **Alternative and why not** Import copies data into the model on refresh. DirectQuery sends queries to the source as visuals run. The report already has the Delta tables available in OneLake.
- **Trade-off / what changes at scale** Capacity and Delta file layout affect performance. Watch memory and file counts as the report grows.

## Fabric F2 capacity

- **Decision** Run the small demo on F2 in France Central and run the notebooks sequentially. Pause the capacity when idle to control compute cost. [Microsoft capacity pause and resume](https://learn.microsoft.com/en-us/fabric/enterprise/pause-resume)
- **Why** The demo needs little parallelism. Sequential activities respect both the table dependencies and the observed capacity limit.
- **Example** Starting a second Spark session immediately returned HTTP 430 `TooManyRequestsForCapacity`. The sequential run produced 30 facts and upserted 2,099 vectors. [Fabric run](../data_platform/fabric/README.md)
- **Alternative and why not** A bigger capacity could support more concurrent work, but the verified demo fits on F2.
- **Trade-off / what changes at scale** Pausing makes items unavailable until capacity resumes. Size a larger capacity when concurrent users or job deadlines require it.

## Secrets

- **Decision** Keep local credentials in a git-ignored `.env` and Fabric job credentials in Azure Key Vault. Keep credential values out of the code, notebooks, artifacts, and logs.
- **Why** Credentials can be rotated independently of the code, and the platform database role needs only read access.
- **Example** Airflow mounts the local env file read-only for a job container. In Fabric, `gemini.secret()` uses the notebook credentials API to fetch values from Key Vault. [Airflow DAG](../data_platform/airflow/dags/gist_platform.py), [Secret lookup](../data_platform/gemini.py)
- **Alternative and why not** Hardcoding credentials in notebooks ties access to shared code and exposes values through source history and notebook access.
- **Trade-off / what changes at scale** Manage vault permissions and rotation per environment. The Compose tests use a throwaway database and fakes, so they need no deployment credentials.

## Versioned artifacts and CI

- **Decision** Package the Python jobs as a wheel and the Scala job as a thin jar, both named with the version in `data_platform/pyproject.toml`. CI uploads both in one `fabric-libs` artifact after tests. Pushes to `main` that affect the data platform and manual workflow runs deploy the artifact to `gist_env` and wait for Fabric to publish it. [Deploy from CI](../data_platform/fabric/README.md#deploy-from-ci)
- **Why** Thin notebooks call the tested job code, and versioned filenames make Fabric pick up the new libraries.
- **Dependency caching** CI caches dependency layers between runs, so a cache hit on unchanged layers lets the build proceed without reaching Maven Central. The first run on `main` hit HTTP 429 from Maven Central.
- **Example** The verified upload used wheel version `0.1.1` and `silver-videos-0.1.1.jar`. Uploading a changed library under its old name did not take effect. The Silver notebook calls `gist.SilverVideos.run` under `%%spark`, since the Scala REPL cannot see classes in the default package. [Fabric README](../data_platform/fabric/README.md), [Silver notebook](../data_platform/fabric/notebooks/silver_videos.ipynb)
- **Alternative and why not** Copying the job code into the notebooks is quick once but creates copies that can drift from local tests.
- **Trade-off / what changes at scale** Bump the package version whenever the library contents change and keep old artifacts for rollback. [CI workflow](../.github/workflows/data-platform.yml)

## Tests and red/green

- **Decision** Run Scala rule tests in the Docker build and pytest against Spark, Delta, the packaged Scala jar, and a throwaway Postgres. Use fakes for paid APIs. For a regression, red means seeing the expected test fail before the fix, and green means seeing it pass after.
- **Why** A failing test shows the check catches the bug. Integration tests also catch issues that pure rules cannot, such as a bad JDBC query or a broken merge.
- **Example** The Gold batch test lowers the cap to two and checks that a second run picks up the remaining row from the same load timestamp. [Gold tests](../data_platform/tests/test_gold.py), [JDBC tests](../data_platform/tests/test_bronze_jdbc.py), [Compose tests](../data_platform/compose.yml)
- **Alternative and why not** Opening the final report for every change is slow and can miss duplicates or broken delete handling that a targeted test detects.
- **Trade-off / what changes at scale** Keep rule checks fast and integration data small. Keep real cloud smoke tests separate from the secret-free CI suite.

## Known gaps and next steps

- **Notebook Git sync remains a gap.** The workflow deploys Fabric libraries. Set up Fabric Git integration to sync the notebooks.
- **Automated monitoring, alerts, and infrastructure as code are not built.** Alert on failed runs and reject spikes, and codify the workspace, capacity, and connections.
- **Configurable source mappings and formal governance and lineage are not built.** Externalize the fixed Gist source schema, record ownership and access rules, and track lineage from Postgres to Power BI and Pinecone.
- **TB-scale operation and streaming ingestion are not built.** Measure before choosing partitions, compact small files, use a bigger capacity as needed, and add streaming CDC if batch freshness falls short.

## If asked...

1. **Why Spark for 30 videos?** A local engine would handle this volume, but Spark exercises the same jobs locally and in Fabric.
2. **Why keep Bronze?** It provides a raw checkpoint so Silver can be checked or rebuilt without repeating all the source work.
3. **Why does Fabric do a full copy?** The 39-second copy was cheap, and Silver's revision guard still keeps repeat copies from rewriting unchanged live rows.
4. **How do you catch a late Postgres commit?** Local Bronze rereads the last 1,000 revisions and skips pairs it has already loaded.
5. **What happens to an invalid row?** Silver quarantines it with a reason and continues processing valid videos.
6. **How does Gold resume halfway through a load?** It uses the last processed timestamp and ID to find the next row even when the remaining rows share that timestamp.
7. **Why use a star schema?** One fact per video supports counts and duration totals grouped by date, channel, or topic.
8. **Why keep fixed chunking?** It tied semantic chunking on both metrics in the 20-question eval and produced about 40% fewer chunks.
9. **Why did the second Fabric notebook fail?** Starting another Spark session immediately exceeded the observed F2 capacity limit, so the pipeline runs notebooks one at a time.
10. **What does CI deploy?** CI tests and packages the wheel and jar, then deploys them to `gist_env` on qualifying pushes to `main` or when triggered manually.
