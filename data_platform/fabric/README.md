# Microsoft Fabric

Download the `fabric-libs` artifact from the [Data platform workflow](../../.github/workflows/data-platform.yml), or build locally with `python -m build --wheel` from `data_platform` and `sbt package` from `data_platform/scala`. Attach the `gist_env` Environment and the default Lakehouse to each notebook. Set the Key Vault URL in each parameter cell and grant the notebook identity access to its secrets.

## Deploy from CI

On a push to `main` that changes the data platform or its workflow, GitHub Actions tests and builds the wheel and jar, then deploys the `fabric-libs` artifact to `gist_env`. Both filenames use the version in `data_platform/pyproject.toml`. Bump that version whenever the library contents change. The deploy job replaces older Gist libraries, publishes the Environment, and waits for Fabric to report success. It skips deployment with a notice if `FABRIC_CLIENT_ID` is empty.

CI caches dependency layers between runs, so a cache hit on unchanged layers lets the build proceed without reaching Maven Central. The first run on `main` hit HTTP 429 from Maven Central.

1. In the Microsoft Entra app registration, open **Certificates & secrets > Federated credentials**, add a credential, and choose **GitHub Actions**. Set organization to `ErmisCho`, repository to `rag-pipeline`, entity type to **Environment**, and environment name to `fabric`. The subject is `repo:ErmisCho/rag-pipeline:environment:fabric`.
2. In the Fabric admin portal, enable **Service principals can use Fabric APIs** for the app. Add the app to the `gist-platform` workspace as **Contributor** and set `gist_env` to Full publishing mode for the jar.
3. In the GitHub `fabric` environment, add `FABRIC_TENANT_ID`, `FABRIC_CLIENT_ID`, `FABRIC_WORKSPACE_ID`, and `FABRIC_ENVIRONMENT_ID` (the ID of `gist_env`).

The deploy job uses `FABRIC_CLIENT_SECRET` when it is set and GitHub OIDC when it is empty. After adding the federated credential, you can delete the `FABRIC_CLIENT_SECRET` secret in GitHub to switch to OIDC. Once an OIDC deployment succeeds, you can delete the client secret from the Entra app registration.

To deploy manually from CI, select **Actions > Data platform > Run workflow** and choose the branch to build.

The `gist_daily` Data Pipeline runs `copy_bronze` -> `silver_videos` -> `silver_chunks` -> `gold` -> `gold_vectors`, with each step starting on success of the previous one. Copy reads a full Postgres snapshot through an on-premises gateway and writes to `bronze_videos` in Overwrite mode. The query casts `id::text`, uses `array_to_string` for `key_points`, and adds `now() AS _loaded_at`. Lakehouse tables cannot store the source's Postgres UUID and array types directly.

Silver uses `_loaded_at` as its bookmark and updates existing live rows only when the incoming `rev` is higher. The silver notebook calls `gist.SilverVideos.run` from a `%%spark` cell. Gold takes no date argument. It resumes from its Delta watermark table `gold/_state` (Fabric table `gold_state`), processes up to `GOLD_MAX_BATCH` changed videos per run (2,000 by default), merges on `video_id`, and deletes facts for videos removed from Silver.

Key Vault secrets: `GEMINI-API-KEYS` (comma-separated) and `PINECONE-API-KEY`.

Verified on 2026-12-02 and 2026-12-03 on F2 capacity in France Central, workspace `gist-platform`. Copy took 39 seconds. Silver merged 30 videos with zero rejects and produced 2,099 chunks from 30 videos. Gold built 30 facts, and `gold_vectors` embedded and upserted 2,099 vectors to Pinecone.

Power BI uses the `gist_gold` Direct Lake semantic model. The `gold_fact_video_added` table has three many-to-one relationships to `gold_dim_date`, `gold_dim_channel`, and `gold_dim_topic` on `date_key`, `channel_key`, and `topic_key`, respectively. The model omits embeddings and topic model tables. The `gist_learning` report shows videos per topic, videos per channel, watch time by channel (sum of `duration_seconds`), and total video count.

## Lessons

- The F2 run could use one Spark session at a time. Starting a second session immediately returned HTTP 430 `TooManyRequestsForCapacity`. The sequential notebook activities fit the capacity.
- Fabric uses `%%spark` for Scala cells. The Scala REPL cannot see classes in the default package, so the jar uses `package gist`.
- Fabric Environment matches custom libraries by filename and misses changes uploaded under the same name. The verified build used wheel version `0.1.1` and `silver-videos-0.1.1.jar`.

## Next steps

- Set up Fabric Git integration for notebooks, monitoring and alerts for failed runs, and infrastructure as code.
