# Microsoft Fabric

Build from `data_platform` with `python -m build --wheel`, and from `data_platform/scala` with `sbt package`. Upload the wheel and jar to a Fabric Environment; use Full publish mode for the jar. Attach that Environment and the default Lakehouse to each notebook. Set the Key Vault URL in each parameter cell and grant the notebook identity access to its secrets.

Configure the Data Pipeline in this order: Copy (Postgres through an on-premises gateway into `bronze_videos`, incremental on `rev`) -> `silver_videos` -> `silver_chunks` -> `gold` -> `gold_vectors`. Copy must include all source columns and add a timestamp `_loaded_at` for each load; silver uses it as its bookmark. The silver notebook calls `gist.SilverVideos.run` from a `%%spark` cell. Gold resumes from its Delta watermark and processes up to 2,000 videos per run by default (`GOLD_MAX_BATCH`).

Key Vault secrets: `GEMINI-API-KEYS` (comma-separated) and `PINECONE-API-KEY`.
