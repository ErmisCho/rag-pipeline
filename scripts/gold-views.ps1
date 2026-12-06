# Demo item 3: shows the Gold topic versions and the December topic ranking.
# Run: powershell -File C:\Users\Administrator\Backup\Projects\rag-pipeline-gold\scripts\gold-views.ps1
Set-Location 'C:\Users\Administrator\Backup\Projects\rag-pipeline\data_platform'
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
