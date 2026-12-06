# Opens everything the interview demo shows. Run: powershell -File scripts\open-demo.ps1
$demo = 'C:\Users\Administrator\Backup\Projects\rag-pipeline\data_platform'

# Quick health check of the local services.
foreach ($svc in @(
    @{ Name = 'Gist test library'; Url = 'http://localhost:8003' },
    @{ Name = 'Airflow'; Url = 'http://localhost:8088' },
    @{ Name = 'Search API'; Url = 'http://localhost:8000/docs' }
)) {
    try {
        Invoke-WebRequest $svc.Url -UseBasicParsing -TimeoutSec 5 | Out-Null
        Write-Host "OK    $($svc.Name)" -ForegroundColor Green
    } catch {
        Write-Host "DOWN  $($svc.Name) ($($svc.Url))" -ForegroundColor Red
    }
}

# Browser tabs, in talk-track order.
@(
    'http://localhost:8003',
    'http://localhost:8088/dags/gist_platform',
    'https://app.fabric.microsoft.com/groups/c351ff09-ff6e-4abc-b13f-6bb357e4bc83/list?experience=fabric-developer',
    'https://github.com/ErmisCho/rag-pipeline/actions/workflows/data-platform.yml',
    'https://portal.azure.com/#@johnjohnwickyzzgmail.onmicrosoft.com/resource/subscriptions/9b6567d1-e08e-468e-a18b-66e93ab3ce8e/resourceGroups/gist-rg/providers/Microsoft.Fabric/capacities/gistcapfr/overview'
) | ForEach-Object { Start-Process $_; Start-Sleep -Milliseconds 400 }

# Terminals: Gold SQL views (item 3) and Airflow backfill (item 2).
Start-Process powershell -ArgumentList '-NoExit', '-Command', "Set-Location '$demo'; Write-Host 'Item 3: paste the Gold SQL script from docs/demo-script.md'"
Start-Process powershell -ArgumentList '-NoExit', '-Command', "Set-Location '$demo\airflow'; Write-Host 'Item 2 backfill:'; Write-Host 'docker compose exec airflow-scheduler airflow backfill create --dag-id gist_platform --from-date 2026-12-01 --to-date 2026-12-01'"

# The talk track itself.
Start-Process 'C:\Users\Administrator\Backup\Projects\rag-pipeline-gold\docs\demo-script.md'
