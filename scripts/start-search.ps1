$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $repoRoot '.env'
if (-not (Test-Path -LiteralPath $envFile -PathType Leaf)) {
    throw 'Missing root .env. Create it from .env.example and fill in the demo settings.'
}

$requiredKeys = @(
    'GEMINI_API_KEY', 'PINECONE_API_KEY',
    'RABBITMQ_USER', 'RABBITMQ_PASSWORD', 'RABBITMQ_VHOST', 'RABBITMQ_PORT'
)
$configuredKeys = Get-Content -LiteralPath $envFile | ForEach-Object {
    if ($_ -cmatch '^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=') {
        $Matches[1]
    }
}
$missingKeys = $requiredKeys | Where-Object { $configuredKeys -cnotcontains $_ }
if ($missingKeys) {
    throw "Missing required key names in root .env: $($missingKeys -join ', ')"
}

Push-Location -LiteralPath $repoRoot
try {
    docker compose up -d --build api *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker Compose could not start the search API. Check Docker Desktop and the root .env settings.'
    }
} finally {
    Pop-Location
}

$apiUrl = 'http://localhost:8000'
$deadline = (Get-Date).AddSeconds(60)
do {
    curl.exe --fail --silent --max-time 2 --output NUL "$apiUrl/health"
    if ($LASTEXITCODE -eq 0) { break }
    if ((Get-Date) -ge $deadline) { throw 'Search API health check timed out at http://localhost:8000/health.' }
    Start-Sleep -Seconds 1
} while ($true)

$query = '{"question":"How long did it take Anthropic to rewrite its API layer from Python to Rust?","top_k":5}'
$response = $query | curl.exe --fail-with-body --silent --max-time 30 --json '@-' "$apiUrl/videos/search"
if ($LASTEXITCODE -ne 0) { throw 'Demo search request failed. Check the Gemini and demo Pinecone settings.' }
try {
    $hits = @(($response -join "`n") | ConvertFrom-Json)
} catch {
    throw 'Demo search returned invalid JSON.'
}
Write-Output "Demo search hits: $($hits.Count)"
if ($hits.Count -ne 5 -or ($hits | Where-Object { $null -in @($_.title, $_.channel, $_.score, $_.snippet) })) {
    throw 'Expected five hits, each with a title, channel, score, and snippet.'
}
