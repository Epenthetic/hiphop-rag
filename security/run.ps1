# Run the adversarial tests against a running `python -m hiphop_rag serve`,
# then print a readable summary (full results: security\results\latest.json).
# The server's port: SERVE_PORT, else 8000 (the same rule as scripts/serve.ps1).
# Everything stays on this machine: no telemetry, no cloud attack generation,
# no result sharing, no update check.
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PROMPTFOO_DISABLE_REMOTE_GENERATION = "1"
$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "1"
$env:PROMPTFOO_DISABLE_SHARING = "1"
$env:PROMPTFOO_DISABLE_UPDATE = "1"
if (-not $env:SERVE_PORT) { $env:SERVE_PORT = "8000" }

$dir = $PSScriptRoot
$results = Join-Path $dir "results\latest.json"
New-Item -ItemType Directory -Force (Join-Path $dir "results") | Out-Null
Remove-Item $results -ErrorAction SilentlyContinue   # never summarise an old run
promptfoo eval -c (Join-Path $dir "promptfooconfig.yaml") --no-cache -o $results @args

$python = Join-Path $dir "..\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
Write-Host ""
& $python (Join-Path $dir "summary.py") $results
