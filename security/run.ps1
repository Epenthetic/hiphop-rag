# Run the adversarial tests against a running `python -m hiphop_rag serve`.
# Everything stays on this machine: no telemetry, no cloud attack generation,
# no result sharing, no update check.
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PROMPTFOO_DISABLE_REMOTE_GENERATION = "1"
$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "1"
$env:PROMPTFOO_DISABLE_SHARING = "1"
$env:PROMPTFOO_DISABLE_UPDATE = "1"

$dir = $PSScriptRoot
New-Item -ItemType Directory -Force (Join-Path $dir "results") | Out-Null
promptfoo eval -c (Join-Path $dir "promptfooconfig.yaml") --no-cache `
    -o (Join-Path $dir "results\latest.json") @args
