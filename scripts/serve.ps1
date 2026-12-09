<#
.SYNOPSIS
Start the Producer web UI (python -m hiphop_rag serve).

.DESCRIPTION
Port: -Port, else the SERVE_PORT environment variable, else 8000. A port that
is given but not usable (not a number, outside 1-65535, a reserved system port
1-1023, in use, or blocked by Windows) stops the script with the reason; it
never falls back to another port.

.EXAMPLE
scripts\serve.ps1
scripts\serve.ps1 -Port 8080
scripts\serve.ps1 -WebLookup anthropic
#>
param(
    # 1024-65535. Kept as text so the server reports a mistyped value itself.
    [string]$Port,
    # Interface to bind. The default keeps the UI on this machine.
    [string]$BindHost = "127.0.0.1",
    # Optional web lookup provider; its key must be in the environment.
    [ValidateSet("anthropic", "openai", "gemini")]
    [string]$WebLookup
)

$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$cliArgs = @("-m", "hiphop_rag", "serve", "--host", $BindHost)
if ($PSBoundParameters.ContainsKey("Port")) { $cliArgs += @("--port", $Port) }

$previousWeb = $env:WEB_LOOKUP
Push-Location $root
try {
    if ($WebLookup) { $env:WEB_LOOKUP = $WebLookup }
    & $python @cliArgs
    $code = $LASTEXITCODE
} finally {
    $env:WEB_LOOKUP = $previousWeb   # don't leave the setting in this shell
    Pop-Location
}
exit $code
