<#
.SYNOPSIS
Start the Producer web UI (python -m hiphop_rag serve).

.DESCRIPTION
Port: -Port, else the SERVE_PORT environment variable, else 8000. A port that
is given but not usable (not a number, outside 1-65535, a reserved system port
1-1023, in use, or blocked by Windows) stops the script with the reason; it
never falls back to another port.

Models: before serving, the server checks that Ollama has the chat and
embedding models. If one is missing it lists the Ollama model folders it can
find (OLLAMA_MODELS, Ollama's default folder, folders named in Ollama's logs)
and the models in each, and stops. -ModelsDir adds a folder to that search;
-PickModelsDir opens a folder picker instead. -ChatModel answers with another
model Ollama has, for this run only.

.EXAMPLE
scripts\serve.ps1
scripts\serve.ps1 -Port 8080
scripts\serve.ps1 -WebLookup anthropic
scripts\serve.ps1 -ModelsDir "D:\Ollama\models"
scripts\serve.ps1 -PickModelsDir
scripts\serve.ps1 -ChatModel qwen3.5:4b
#>
param(
    # 1024-65535. Kept as text so the server reports a mistyped value itself.
    [string]$Port,
    # Interface to bind. The default keeps the UI on this machine.
    [string]$BindHost = "127.0.0.1",
    # Optional web lookup provider; its key must be in the environment.
    [ValidateSet("anthropic", "openai", "gemini")]
    [string]$WebLookup,
    # An Ollama model folder to look in if a model is missing.
    [string]$ModelsDir,
    # Choose that folder in a File Explorer dialog.
    [switch]$PickModelsDir,
    # Chat model for this run (must be in Ollama). Default: CHAT_MODEL, else qwen3.5:9b.
    [string]$ChatModel
)

$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if ($PickModelsDir) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = "Choose an Ollama model folder (it contains 'blobs' and 'manifests')"
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
        Write-Host "No folder chosen. The server was not started."
        exit 1
    }
    $ModelsDir = $dialog.SelectedPath
}
if ($ModelsDir -and -not (Test-Path $ModelsDir -PathType Container)) {
    Write-Host "Error: $ModelsDir is not a folder. The server was not started."
    exit 1
}

$cliArgs = @("-m", "hiphop_rag", "serve", "--host", $BindHost)
if ($PSBoundParameters.ContainsKey("Port")) { $cliArgs += @("--port", $Port) }
if ($ModelsDir) { $cliArgs += @("--models-dir", $ModelsDir) }

$previousWeb = $env:WEB_LOOKUP
$previousChat = $env:CHAT_MODEL
Push-Location $root
try {
    if ($WebLookup) { $env:WEB_LOOKUP = $WebLookup }
    if ($ChatModel) { $env:CHAT_MODEL = $ChatModel }
    & $python @cliArgs
    $code = $LASTEXITCODE
} finally {
    # don't leave these settings in this shell
    $env:WEB_LOOKUP = $previousWeb
    $env:CHAT_MODEL = $previousChat
    Pop-Location
}
exit $code
