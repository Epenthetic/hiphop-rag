#!/usr/bin/env sh
# Run the adversarial tests against a running `python -m hiphop_rag serve`,
# then print a readable summary (full results: security/results/latest.json).
# The server's port: SERVE_PORT, else 8000 (the same rule as scripts/serve.sh).
# Everything stays on this machine: no telemetry, no cloud attack generation,
# no result sharing, no update check.
export PROMPTFOO_DISABLE_TELEMETRY=1
export PROMPTFOO_DISABLE_REMOTE_GENERATION=1
export PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=1
export PROMPTFOO_DISABLE_SHARING=1
export PROMPTFOO_DISABLE_UPDATE=1
export SERVE_PORT="${SERVE_PORT:-8000}"

dir=$(dirname "$0")
results="$dir/results/latest.json"
mkdir -p "$dir/results"
rm -f "$results"   # never summarise an old run
promptfoo eval -c "$dir/promptfooconfig.yaml" --no-cache -o "$results" "$@"

python="$dir/../.venv/bin/python"
[ -x "$python" ] || python="$dir/../.venv/Scripts/python.exe"
[ -x "$python" ] || python=python3
echo
"$python" "$dir/summary.py" "$results"
