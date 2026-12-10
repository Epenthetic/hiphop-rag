#!/usr/bin/env sh
# Start the Producer web UI (python -m hiphop_rag serve).
#
#   scripts/serve.sh [--port N] [--host ADDR] [--web anthropic|openai|gemini]
#                    [--models-dir DIR] [--chat-model NAME]
#
# Port: --port, else the SERVE_PORT environment variable, else 8000. A port
# that is given but not usable (not a number, outside 1-65535, a reserved
# system port 1-1023, in use, or blocked by the OS) stops the script with the
# reason; it never falls back to another port.
# Models: the server checks Ollama has the chat and embedding models first; if
# not, it lists the Ollama model folders it finds. --models-dir adds a folder
# to that search; --chat-model answers with another model Ollama has.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
python="$root/.venv/bin/python"
[ -x "$python" ] || python="$root/.venv/Scripts/python.exe"
[ -x "$python" ] || python=python

host=127.0.0.1
port_given=0
port=""
models_dir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --port) [ $# -ge 2 ] || { echo "Error: --port needs a value" >&2; exit 2; }
                port=$2; port_given=1; shift 2 ;;
        --host) [ $# -ge 2 ] || { echo "Error: --host needs a value" >&2; exit 2; }
                host=$2; shift 2 ;;
        --web)  case "$2" in
                    anthropic|openai|gemini) export WEB_LOOKUP=$2 ;;
                    *) echo "Error: --web must be anthropic, openai or gemini" >&2; exit 2 ;;
                esac
                shift 2 ;;
        --models-dir) [ $# -ge 2 ] || { echo "Error: --models-dir needs a value" >&2; exit 2; }
                [ -d "$2" ] || { echo "Error: $2 is not a folder. The server was not started." >&2; exit 1; }
                models_dir=$2; shift 2 ;;
        --chat-model) [ $# -ge 2 ] || { echo "Error: --chat-model needs a value" >&2; exit 2; }
                export CHAT_MODEL=$2; shift 2 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "Error: unknown option $1" >&2; exit 2 ;;
    esac
done

cd "$root"
set -- serve --host "$host"
[ "$port_given" = 1 ] && set -- "$@" --port "$port"
[ -n "$models_dir" ] && set -- "$@" --models-dir "$models_dir"
exec "$python" -m hiphop_rag "$@"
