"""Check that Ollama has the models this project needs; if not, find them.

Ollama keeps models in one folder (its "model location"). If that setting
points somewhere else, for example after a drive letter changes, Ollama
starts with an empty or different folder and the models seem to be gone
although they are still on disk. This module reports which required models
the running Ollama lacks and lists the model folders it can find, with the
models each holds, so you can point Ollama back at the right one instead of
downloading again.

Where it looks for model folders:
- OLLAMA_MODELS (this process's environment)
- Ollama's default folder (~/.ollama/models)
- every folder named in Ollama's own server logs (it logs OLLAMA_MODELS at
  each start), which finds earlier locations
- folders you pass in (`models --dir`, `serve.ps1 -ModelsDir` or `-PickModelsDir`)
"""
import os
import re
import time
from pathlib import Path

import requests

from .config import Config

# Manifest layouts: older and newer Ollama versions
MANIFEST_DIRS = [("manifests", "registry.ollama.ai", "library"),
                 ("manifests-v2", "ollama.com", "library")]
LOG_SETTING = re.compile(r"OLLAMA_MODELS:([^\s\]]+)")


class ModelError(RuntimeError):
    """A required model is missing or Ollama can't be reached; the message says what to do."""


def installed(cfg: Config) -> list[str] | None:
    """Model names the running Ollama has, or None if it can't be reached."""
    try:
        r = requests.get(cfg.ollama_url.rstrip("/") + "/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return None


def has(names: list[str], model: str) -> bool:
    """"nomic-embed-text" means the "latest" tag."""
    want = model if ":" in model else model + ":latest"
    return want in names or model in names


def store_models(folder: Path) -> list[str]:
    """Models in an Ollama model folder, as name:tag, read from its manifests."""
    found = set()
    for parts in MANIFEST_DIRS:
        lib = Path(folder, *parts)
        if lib.is_dir():
            for name in lib.iterdir():
                if name.is_dir():
                    found.update(f"{name.name}:{tag.name}" for tag in name.iterdir() if tag.is_file())
    return sorted(found)


def log_dirs() -> list[Path]:
    """Where Ollama writes its server logs on this system."""
    dirs = [Path.home() / ".ollama" / "logs"]
    if os.environ.get("LOCALAPPDATA"):
        dirs.insert(0, Path(os.environ["LOCALAPPDATA"]) / "Ollama")
    return dirs


def logged_stores(dirs: list[Path]) -> list[Path]:
    """Model folders named in Ollama's server logs, most recent log first."""
    out: list[Path] = []
    logs = [f for d in dirs if d.is_dir() for f in d.glob("server*.log")]
    for f in sorted(logs, key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in LOG_SETTING.finditer(text):
            p = Path(m.group(1).replace("\\\\", "\\"))
            if p not in out:
                out.append(p)
    return out


def candidate_stores(extra: list[Path] = (), dirs: list[Path] | None = None) -> list[tuple[Path, str]]:
    """(folder, where it came from) for every model folder that exists."""
    found: list[tuple[Path, str]] = []
    def add(p: Path, why: str) -> None:
        p = Path(p)
        if p.is_dir() and all(p.resolve() != q.resolve() for q, _ in found):
            found.append((p, why))
    for p in extra:
        add(p, "given")
    if os.environ.get("OLLAMA_MODELS"):
        add(Path(os.environ["OLLAMA_MODELS"]), "OLLAMA_MODELS")
    add(Path.home() / ".ollama" / "models", "Ollama default")
    for p in logged_stores(log_dirs() if dirs is None else dirs):
        add(p, "named in Ollama's logs")
    return found


def check(cfg: Config, extra: list[Path] = (), dirs: list[Path] | None = None) -> str:
    """Raise ModelError with a report if Ollama lacks a required model.
    Returns a one-line summary when everything is there."""
    names = installed(cfg)
    if names is None:
        raise ModelError(f"Ollama isn't reachable at {cfg.ollama_url}. Start Ollama "
                         "(or set OLLAMA_URL) and try again.")
    # A chat model on another server (CHAT_BACKEND=openai) isn't Ollama's to check.
    required = {"chat": cfg.chat_model} if cfg.chat_backend == "ollama" else {}
    if cfg.embedder == "ollama":
        required["embedding"] = cfg.embed_model
    missing = {role: m for role, m in required.items() if not has(names, m)}
    if not missing:
        return "Ollama has " + ", ".join(f"{m} ({role})" for role, m in required.items())

    lines = ["Ollama is running but lacks: "
             + ", ".join(f"{m} ({role} model)" for role, m in missing.items()) + "."]
    lines.append("It has: " + (", ".join(names) if names else "no models") + ".")
    stores = candidate_stores(list(extra), dirs)
    holding = [(p, why, ms) for p, why in stores
               if (ms := store_models(p)) and any(has(ms, m) for m in missing.values())]
    if holding:
        lines.append("")
        lines.append("Model folders on this machine that have them:")
        for p, why, ms in holding:
            lines.append(f"  {p}  ({why}): {', '.join(ms)}")
        lines.append("To use one, point Ollama at it and restart Ollama: Ollama app > Settings > "
                     "Model location, or set the OLLAMA_MODELS environment variable.")
    elif stores:
        lines.append("")
        lines.append("None of these model folders has them: "
                     + "; ".join(f"{p} ({why})" for p, why in stores) + ".")
    if "chat" in missing:
        chat = [n for n in names if not n.startswith(cfg.embed_model.split(":")[0])]
        if chat:
            lines.append(f"Or answer with a model Ollama already has: set CHAT_MODEL or use the "
                         f"launch script's chat model option, e.g. {chat[0]}. Results in "
                         "docs/evaluation.md were measured with the default.")
    lines.append("Or download: " + "; ".join(f"ollama pull {m}" for m in missing.values()))
    if "embedding" in missing:
        lines.append("The search index records the embedding model that built it and refuses "
                     "another; switching embedding models means a full re-index.")
    raise ModelError("\n".join(lines))


def post(url: str, body: dict, timeout: float, headers: dict | None = None) -> requests.Response:
    """POST to Ollama; retry once after a server error or a dropped connection.

    Ollama's runner for the 9B model crashes now and then on this machine
    (llama-server exit 0xc0000409; seen 3-11 times per Ollama session in its
    logs). Ollama reloads the model and the next request works, but the
    request in flight gets a 500. Errors in the request itself (4xx) are not
    retried: repeating them can't help."""
    for attempt in (1, 2):
        try:
            r = requests.post(url, json=body, timeout=timeout, headers=headers)
            if r.status_code < 500 or attempt == 2:
                r.raise_for_status()
                return r
        except requests.ConnectionError:
            if attempt == 2:
                raise
        time.sleep(2)
    raise AssertionError("unreachable")
