"""One chat call, two backends: Ollama's /api/chat, or an OpenAI-compatible
/v1/chat/completions (llama.cpp's llama-server, for models Ollama doesn't run
well, such as a mixture-of-experts model split across two GPUs).

Both return {"content": str, "tool_calls": [{"id", "name", "arguments": dict}],
"stopped_for_length": bool}, so the pipeline and the agent don't care which
one answered."""
import json
import os

from .config import Config
from .models import post


def chat(cfg: Config, messages: list[dict], tools: list[dict] | None = None,
         seed: int | None = None, ctx: int | None = None) -> dict:
    seed = cfg.chat_seed if seed is None else seed
    if cfg.chat_backend == "openai":
        return _openai(cfg, messages, tools, seed)
    return _ollama(cfg, messages, tools, seed, ctx or cfg.chat_ctx)


def _ollama(cfg, messages, tools, seed, ctx) -> dict:
    body = {"model": cfg.chat_model, "messages": messages, "stream": False, "think": cfg.chat_think,
            "options": {"temperature": 0.1, "num_ctx": ctx, "seed": seed}}
    if tools:
        body["tools"] = tools
    data = post(cfg.ollama_url.rstrip("/") + "/api/chat", body, timeout=600).json()
    msg = data["message"]
    calls = [{"id": f"call{i}", "name": c["function"]["name"],
              "arguments": _args(c["function"].get("arguments"))}
             for i, c in enumerate(msg.get("tool_calls") or [])]
    return {"content": (msg.get("content") or "").strip(), "tool_calls": calls,
            "stopped_for_length": data.get("done_reason") == "length"}


def _openai(cfg, messages, tools, seed) -> dict:
    body = {"model": cfg.chat_model, "messages": messages, "temperature": 0.1, "seed": seed}
    if tools:
        body["tools"] = tools
    headers = {}
    if key := os.environ.get("CHAT_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    data = post(cfg.chat_url.rstrip("/") + "/v1/chat/completions", body, timeout=600,
                headers=headers).json()
    choice = data["choices"][0]
    msg = choice["message"]
    calls = [{"id": c.get("id") or f"call{i}", "name": c["function"]["name"],
              "arguments": _args(c["function"].get("arguments"))}
             for i, c in enumerate(msg.get("tool_calls") or [])]
    return {"content": (msg.get("content") or "").strip(), "tool_calls": calls,
            "stopped_for_length": choice.get("finish_reason") == "length"}


def _args(raw) -> dict:
    """Tool arguments arrive as a dict (Ollama) or a JSON string (OpenAI).
    Anything unparseable becomes {} and the tool rejects it."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def assistant_message(cfg: Config, reply: dict) -> dict:
    """The model's tool-calling turn, in the shape its backend expects back."""
    if cfg.chat_backend == "openai":
        return {"role": "assistant", "content": reply["content"] or None,
                "tool_calls": [{"id": c["id"], "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                               for c in reply["tool_calls"]]}
    return {"role": "assistant", "content": reply["content"],
            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in reply["tool_calls"]]}


def tool_message(cfg: Config, call: dict, content: str) -> dict:
    if cfg.chat_backend == "openai":
        return {"role": "tool", "tool_call_id": call["id"], "content": content}
    return {"role": "tool", "tool_name": call["name"], "content": content}
