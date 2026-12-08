"""Retrieve, build the prompt, generate a cited answer."""
import requests

from .config import Config
from .retrieve import Retriever

SYSTEM_PROMPT = """You answer questions about hip-hop using only the numbered sources provided.
Some sources are credit lists taken from the articles' track listings and personnel sections.

Rules:
- Use only facts stated in the sources. If they don't answer the question, say so plainly and stop.
- Cite the sources you use inline, like [1] or [2][4], right after the claim they support.
- Do not add facts from your own knowledge, even if you are confident in them.
- Keep the answer short and direct."""


def retrieve(cfg: Config, question: str, k: int | None = None,
             where: dict | None = None) -> list[dict]:
    return Retriever(cfg).search(question, k or cfg.top_k, where)


def gather(cfg: Config, question: str, k: int | None = None,
           retriever: Retriever | None = None, router=None) -> tuple[str, list[dict]]:
    """(route, sources). Without the router every question is "rag"."""
    k = k or cfg.top_k
    retriever = retriever or Retriever(cfg)
    if not cfg.router:
        return "rag", retriever.search(question, k)
    from . import credits
    from .router import Router
    router = router or Router(cfg)
    r = router.route(question)
    facts = credits.facts(credits.connect(cfg), r) if r.route != "rag" else []
    if r.route == "sql" and facts:
        return "sql", facts
    if r.route == "both" and facts:
        return "both", facts + retriever.search(question, max(k - len(facts), 3))
    return "rag", retriever.search(question, k)


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    blocks = []
    for n, h in enumerate(hits, 1):
        m = h["metadata"]
        blocks.append(f"[{n}] {m['title']} > {m['section']}\n{h['text']}")
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def generate(cfg: Config, messages: list[dict]) -> str:
    body = {"model": cfg.chat_model, "messages": messages, "stream": False, "think": cfg.chat_think,
            "options": {"temperature": 0.1, "num_ctx": cfg.chat_ctx, "seed": cfg.chat_seed}}
    for attempt in range(2):
        r = requests.post(cfg.ollama_url.rstrip("/") + "/api/chat", json=body, timeout=600)
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"].strip()
        if content:
            return content
        if data.get("done_reason") == "length":
            return "(No answer: the model ran out of context. Raise CHAT_CTX or lower -k.)"
        # Rarely the model stops at once with nothing written (seen once in
        # ~80 eval answers; not reproducible). Retry once with another seed.
        body["options"]["seed"] = cfg.chat_seed + 1
    return "(No answer: the model returned an empty reply twice.)"


def how_found(h: dict) -> str:
    """Where a source came from and its score, for display."""
    m = h["metadata"]
    if m.get("kind") == "credits":
        return "credits database"
    if "rerank" in h:
        return f"rerank {h['rerank']:.2f}"
    if "rrf" in h:
        return f"rrf {h['rrf']:.4f}"
    if "score" in h:
        return f"bm25 {h['score']:.2f}"
    return f"distance {h['distance']:.3f}"


def print_sources(hits: list[dict]) -> None:
    for n, h in enumerate(hits, 1):
        m = h["metadata"]
        print(f"  [{n}] {m['title']} > {m['section']}  ({how_found(h)})  {m['url']}")


def run(cfg: Config, question: str, k: int | None, retrieve_only: bool) -> None:
    retriever = Retriever(cfg)
    searched = retriever.rewrite(question)
    if searched != question:
        print(f"Searching: {searched}")
    route, hits = gather(cfg, question, k, retriever)
    if cfg.router:
        print(f"Route: {route}")
    if not hits:
        print("Index is empty. Run index first.")
        return
    if retrieve_only:
        print_sources(hits)
        return
    print(generate(cfg, build_messages(question, hits)))
    print("\nSources:")
    print_sources(hits)


def unload(cfg: Config) -> None:
    """Ask Ollama to drop the chat model from memory now instead of after its idle timeout."""
    try:
        requests.post(cfg.ollama_url.rstrip("/") + "/api/generate",
                      json={"model": cfg.chat_model, "keep_alive": 0}, timeout=30)
    except requests.RequestException:
        pass
