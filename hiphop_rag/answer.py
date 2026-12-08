"""Retrieve, build the prompt, generate a cited answer."""
import requests

from .config import Config
from .retrieve import Retriever

SYSTEM_PROMPT = """You answer questions about hip-hop using only the numbered sources provided.

Rules:
- Use only facts stated in the sources. If they don't answer the question, say so plainly and stop.
- Cite the sources you use inline, like [1] or [2][4], right after the claim they support.
- Do not add facts from your own knowledge, even if you are confident in them.
- Keep the answer short and direct."""


def retrieve(cfg: Config, question: str, k: int | None = None,
             where: dict | None = None) -> list[dict]:
    return Retriever(cfg).search(question, k or cfg.top_k, where)


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    blocks = []
    for n, h in enumerate(hits, 1):
        m = h["metadata"]
        blocks.append(f"[{n}] {m['title']} > {m['section']}\n{h['text']}")
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def generate(cfg: Config, messages: list[dict]) -> str:
    r = requests.post(cfg.ollama_url.rstrip("/") + "/api/chat",
                      json={"model": cfg.chat_model, "messages": messages,
                            "stream": False, "options": {"temperature": 0.1}},
                      timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def print_sources(hits: list[dict]) -> None:
    for n, h in enumerate(hits, 1):
        m = h["metadata"]
        if "rerank" in h:
            how = f"rerank {h['rerank']:.2f}"
        elif "rrf" in h:
            how = f"rrf {h['rrf']:.4f}"
        elif "score" in h:
            how = f"bm25 {h['score']:.2f}"
        else:
            how = f"distance {h['distance']:.3f}"
        print(f"  [{n}] {m['title']} > {m['section']}  ({how})  {m['url']}")


def run(cfg: Config, question: str, k: int | None, retrieve_only: bool) -> None:
    retriever = Retriever(cfg)
    searched = retriever.rewrite(question)
    if searched != question:
        print(f"Searching: {searched}")
    hits = retriever.search(question, k or cfg.top_k)
    if not hits:
        print("Index is empty. Run index first.")
        return
    if retrieve_only:
        print_sources(hits)
        return
    print(generate(cfg, build_messages(question, hits)))
    print("\nSources:")
    print_sources(hits)
