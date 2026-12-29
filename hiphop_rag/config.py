"""Settings in one place. Override any of them with environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RETRIEVERS = ("vector", "bm25", "hybrid")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Config:
    # Paths
    data_dir: Path = Path(_env("DATA_DIR", str(ROOT / "data")))
    chroma_dir: Path = Path(_env("CHROMA_DIR", str(ROOT / "chroma")))
    results_dir: Path = Path(_env("RESULTS_DIR", str(ROOT / "eval" / "results")))
    collection: str = _env("COLLECTION", "hiphop")

    # Ollama. 127.0.0.1, not "localhost": on Windows, "localhost" tries IPv6
    # (::1) first, where Ollama doesn't listen, and each request waited ~2 s
    # for the fallback to IPv4 (D40).
    ollama_url: str = _env("OLLAMA_URL", "http://127.0.0.1:11434")
    embed_model: str = _env("EMBED_MODEL", "nomic-embed-text")
    chat_model: str = _env("CHAT_MODEL", "qwen3.5:9b")
    # Where the chat model runs (llm.py): "ollama", or "openai" for any
    # OpenAI-compatible server such as llama.cpp's llama-server at CHAT_URL.
    # The embedder always uses Ollama. CHAT_API_KEY is read from the
    # environment when needed and never stored in settings or eval results.
    chat_backend: str = _env("CHAT_BACKEND", "ollama")
    chat_url: str = _env("CHAT_URL", "http://127.0.0.1:8089")
    # Context window for generation. Ollama's default (4096) is too small for
    # six chunks plus a reasoning trace.
    chat_ctx: int = int(_env("CHAT_CTX", "8192"))
    # Qwen3-family models reason before answering unless told not to. For
    # answers drawn from given sources the trace adds latency and can use up
    # the context window before any answer is written; off by default.
    chat_think: bool = _env("CHAT_THINK", "0") == "1"
    # Fixed sampling seed so repeated eval runs give the same answers.
    chat_seed: int = int(_env("CHAT_SEED", "42"))
    # nomic-embed-text was trained with these task prefixes. Other embedding
    # models use different ones (or none): check the model card if you switch.
    doc_prefix: str = _env("DOC_PREFIX", "search_document: ")
    query_prefix: str = _env("QUERY_PREFIX", "search_query: ")

    # "ollama" for real use; "hash" is a crude offline embedder for tests.
    embedder: str = _env("EMBEDDER", "ollama")

    # Corpus scope
    first_year: int = int(_env("FIRST_YEAR", "1997"))
    last_year: int = int(_env("LAST_YEAR", "2009"))
    # Also add songs and albums filed under the kept artists' categories
    # that no year page links (ingest.second_hop, D44)
    second_hop: bool = _env("SECOND_HOP", "1") == "1"

    # Chunking (in words, not tokens; ~0.75 words per token for English)
    chunk_words: int = int(_env("CHUNK_WORDS", "300"))
    overlap_words: int = int(_env("OVERLAP_WORDS", "50"))

    # Retrieval
    top_k: int = int(_env("TOP_K", "6"))
    # Merge each of the top N hits with its neighbouring chunks in the same section (Retriever.widen)
    neighbors: int = int(_env("NEIGHBORS", "3"))
    # vector, bm25 or hybrid (see retrieve.py)
    retriever: str = _env("RETRIEVER", "vector")
    # In hybrid mode, how many results from each method go into the fusion
    fusion_depth: int = int(_env("FUSION_DEPTH", "50"))
    # RRF over chunk ranks ("chunk") or over article ranks ("article")
    fusion: str = _env("FUSION", "chunk")
    # Append article names for aliases found in the query (aliases.py)
    aliases: bool = _env("ALIASES", "1") == "1"
    # Cross-encoder reranking of the first-stage top RERANK_DEPTH (rerank.py)
    rerank: bool = _env("RERANK", "0") == "1"
    # Send credit questions to the credits database (router.py)
    router: bool = _env("ROUTER", "1") == "1"
    # Also search inside the articles of names the router finds in the
    # question (retrieve.py); ENTITY_BONUS lowers their chunks' distance
    entity_steer: bool = _env("ENTITY_STEER", "1") == "1"
    entity_bonus: float = float(_env("ENTITY_BONUS", "0.05"))
    # Agent mode (agent.py): the model may run up to AGENT_STEPS more
    # searches or credit lookups before it answers
    agent: bool = _env("AGENT", "0") == "1"
    agent_steps: int = int(_env("AGENT_STEPS", "3"))
    # Decline without calling any model when the question names nothing the
    # router knows and its nearest chunk is farther than this (answer.py).
    # 0 turns the gate off.
    gate_distance: float = float(_env("GATE_DISTANCE", "0.36"))
    rerank_depth: int = int(_env("RERANK_DEPTH", "30"))
    rerank_repo: str = _env("RERANK_REPO", "Xenova/bge-reranker-base")
    rerank_file: str = _env("RERANK_FILE", "onnx/model_int8.onnx")

    # Optional web lookup through a cloud model (web_lookup.py). Off unless the
    # app owner sets WEB_LOOKUP to anthropic, openai or gemini AND that
    # provider's key variable (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY).
    web_lookup: str = _env("WEB_LOOKUP", "")
    web_model: str = _env("WEB_MODEL", "")            # empty: the provider default in web_lookup.py
    web_max_searches: int = int(_env("WEB_MAX_SEARCHES", "3"))     # searches per lookup
    web_max_snippets: int = int(_env("WEB_MAX_SNIPPETS", "5"))     # kept after filtering
    web_hourly_limit: int = int(_env("WEB_LOOKUP_HOURLY_LIMIT", "30"))  # all visitors together

    # Set only by an accepted-change overlay (IMPROVE_OVERLAY, improve.py), never
    # from their own environment variables: one extra answer rule, and the
    # sha256 of the overlay file's bytes, so every saved run shows which
    # overlay produced it.
    extra_rules: str | None = None
    overlay_sha256: str | None = None

    @property
    def pages_path(self) -> Path:
        return self.data_dir / "pages.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache.sqlite"

    @property
    def aliases_path(self) -> Path:
        return self.data_dir / "aliases.jsonl"

    @property
    def credits_path(self) -> Path:
        return self.data_dir / "credits.sqlite"

    @property
    def seeds_path(self) -> Path:
        return self.data_dir / "seeds.txt"

    def snapshot(self) -> dict:
        """Settings that affect results, saved with every eval run."""
        return {
            "embedder": self.embedder,
            "embed_model": self.embed_model,
            "chunk_words": self.chunk_words,
            "overlap_words": self.overlap_words,
            "collection": self.collection,
            "retriever": self.retriever,
            "fusion_depth": self.fusion_depth,
            "fusion": self.fusion,
            "aliases": self.aliases,
            "rerank": self.rerank,
            "router": self.router,
            "entity_steer": self.entity_steer,
            "entity_bonus": self.entity_bonus if self.entity_steer else None,
            "gate_distance": self.gate_distance,
            "rerank_depth": self.rerank_depth,
            "rerank_model": f"{self.rerank_repo}/{self.rerank_file}" if self.rerank else None,
            "top_k": self.top_k,
            "neighbors": self.neighbors,
            "chat_model": self.chat_model,
            "chat_backend": self.chat_backend,
            "agent_steps": self.agent_steps if self.agent else None,
            "chat_ctx": self.chat_ctx,
            "chat_think": self.chat_think,
            "chat_seed": self.chat_seed,
            "overlay_sha256": self.overlay_sha256,
            "extra_rules": self.extra_rules,
        }


CFG = Config()
