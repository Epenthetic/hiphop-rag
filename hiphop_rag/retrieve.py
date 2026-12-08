"""One retrieval entry point for ask and eval, so both measure the same thing.

Modes:
  vector  embeddings in Chroma (cosine)
  bm25    keyword search (bm25.py)
  hybrid  both, fused with Reciprocal Rank Fusion
Then, optionally: alias expansion before (aliases.py) and cross-encoder
reranking after (rerank.py).
"""
from . import bm25
from .config import RETRIEVERS as MODES, Config
from .embed import get_embedder
from .store import Store


class Retriever:
    def __init__(self, cfg: Config, mode: str | None = None):
        self.cfg = cfg
        self.mode = mode or cfg.retriever
        if self.mode not in MODES:
            raise SystemExit(f"Unknown retriever '{self.mode}', expected one of {MODES}")
        self._store = self._embedder = self._bm25 = None
        self.alias_table = None
        if cfg.aliases:
            from . import aliases
            self.alias_table = aliases.load(cfg)

    def rewrite(self, question: str) -> str:
        """The query actually searched: the question plus alias expansion."""
        if self.alias_table is None:
            return question
        from .aliases import expand
        return expand(question, self.alias_table)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder(self.cfg)
        return self._embedder

    @property
    def store(self) -> Store:
        if self._store is None:
            self._store = Store(self.cfg, self.embedder.name)
        return self._store

    @property
    def keyword(self) -> bm25.BM25:
        if self._bm25 is None:
            self._bm25 = bm25.load(self.cfg)
        return self._bm25

    def search(self, question: str, k: int, where: dict | None = None) -> list[dict]:
        question = self.rewrite(question)
        if not self.cfg.rerank:
            return self.first_stage(question, k, where)
        from .rerank import rerank
        hits = self.first_stage(question, max(k, self.cfg.rerank_depth), where)
        return rerank(self.cfg, question, hits)[:k]

    def first_stage(self, question: str, k: int, where: dict | None = None) -> list[dict]:
        if self.mode == "vector":
            return self.store.search(self.embedder.embed_query(question), k, where)
        if self.mode == "bm25":
            return self.keyword.search(question, k, where)
        # Fuse deeper lists than k: a chunk ranked 30th by one method and 3rd
        # by the other should still be able to reach the top k.
        depth = max(k, self.cfg.fusion_depth)
        vec = self.store.search(self.embedder.embed_query(question), depth, where)
        kw = self.keyword.search(question, depth, where)
        if self.cfg.fusion == "article":
            return bm25.rrf_articles([vec, kw], k)
        return bm25.rrf([vec, kw], k)

    def titles(self) -> set[str]:
        if self.mode == "bm25":
            return {c["metadata"]["title"] for c in self.keyword.chunks}
        return self.store.titles()
