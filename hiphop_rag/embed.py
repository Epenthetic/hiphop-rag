"""Embedders. Both expose embed_documents() and embed_query()."""
import hashlib
import math
import re

import requests

from .config import Config


class OllamaEmbedder:
    def __init__(self, cfg: Config):
        self.url = cfg.ollama_url.rstrip("/") + "/api/embed"
        self.model = cfg.embed_model
        self.doc_prefix = cfg.doc_prefix
        self.query_prefix = cfg.query_prefix
        self.name = f"ollama:{self.model}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        r = requests.post(self.url, json={"model": self.model, "input": texts},
                          timeout=300)
        r.raise_for_status()
        return r.json()["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


class HashEmbedder:
    """Bag-of-words hashed into a fixed vector. No semantics at all: it only
    matches shared words. Used for tests and as a baseline to beat."""

    def __init__(self, dims: int = 1024):
        self.dims = dims
        self.name = f"hash:{dims}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embedder(cfg: Config):
    if cfg.embedder == "hash":
        return HashEmbedder()
    return OllamaEmbedder(cfg)
