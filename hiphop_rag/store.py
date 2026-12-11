"""Chroma vector store wrapper, plus the index command."""
import json

import chromadb

from .config import Config
from .embed import get_embedder


class Store:
    def __init__(self, cfg: Config, embedder_name: str):
        self.client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
        self.name = cfg.collection
        self.embedder_name = embedder_name
        self.col = self.client.get_or_create_collection(
            self.name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedder": embedder_name},
        )
        # Vectors from different models live in different spaces. Querying an
        # index with the wrong model returns confident garbage, so refuse.
        built_with = (self.col.metadata or {}).get("embedder")
        if built_with and built_with != embedder_name:
            raise SystemExit(f"Collection '{self.name}' was built with {built_with}, "
                             f"but the current embedder is {embedder_name}. "
                             f"Re-index with --reset or set COLLECTION to another name.")

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.col = self.client.create_collection(
            self.name, configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedder": self.embedder_name})

    def _all(self, include: list[str], page: int = 5000):
        """Every record, in pages: one get() over the whole collection fails
        past ~32k chunks with metadata ("too many SQL variables" in Chroma)."""
        for offset in range(0, self.col.count(), page):
            yield self.col.get(include=include, limit=page, offset=offset)

    def existing_ids(self) -> set[str]:
        return {i for res in self._all([]) for i in res["ids"]}

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        self.col.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=vectors,
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

    def search(self, vector: list[float], k: int, where: dict | None = None) -> list[dict]:
        res = self.col.query(query_embeddings=[vector], n_results=k, where=where,
                             include=["documents", "metadatas", "distances"])
        return [{"id": i, "text": d, "metadata": m, "distance": dist}
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                         res["metadatas"][0], res["distances"][0])]

    def get(self, ids: list[str]) -> dict[str, dict]:
        """Chunks by id ({id: {"text", "metadata"}}); missing ids are left out."""
        res = self.col.get(ids=ids, include=["documents", "metadatas"])
        return {i: {"text": d, "metadata": m} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])}

    def titles(self) -> set[str]:
        return {m["title"] for res in self._all(["metadatas"]) for m in res["metadatas"]}

    def count(self) -> int:
        return self.col.count()


def run_index(cfg: Config, reset: bool = False, batch_size: int = 64) -> None:
    if not cfg.chunks_path.exists():
        raise SystemExit(f"{cfg.chunks_path} not found. Run chunk first.")
    embedder = get_embedder(cfg)
    store = Store(cfg, embedder.name)
    if reset:
        store.reset()

    with cfg.chunks_path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    have = store.existing_ids()
    todo = [c for c in chunks if c["id"] not in have]
    print(f"{len(chunks)} chunks, {len(have)} already indexed, embedding {len(todo)} "
          f"with {embedder.name}")

    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        vectors = embedder.embed_documents([c["embed_text"] for c in batch])
        store.add(batch, vectors)
        done = i + len(batch)
        if done % (batch_size * 10) == 0 or done == len(todo):
            print(f"  {done}/{len(todo)}")
    print(f"Index has {store.count()} chunks")
