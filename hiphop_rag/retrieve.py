"""One retrieval entry point for ask and eval, so both measure the same thing.

Modes:
  vector  embeddings in Chroma (cosine)
  bm25    keyword search (bm25.py)
  hybrid  both, fused with Reciprocal Rank Fusion
Then, optionally: alias expansion before (aliases.py), cross-encoder
reranking after (rerank.py), and neighbour expansion (widen).
"""
import re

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
        self._store = self._embedder = self._bm25 = self._router = None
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

    @property
    def router(self):
        if self._router is None:
            from .router import get_router
            self._router = get_router(self.cfg)
        return self._router

    def search(self, question: str, k: int, where: dict | None = None) -> list[dict]:
        original = question
        question = self.rewrite(question)
        if not self.cfg.rerank:
            hits = self.first_stage(question, k, where)
        else:
            from .rerank import rerank
            hits = self.first_stage(question, max(k, self.cfg.rerank_depth), where)
            hits = rerank(self.cfg, question, hits)[:k]
        # Needs the router's name tables, so not before `credits` has been built
        if (self.cfg.entity_steer and self.cfg.router and where is None and self.mode == "vector"
                and self.cfg.credits_path.exists()):
            hits = self.steer(original, question, hits, k)
        return hits

    def steer(self, original: str, question: str, hits: list[dict], k: int,
              per_page: int = 2, max_pages: int = 4) -> list[dict]:
        """Add the best chunks from the articles of names found in the question.

        A vector search over the whole corpus ranks chunks by topic: "Jay-Z
        and Eminem on Renegade" brings back both career overviews, while the
        passage about the song may rank lower than k. Searching inside each
        named article separately gives its best chunks a place in the pool;
        all candidates are then ranked by distance, minus ENTITY_BONUS for
        chunks from a named article."""
        pages = self.router.route(original).pages[:max_pages]
        if not pages:
            return hits
        vec = self.embedder.embed_query(question)
        pool = {h["id"]: h for h in hits}
        for page in pages:
            for h in self.store.search(vec, per_page, {"title": page}):
                pool.setdefault(h["id"], h)
        named = set(pages)
        score = lambda h: h["distance"] - (self.cfg.entity_bonus if h["metadata"].get("title") in named else 0)
        return sorted(pool.values(), key=score)[:k]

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

    def widen(self, hits: list[dict], n: int, exclude: set[str] | frozenset = frozenset()) -> list[dict]:
        """Neighbour expansion: merge each of the top n hits with the chunks
        just before and after it in the same section. A chunk is ~300 words,
        so a hit can start just past the sentence that answers the question
        (Ja Rule#28 is retrieved, the "took a toll" sentence is in #27).
        A merged hit lists its chunk ids in "ids"; later hits it absorbed
        are dropped, so no text appears twice."""
        out, taken = [], set()
        for rank, h in enumerate(hits):
            if h["id"] in taken:
                continue
            m = re.fullmatch(r"(.+)#(\d+)", h["id"])
            if rank >= n or not m:
                out.append(h)
                taken.add(h["id"])
                continue
            title, i = m.group(1), int(m.group(2))
            before, after = f"{title}#{i - 1}", f"{title}#{i + 1}"
            near = self.store.get([before, after])
            section = h["metadata"]["section"]
            ids, text = [h["id"]], h["text"]
            earlier = {x["id"] for x in out} | taken | set(exclude)
            if before in near and before not in earlier and near[before]["metadata"]["section"] == section:
                text, ids = join_overlap(near[before]["text"], text), [before] + ids
            if after in near and after not in earlier and near[after]["metadata"]["section"] == section:
                text, ids = join_overlap(text, near[after]["text"]), ids + [after]
            out.append({**h, "text": text, "ids": ids} if len(ids) > 1 else h)
            taken.update(ids)
        return out

    def titles(self) -> set[str]:
        if self.mode == "bm25":
            return {c["metadata"]["title"] for c in self.keyword.chunks}
        return self.store.titles()


def join_overlap(a: str, b: str, max_overlap: int = 120) -> str:
    """Join two consecutive chunks, dropping the words b repeats from the end
    of a (chunking carries ~50 words of overlap forward)."""
    aw, bw = a.split(), b.split()
    for k in range(min(len(aw), len(bw), max_overlap), 4, -1):
        if aw[-k:] == bw[:k]:
            return " ".join(aw + bw[k:])
    return a + "\n" + b
