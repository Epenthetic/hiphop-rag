"""BM25 keyword search over the chunks, and fusion with vector search.

Vector search matches meaning, so it can miss a query whose important part is
a rare exact word: a nickname ("Southside"), a song title, a studio name.
BM25 scores chunks by the query words they contain, weighting rare words more
(IDF) and dampening repeats and long chunks:

  score(q, d) = sum over query terms t of
      idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
  idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

k1 sets how fast repeated occurrences stop adding score; b sets how much long
chunks are penalised. 1.5 and 0.75 are the usual defaults.

The index is built from data/chunks.jsonl and pickled next to it, keyed on the
file's size and modification time, so it is rebuilt only after a re-chunk.
"""
import json
import math
import pickle
import re
import unicodedata
from collections import Counter, defaultdict

from .config import Config

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, accents folded ("Beyoncé" -> "beyonce"), possessive
    's dropped, apostrophes removed inside words ("Frontin'" -> "frontin",
    "don't" -> "dont"). No stemming and no stopword list: IDF already gives
    common words like "the" or "album" almost no weight."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower().replace("’", "'")
    text = re.sub(r"'s\b", "", text).replace("'", "")
    return TOKEN.findall(text)


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks = chunks
        # Index the embed text: it starts with "Title > Section", so a title
        # word counts even in chunks whose body never repeats it.
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            toks = tokenize(c.get("embed_text") or c["text"])
            self.lengths.append(len(toks))
            for tok, tf in Counter(toks).items():
                self.postings[tok].append((i, tf))
        self.postings = dict(self.postings)
        n = len(chunks)
        self.avg_len = sum(self.lengths) / n if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def search(self, query: str, k: int, where: dict | None = None) -> list[dict]:
        scores: dict[int, float] = defaultdict(float)
        k1, b, avg = self.k1, self.b, self.avg_len or 1.0
        for tok in set(tokenize(query)):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf in self.postings[tok]:
                norm = k1 * (1 - b + b * self.lengths[i] / avg)
                scores[i] += idf * tf * (k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for i, s in ranked:
            c = self.chunks[i]
            if where and any(c["metadata"].get(key) != val for key, val in where.items()):
                continue
            out.append({"id": c["id"], "text": c["text"], "metadata": c["metadata"],
                        "score": s})
            if len(out) == k:
                break
        return out


def load(cfg: Config) -> BM25:
    path = cfg.chunks_path
    if not path.exists():
        raise SystemExit(f"{path} not found. Run chunk first.")
    st = path.stat()
    signature = (st.st_size, st.st_mtime_ns)
    pkl = cfg.data_dir / "bm25.pkl"
    if pkl.exists():
        with pkl.open("rb") as f:
            saved_sig, index = pickle.load(f)
        if saved_sig == signature:
            return index
    with path.open(encoding="utf-8") as f:
        index = BM25([json.loads(line) for line in f if line.strip()])
    tmp = pkl.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump((signature, index), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(pkl)
    return index


def rrf(result_lists: list[list[dict]], k: int, c: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score each chunk by sum(1 / (c + rank)) over
    the lists it appears in. It uses ranks only, so BM25 scores (unbounded)
    and cosine distances (0..2) never have to be put on one scale. c = 60 is
    the constant from the original paper (Cormack et al., 2009); it keeps one
    list's top hit from outweighing agreement between lists."""
    scores: dict[str, float] = defaultdict(float)
    first: dict[str, dict] = {}
    for hits in result_lists:
        for rank, h in enumerate(hits, 1):
            scores[h["id"]] += 1 / (c + rank)
            first.setdefault(h["id"], h)
    ranked = sorted(scores, key=lambda i: -scores[i])[:k]
    return [{**first[i], "rrf": scores[i]} for i in ranked]


def rrf_articles(result_lists: list[list[dict]], k: int, c: int = 60) -> list[dict]:
    """RRF over articles instead of chunks. Each list is reduced to its
    distinct articles in order (an article's rank is where its best chunk
    appears), and the articles are fused with 1 / (c + rank). This way an
    article that one method ranks first is not outvoted by a different
    chunk of a weaker article that both methods rank in the middle.

    Output: each article's best chunk, articles in fused order; then the
    articles' remaining chunks in the same order, until k. A chunk's position
    within its article comes from its own chunk-level RRF score."""
    article_score: dict[str, float] = defaultdict(float)
    chunk_score: dict[str, float] = defaultdict(float)
    first: dict[str, dict] = {}
    for hits in result_lists:
        seen: list[str] = []
        for rank, h in enumerate(hits, 1):
            chunk_score[h["id"]] += 1 / (c + rank)
            first.setdefault(h["id"], h)
            title = h["metadata"]["title"]
            if title not in seen:
                seen.append(title)
                article_score[title] += 1 / (c + len(seen))
    by_article: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(chunk_score, key=lambda i: -chunk_score[i]):
        by_article[first[cid]["metadata"]["title"]].append(cid)
    order = sorted(article_score, key=lambda t: -article_score[t])
    out, depth = [], 0
    while len(out) < k:
        layer = [by_article[t][depth] for t in order if depth < len(by_article[t])]
        if not layer:
            break
        out.extend(layer)
        depth += 1
    return [{**first[i], "rrf": article_score[first[i]["metadata"]["title"]]}
            for i in out[:k]]
