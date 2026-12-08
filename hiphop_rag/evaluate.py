"""Retrieval evaluation: does the right article come back, and how high?

Each line of the questions file:
  {"id": "q01", "question": "...", "expected": ["Exact Wikipedia Title", ...]}

A question counts as a hit at k if any chunk from any expected article is in
the top k results. MRR (mean reciprocal rank) rewards putting it near the top:
rank 1 scores 1.0, rank 2 scores 0.5, not found scores 0.

Two views of the same ranked list:
  chunk    rank of the first expected chunk among the top 10 chunks (what the
           model sees: several chunks from one article each take a slot)
  article  rank among distinct articles, after dropping repeat chunks from an
           article already seen (whether the right article is found at all)
Both stop at rank 10, so MRR counts nothing below it.

This measures retrieval only, not answer quality. Retrieval is where most RAG
failures start, and it can be measured without judging free text.
"""
import json
import time
from pathlib import Path

from .config import Config
from .retrieve import Retriever

KS = (1, 3, 5, 10)
# Chunks fetched per question: enough to fill 10 distinct articles in practice
ARTICLE_POOL = 50


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith("//")]


def first_hit_rank(hit_titles: list[str], expected: set[str]) -> int | None:
    for rank, title in enumerate(hit_titles, 1):
        if title in expected:
            return rank
    return None


def score(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


def run(cfg: Config, questions_path: Path, label: str = "") -> dict:
    questions = load_questions(questions_path)
    retriever = Retriever(cfg)

    # Catch typos in expected titles before they show up as fake misses
    indexed = retriever.titles()
    for q in questions:
        missing = [t for t in q["expected"] if t not in indexed]
        if missing:
            print(f"WARNING {q['id']}: not in index: {missing}")

    depth = max(KS)
    ranks, article_ranks, details = [], [], []
    for q in questions:
        hits = retriever.search(q["question"], ARTICLE_POOL)
        titles = [h["metadata"]["title"] for h in hits]
        articles = list(dict.fromkeys(titles))
        rank = first_hit_rank(titles[:depth], set(q["expected"]))
        arank = first_hit_rank(articles[:depth], set(q["expected"]))
        ranks.append(rank)
        article_ranks.append(arank)
        details.append({"id": q["id"], "question": q["question"],
                        "searched": retriever.rewrite(q["question"]),
                        "expected": q["expected"], "rank": rank,
                        "article_rank": arank, "top5": articles[:5]})

    metrics = score(ranks)
    metrics.update({f"article_{k}": v for k, v in score(article_ranks).items()})
    print(f"\n{len(questions)} questions, retriever {retriever.mode}, "
          f"embedder {cfg.embedder}:{cfg.embed_model}, "
          f"chunk {cfg.chunk_words}/{cfg.overlap_words}")
    for view in ("chunk", "article"):
        keys = [k for k in metrics if k.startswith("article_") == (view == "article")]
        print(f"  {view:8}" + "  ".join(f"{k.removeprefix('article_')}={metrics[k]:.2f}"
                                        for k in keys))

    misses = [d for d in details if d["rank"] is None or d["rank"] > 5]
    if misses:
        print(f"\nMissed or ranked below 5 ({len(misses)}):")
        for d in misses:
            print(f"  {d['id']} (rank {d['rank']}, article rank {d['article_rank']}) {d['question']}")
            print(f"     expected {d['expected']}")
            print(f"     got      {d['top5']}")

    results_dir = cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = results_dir / f"{stamp}{'-' + label if label else ''}.json"
    out_path.write_text(json.dumps({"label": label, "config": cfg.snapshot(),
                                    "questions_file": str(questions_path),
                                    "metrics": metrics, "details": details},
                                   indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return metrics


def run_context(cfg: Config, questions_path: Path, label: str = "") -> dict:
    """Does the answer reach the model? For each question, gather the sources
    the model would see (top_k chunks, or database facts when the router
    sends it there) and check that the answer strings appear in them.

    Question lines: {"id", "question", "answers": [...], "match": "all"|"any",
    "route": expected route}. Strings are compared after the BM25 tokenizer
    (lowercase, accents folded), so "André 3000" matches "Andre 3000"."""
    from .aliases import norm
    from .answer import gather
    questions = load_questions(questions_path)
    retriever = Retriever(cfg)
    router = None
    if cfg.router:
        from .router import Router
        router = Router(cfg)
    hits, routes_ok, details = 0, 0, []
    for q in questions:
        route, sources = gather(cfg, q["question"], cfg.top_k, retriever, router)
        context = " " + norm(" ".join(f"{s['metadata']['title']} {s['text']}" for s in sources)) + " "
        found = [a for a in q["answers"] if f" {norm(a)} " in context]
        ok = bool(found) if q.get("match") == "any" else len(found) == len(q["answers"])
        hits += ok
        routes_ok += route == q.get("route", "rag")
        details.append({"id": q["id"], "question": q["question"], "route": route,
                        "hit": ok, "found": found, "answers": q["answers"],
                        "sources": [f"{s['metadata']['title']} > {s['metadata']['section']}" for s in sources]})
    n = len(questions) or 1
    metrics = {"context_hit": hits / n, "route_accuracy": routes_ok / n}
    print(f"\n{len(questions)} questions, router {'on' if cfg.router else 'off'}, k={cfg.top_k}, "
          f"retriever {retriever.mode}")
    print("  " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()))
    for d in details:
        if not d["hit"]:
            print(f"  miss {d['id']} [{d['route']}] {d['question']}  found {d['found']} of {d['answers']}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = cfg.results_dir / f"{stamp}-context{'-' + label if label else ''}.json"
    out.write_text(json.dumps({"label": label, "config": cfg.snapshot(), "questions_file": str(questions_path),
                               "metrics": metrics, "details": details}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return metrics
