"""Retrieval evaluation: does the right article come back, and how high?

Each line of the questions file:
  {"id": "q01", "question": "...", "expected": ["Exact Wikipedia Title", ...]}

A question counts as a hit at k if any chunk from any expected article is in
the top k results. MRR (mean reciprocal rank) rewards putting it near the top:
rank 1 scores 1.0, rank 2 scores 0.5, not found scores 0.

This measures retrieval only, not answer quality. Retrieval is where most RAG
failures start, and it can be measured without judging free text.
"""
import json
import time
from pathlib import Path

from .config import Config
from .embed import get_embedder
from .store import Store

KS = (1, 3, 5, 10)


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
    embedder = get_embedder(cfg)
    store = Store(cfg, embedder.name)

    # Catch typos in expected titles before they show up as fake misses
    indexed = store.titles()
    for q in questions:
        missing = [t for t in q["expected"] if t not in indexed]
        if missing:
            print(f"WARNING {q['id']}: not in index: {missing}")

    depth = max(KS)
    ranks, details = [], []
    for q in questions:
        hits = store.search(embedder.embed_query(q["question"]), depth)
        titles = [h["metadata"]["title"] for h in hits]
        rank = first_hit_rank(titles, set(q["expected"]))
        ranks.append(rank)
        details.append({"id": q["id"], "question": q["question"],
                        "expected": q["expected"], "rank": rank,
                        "top5": list(dict.fromkeys(titles))[:5]})

    metrics = score(ranks)
    print(f"\n{len(questions)} questions, embedder {embedder.name}, "
          f"chunk {cfg.chunk_words}/{cfg.overlap_words}")
    print("  " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()))

    misses = [d for d in details if d["rank"] is None or d["rank"] > 5]
    if misses:
        print(f"\nMissed or ranked below 5 ({len(misses)}):")
        for d in misses:
            print(f"  {d['id']} (rank {d['rank']}) {d['question']}")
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
