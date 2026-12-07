"""Offline tests: chunking, indexing, retrieval and eval with the hash embedder.
No network or Ollama needed. Run with: python -m pytest -q"""
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from hiphop_rag import chunk, evaluate, ingest, store
from hiphop_rag.answer import build_messages, retrieve
from hiphop_rag.config import CFG

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cfg(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(FIXTURES / "pages.jsonl", data / "pages.jsonl")
    return replace(CFG, data_dir=data, chroma_dir=tmp_path / "chroma",
                   results_dir=tmp_path / "results", embedder="hash",
                   collection="test", chunk_words=40, overlap_words=10)


def test_split_sections_skips_references_and_children():
    text = json.loads((FIXTURES / "pages.jsonl").read_text().splitlines()[0])["text"]
    sections = dict((" > ".join(p), body) for p, body in chunk.split_sections(text))
    assert "Recording > Studio" in sections
    assert "Legacy" in sections  # sibling after a skipped section comes back
    joined = " ".join(sections.values())
    assert "never be indexed" not in joined
    assert "Neither should" not in joined


def test_pack_respects_size_and_overlap():
    body = "\n".join(" ".join(f"w{p}_{i}" for i in range(30)) for p in range(5))
    chunks = chunk.pack(body, max_words=70, overlap=10)
    assert all(len(c.split()) <= 70 for c in chunks)
    first, second = chunks[0].split(), chunks[1].split()
    assert first[-10:] == second[:10]


def test_long_paragraph_is_split():
    body = " ".join(f"w{i}" for i in range(250))
    chunks = chunk.pack(body, max_words=100, overlap=20)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 100 for c in chunks)


def test_album_facts_and_classify():
    cats = ["1998 albums", "Outkast albums", "Albums produced by Organized Noize",
            "LaFace Records albums", "Southern hip hop albums", "Hip hop albums by American artists"]
    facts = ingest.album_facts(cats)
    assert facts["year"] == 1998
    assert facts["artists"] == ["Outkast"]
    assert facts["producers"] == ["Organized Noize"]
    assert facts["labels"] == ["LaFace Records"]
    assert ingest.classify(cats) == "album"
    assert ingest.classify(["American hip hop record producers", "Rappers from Detroit"]) == "producer"
    assert ingest.classify(["Rappers from Detroit"]) == "artist"
    assert ingest.classify(["1975 births"]) is None


def test_chunk_metadata(cfg):
    chunk.run(cfg)
    rows = [json.loads(l) for l in cfg.chunks_path.read_text().splitlines()]
    album = [r for r in rows if r["metadata"]["title"] == "Test Album One"]
    kinds = {r["metadata"]["section"]: r["metadata"]["kind"] for r in album}
    assert kinds["Personnel"] == "structured"
    assert kinds["Background"] == "prose"
    assert album[0]["metadata"]["year"] == 1999
    assert album[0]["embed_text"].startswith("Test Album One > ")
    assert all(v is not None for r in rows for v in r["metadata"].values())
    assert len({r["id"] for r in rows}) == len(rows)


def test_index_retrieve_and_eval(cfg, capsys):
    chunk.run(cfg)
    store.run_index(cfg)
    store.run_index(cfg)  # second run should skip everything already indexed
    assert "embedding 0" in capsys.readouterr().out

    hits = retrieve(cfg, "label founded by brothers selling mixtapes", k=3)
    assert hits[0]["metadata"]["title"] == "Test Label Records"

    filtered = retrieve(cfg, "production", k=5, where={"page_type": "album"})
    assert {h["metadata"]["title"] for h in filtered} == {"Test Album One"}

    msgs = build_messages("q?", hits)
    assert "[1] Test Label Records" in msgs[1]["content"]

    qfile = cfg.data_dir / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in [
        {"id": "a", "question": "drums sampled from funk records on an MPC", "expected": ["Test Album One"]},
        {"id": "b", "question": "producer borrowed sampler Detroit", "expected": ["Test Producer"]},
        {"id": "c", "question": "something", "expected": ["Not A Real Title"]},
    ]))
    metrics = evaluate.run(cfg, qfile, label="test")
    out = capsys.readouterr().out
    assert "not in index: ['Not A Real Title']" in out
    assert metrics["hit@1"] == pytest.approx(2 / 3)
    assert list(cfg.results_dir.glob("*-test.json"))


def test_embedder_mismatch_is_refused(cfg):
    chunk.run(cfg)
    store.run_index(cfg)
    with pytest.raises(SystemExit, match="was built with"):
        store.Store(cfg, "ollama:some-other-model")


def test_score():
    m = evaluate.score([1, 3, None, 12])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@10"] == 0.5
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 12) / 4)


def test_ingest_flow_with_fake_wiki(cfg, monkeypatch):
    """ingest.run end to end with the HTTP layer replaced."""
    class FakeWiki:
        def links(self, title):
            return (title, ["Album X", "Some City"]) if title.startswith("1999") else (None, [])

        def categories(self, titles):
            cats = {"Album X": ["1999 albums", "Artist Y albums"],
                    "Some City": ["Cities in Georgia"], "Seed Page": ["Whatever"]}
            redirects = {"seed page": "Seed Page"}
            resolved = [redirects.get(t, t) for t in titles]
            return {t: cats[t] for t in resolved if t in cats}, redirects

        def extract(self, title):
            return {"title": title, "url": f"https://x/{title}", "text": "Body text."}

    monkeypatch.setattr(ingest, "Wiki", FakeWiki)
    cfg.pages_path.unlink()
    cfg.seeds_path.write_text("# comment\nseed page\n")
    c = replace(cfg, first_year=1999, last_year=1999)
    ingest.run(c)
    rows = {json.loads(l)["title"]: json.loads(l) for l in c.pages_path.read_text().splitlines()}
    assert set(rows) == {"Album X", "Seed Page"}
    assert rows["Album X"]["year"] == 1999 and rows["Album X"]["artists"] == ["Artist Y"]
    assert rows["Seed Page"]["page_type"] == "other"
    ingest.run(c)  # resumable: nothing new appended
    assert len(c.pages_path.read_text().splitlines()) == 2
