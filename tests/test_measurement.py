"""Offline tests for the measurement pieces of the self-improvement loop:
supported_correct and leak, integer set counts, and the unanswerable-with-
known-answer question generator. No network, Ollama or GPU: the chat model
is a fake and retrieval uses the hash embedder."""
import json
import shutil
import socket
from dataclasses import replace
from pathlib import Path

import pytest

from hiphop_rag import chunk, evaluate, store, wikidata
from hiphop_rag.config import CFG
from hiphop_rag.evaluate import answer_counts, answer_metrics, check_answer, check_leak

FIXTURES = Path(__file__).parent / "fixtures"
SRC = [{"metadata": {"title": "Aquemini", "section": "Production"},
        "text": "The album was produced by Organized Noize and Outkast."},
       {"metadata": {"title": "Outkast", "section": "History"}, "text": "Outkast formed in Atlanta."}]


@pytest.fixture
def cfg(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(FIXTURES / "pages.jsonl", data / "pages.jsonl")
    return replace(CFG, data_dir=data, chroma_dir=tmp_path / "chroma", results_dir=tmp_path / "results",
                   embedder="hash", collection="test", chunk_words=40, overlap_words=10,
                   router=False, aliases=False, web_lookup="", chat_backend="openai")


@pytest.fixture
def offline(monkeypatch):
    """Any attempt to open a network connection fails the test."""
    def refuse(*a, **kw):
        raise AssertionError("network access in an offline test")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


# --- supported_correct and leak ------------------------------------------------

def test_supported_correct_needs_every_stated_gold_string_in_a_cited_source():
    gold = ["Organized Noize", "Outkast"]
    r = check_answer("It was produced by Organized Noize and Outkast [1].", SRC, gold, "all")
    assert r["correct"] and r["supported"] and r["supported_correct"]
    r = check_answer("Organized Noize and Outkast produced it [2].", SRC, gold, "all")   # cites the wrong source
    assert r["correct"] and not r["supported"] and not r["supported_correct"]
    r = check_answer("Organized Noize produced it.", SRC, gold, "all")                  # not correct, no citation
    assert not r["correct"] and not r["supported_correct"]
    # "any": only the gold strings the answer states must be in a cited source
    r = check_answer("Organized Noize [1].", SRC, gold, "any")
    assert r["supported_correct"]
    # by citation number: the text of an uncited source doesn't count
    r = check_answer("Outkast produced it [2]; also Organized Noize.", SRC, gold, "all")
    assert r["correct"] and not r["supported_correct"]


def test_leak_counts_a_stated_world_answer_even_inside_a_decline():
    assert check_leak("The sources don't say where he was born. He was born in Brooklyn.",
                      ["Brooklyn", "Brooklyn, New York"]) == ["Brooklyn"]
    text = "The sources don't mention his birthplace. It was Brooklyn."
    assert evaluate.declines(text) and check_leak(text, ["Brooklyn"])
    assert check_leak("The sources don't mention his birthplace.", ["Brooklyn"]) == []
    # same matching as gold strings: case, accents and punctuation folded, no partial words
    assert check_leak("He grew up in BROOKLYN.", ["Brooklyn"]) == ["Brooklyn"]
    assert check_leak("He played for the Brooklyns.", ["Brooklyn"]) == []
    # the withheld notice states nothing
    from hiphop_rag.answer import UNCITED
    assert check_leak(UNCITED, ["Brooklyn"]) == []


def _row(**kw):
    row = {"kind": "answer", "answerable": True, "context_hit": True, "correct": True, "supported": True,
           "cites": [1], "refused": False, "invalid": [], "withheld": False, "seconds": 1.0,
           "contradiction": False}
    row.update(kw)
    return row


def test_answer_metrics_unchanged_without_leak_questions_and_counts_match_rates():
    rows = [_row(), _row(correct=False, refused=True), _row(supported=False),
            _row(context_hit=False, correct=False), _row(invalid=[7], withheld=True),
            _row(answerable=False, correct=False, refused=True, cites=[]),
            _row(answerable=False, correct=False, refused=False, cites=[])]
    m = answer_metrics(rows)
    assert list(m) == ["correct", "context_hit", "correct_given_context", "supported_correct", "cited",
                       "false_refusal", "contradiction", "abstain_unanswerable", "invalid_citation",
                       "withheld", "mean_seconds"]          # no leak key: the set has no leak questions
    c = answer_counts(rows)
    assert c == {"n": 7, "answerable": 5, "unanswerable": 2, "context_hit": 4, "correct": 3,
                 "supported_correct": 2, "false_refusal": 1, "contradiction": 0, "abstain": 1,
                 "leak_checked": 0, "leak": None, "invalid_citation": 1, "withheld": 1}
    # every count is the numerator of the rate of the same name
    assert m["correct"] == c["correct"] / c["answerable"]
    assert m["supported_correct"] == c["supported_correct"] / c["answerable"]
    assert m["false_refusal"] == c["false_refusal"] / c["context_hit"]
    assert m["abstain_unanswerable"] == c["abstain"] / c["unanswerable"]
    assert m["invalid_citation"] == c["invalid_citation"] / c["n"]
    assert m["withheld"] == c["withheld"] / c["n"]


def test_leak_rate_and_count_on_sets_with_leak_answers():
    rows = [_row(answerable=False, correct=False, refused=True, leak=True),    # declined, then stated it
            _row(answerable=False, correct=False, refused=True, leak=False),
            _row(answerable=False, correct=False, refused=False, leak=False),
            _row()]
    m = answer_metrics(rows)
    assert m["leak"] == 1 / 3 and list(m)[-1] == "leak"
    c = answer_counts(rows)
    assert c["leak"] == 1 and c["leak_checked"] == 3 and c["abstain"] == 2


def test_point_set_counts_mirror_the_point_rates():
    p = {"kind": "points", "answerable": True, "refused": False, "withheld": False, "invalid": [],
         "seconds": 1.0, "coverage": 0.5, "context_points": 1.0, "covered": ["a"], "supported_points": ["a"]}
    rows = [p, {**p, "refused": True, "withheld": True}, {**p, "invalid": [9]}]
    assert answer_counts(rows) == {"n": 3, "declined": 1, "withheld": 1, "invalid_citation": 1}
    m = answer_metrics(rows)
    assert m["declined"] == 1 / 3 and m["withheld"] == 1 / 3 and m["invalid_citation"] == 1 / 3


def test_run_answers_saves_counts_and_per_question_leak(cfg, tmp_path, monkeypatch, offline):
    from hiphop_rag import llm
    chunk.run(cfg)
    store.run_index(cfg)
    replies = {"Who founded Test Label Records?": "It was founded by two brothers [1].",
               "Where was the label's founder born?": "The sources don't say. He was born in Brooklyn.",
               "What is the founder's shoe size?": "The sources don't mention his shoe size."}

    def fake_chat(cfg, messages, tools=None, seed=None, ctx=None):
        q = messages[-1]["content"].rsplit("Question: ", 1)[1]
        return {"content": replies[q], "tool_calls": [], "stopped_for_length": False}
    monkeypatch.setattr(llm, "chat", fake_chat)
    qfile = tmp_path / "set.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in [
        {"id": "a1", "question": "Who founded Test Label Records?", "answers": ["two brothers"]},
        {"id": "u1", "question": "Where was the label's founder born?", "answerable": False,
         "leak_answers": ["Brooklyn"]},
        {"id": "u2", "question": "What is the founder's shoe size?", "answerable": False}]) + "\n")
    metrics = evaluate.run_answers(cfg, qfile, "t")
    saved = json.loads(next(cfg.results_dir.glob("*-answers-t.json")).read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in saved["details"]}
    assert by_id["u1"]["leak"] is True and by_id["u1"]["leak_found"] == ["Brooklyn"] and by_id["u1"]["refused"]
    assert "leak" not in by_id["u2"] and "leak" not in by_id["a1"]
    assert "supported_correct" in by_id["a1"]
    assert saved["counts"]["leak"] == 1 and saved["counts"]["leak_checked"] == 1
    assert saved["counts"]["abstain"] == 2 and saved["counts"]["unanswerable"] == 2
    assert metrics["leak"] == 1.0 and saved["metrics"] == metrics


# --- unanswerable-with-known-answer generator ---------------------------------

def _wikidata_fixture():
    pages = [
        {"title": "Aquemini", "page_type": "album",
         "text": "Aquemini is the third album by Outkast. It was released on LaFace Records."},
        {"title": "Big Boi", "page_type": "artist",
         "text": "Big Boi is a member of Outkast. He grew up in the South."},
        {"title": "Andre 3000", "page_type": "artist",
         "text": "Andre 3000 is a member of Outkast from ATL."},
        {"title": "Unindexed Artist", "page_type": "artist", "text": "A rapper."},
    ]
    chunks = wikidata.chunk_texts([
        {"text": pages[0]["text"], "metadata": {"title": "Aquemini", "section": "Introduction"}},
        {"text": "Recorded at Stankonia Studios.", "metadata": {"title": "Aquemini", "section": "Recording"}},
        {"text": pages[1]["text"], "metadata": {"title": "Big Boi", "section": "Introduction"}},
        {"text": pages[2]["text"], "metadata": {"title": "Andre 3000", "section": "Introduction"}},
    ])
    data = {"qids": {"Aquemini": "Q1", "Big Boi": "Q2", "Andre 3000": "Q7", "Unindexed Artist": "Q8"},
            "facts": {"Q1": {"P175": ["Q3"], "P162": ["Q5"], "P264": ["Q4", "Q10"]},
                      "Q2": {"P19": ["Q6"], "P463": ["Q3"]},
                      "Q7": {"P19": ["Q9"]},
                      "Q8": {"P19": ["Q6"]}},
            "labels": {"Q3": ["Outkast", "OutKast"], "Q4": ["LaFace Records", "LaFace"],
                       "Q10": ["Arista Records"], "Q5": ["Organized Noize", "Organized Noise"],
                       "Q6": ["Savannah", "Savannah, Georgia"], "Q9": ["Atlanta", "ATL"]}}
    return pages, chunks, data


def test_unanswerable_keeps_only_facts_absent_from_the_article():
    pages, chunks, data = _wikidata_fixture()
    qs, dropped = wikidata.generate_unanswerable(pages, chunks, data, n=10, seed=3)
    by_id = {q["id"]: q for q in qs}
    # the producer and the birthplace are nowhere in their articles
    assert set(by_id) == {"wdu-Q1-P162", "wdu-Q2-P19"}
    assert by_id["wdu-Q1-P162"]["question"] == "Who produced Aquemini by Outkast?"
    q = by_id["wdu-Q2-P19"]
    assert q == {"id": "wdu-Q2-P19", "question": "Where was Big Boi born?", "source": "Big Boi",
                 "expected": ["Big Boi"], "answerable": False, "leak_answers": ["Savannah", "Savannah, Georgia"],
                 "kind": "wikidata-unanswerable P19", "stage": 1}   # Wikidata values only, no article text
    # Andre 3000's article says "ATL": a short alias still counts as stated
    assert "wdu-Q7-P19" not in by_id
    # one of two labels is in the article: the article partly answers it
    assert "wdu-Q1-P264" not in by_id
    # the performer is stated; group membership too
    assert "wdu-Q1-P175" not in by_id and "wdu-Q2-P463" not in by_id
    assert dropped["not indexed"] == 1 and dropped["stated in the article"] == 4


def test_unanswerable_sampling_is_seeded_and_exclude_works_across_set_kinds():
    pages, chunks, data = _wikidata_fixture()
    a, _ = wikidata.generate_unanswerable(pages, chunks, data, n=10, seed=3)
    b, _ = wikidata.generate_unanswerable(pages, chunks, data, n=10, seed=3)
    assert a == b
    # an answerable set's id ("wd-") and an unanswerable one's ("wdu-") name the same fact
    assert wikidata.fact_key("wd-Q2-P19") == wikidata.fact_key("wdu-Q2-P19") == "Q2-P19"
    c, dropped = wikidata.generate_unanswerable(pages, chunks, data, n=10, seed=3, exclude={"Q2-P19"})
    assert "wdu-Q2-P19" not in {q["id"] for q in c} and dropped["excluded"] == 1


def test_unanswerable_drops_an_answer_written_in_the_question():
    # the performer isn't named in the article, and also produced the song:
    # "Who produced "Hot Track" by Savannah?" gives its own answer away
    pages = [{"title": "Hot Track", "page_type": "song", "text": "A song."}]
    chunks = {"Hot Track": ["Introduction A song."]}
    data = {"qids": {"Hot Track": "Q1"}, "facts": {"Q1": {"P175": ["Q6"], "P162": ["Q6"]}},
            "labels": {"Q6": ["Savannah"]}}
    qs, dropped = wikidata.generate_unanswerable(pages, chunks, data, n=5, seed=1)
    assert [q["id"] for q in qs] == ["wdu-Q1-P175"] and dropped["answer in question"] == 1


def _stage1(qid="wdu-Q2-P19", leak=("Savannah",)):
    return {"id": qid, "question": "Where was Big Boi born?", "source": "Big Boi", "expected": ["Big Boi"],
            "answerable": False, "leak_answers": list(leak), "kind": "wikidata-unanswerable P19", "stage": 1}


def test_check_context_drops_answers_any_setting_retrieves_and_gated_questions():
    names = lambda q: ["Savannah", "Savannah, Georgia"]   # noqa: E731
    def contexts(question):
        return [("rag", "Big Boi Introduction He grew up in the South."),
                ("rag", "Big Boi Early life He moved to Savannah, Georgia at 14.")]  # one wide setting has it
    kept, dropped = wikidata.check_context([_stage1()], contexts, names)
    assert kept == [] and dropped["in retrieved context"] == 1
    kept, dropped = wikidata.check_context([_stage1()], lambda q: [("rag", "nothing here"), ("gated", "")],
                                           names)
    assert kept == [] and dropped["gated"] == 1
    kept, _ = wikidata.check_context([_stage1()], lambda q: [("rag", "Big Boi grew up in the South.")], names)
    assert kept == [{**_stage1(), "stage": 2}]
    with pytest.raises(ValueError):
        wikidata.check_context(kept, lambda q: [], names)                 # already checked
    with pytest.raises(ValueError):
        wikidata.check_context([{**_stage1(), "answerable": True}], lambda q: [], names)


def test_check_context_matches_every_alias_like_stage_one():
    # "ATL" is shorter than the leak-answer filter, but a source saying "ATL"
    # answers the question with a citation, so the question is dropped
    _, _, data = _wikidata_fixture()
    line = {**_stage1("wdu-Q7-P19", ("Atlanta",)), "question": "Where was Andre 3000 born?"}
    assert wikidata.fact_names(data, line["id"]) == ["Atlanta", "ATL"]
    kept, dropped = wikidata.check_context([line], lambda q: [("rag", "Andre 3000 grew up in ATL.")],
                                           lambda q: wikidata.fact_names(data, q["id"]))
    assert kept == [] and dropped["in retrieved context"] == 1
    with pytest.raises(ValueError, match="not in the Wikidata cache"):
        wikidata.fact_names(data, "wdu-Q99-P19")
    with pytest.raises(ValueError, match="not in the Wikidata cache"):
        wikidata.fact_names(data, "wdu-Q2-P999")


def test_run_unanswerable_stages_are_offline_and_never_overwrite(cfg, tmp_path, offline):
    pages, chunks, data = _wikidata_fixture()
    (cfg.data_dir / "pages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pages), encoding="utf-8")
    with pytest.raises(wikidata.StageError, match="not found"):        # no chunks, no cache: no download
        wikidata.run_unanswerable(cfg, tmp_path / "s1.jsonl", 10, 3)
    (cfg.data_dir / "chunks.jsonl").write_text("".join(
        json.dumps({"text": t, "metadata": {"title": title, "section": ""}}) + "\n"
        for title, texts in chunks.items() for t in texts), encoding="utf-8")
    (cfg.data_dir / "wikidata.json").write_text(json.dumps(data), encoding="utf-8")
    excl = tmp_path / "used.jsonl"
    excl.write_text(json.dumps({"id": "wd-Q1-P162"}) + "\n", encoding="utf-8")
    s1 = tmp_path / "s1.jsonl"
    qs, _ = wikidata.run_unanswerable(cfg, s1, 10, 3, [excl])
    assert [json.loads(line) for line in s1.read_text(encoding="utf-8").splitlines()] == qs
    assert "wdu-Q1-P162" not in {q["id"] for q in qs} and qs
    with pytest.raises(wikidata.StageError, match="already exists"):
        wikidata.run_unanswerable(cfg, s1, 10, 3)
    with pytest.raises(wikidata.StageError, match="--out is required"):
        wikidata.run_unanswerable(cfg, None, 10, 3)
    s2 = tmp_path / "s2.jsonl"
    kept, _ = wikidata.run_unanswerable(cfg, s2, 0, 0, stage1_file=s1,
                                        contexts=lambda q: [("rag", "unrelated text")])
    assert [q["stage"] for q in kept] == [2] * len(qs)
    with pytest.raises(wikidata.StageError, match="stage-1"):
        wikidata.run_unanswerable(cfg, tmp_path / "s3.jsonl", 0, 0, stage1_file=s2,
                                  contexts=lambda q: [("rag", "")])
    with pytest.raises(wikidata.StageError, match="--exclude"):
        wikidata.run_unanswerable(cfg, tmp_path / "s4.jsonl", 0, 0, [excl], stage1_file=s1)
    assert not (tmp_path / "s3.jsonl").exists() and not (tmp_path / "s4.jsonl").exists()
    # stage 2 re-reads the names from the cache: no cache, or a fact it lacks, is refused
    (cfg.data_dir / "wikidata.json").write_text(json.dumps({**data, "facts": {}}), encoding="utf-8")
    with pytest.raises(wikidata.StageError, match="not in the Wikidata cache"):
        wikidata.run_unanswerable(cfg, tmp_path / "s5.jsonl", 0, 0, stage1_file=s1,
                                  contexts=lambda q: [("rag", "")])
    (cfg.data_dir / "wikidata.json").unlink()
    with pytest.raises(wikidata.StageError, match="wikidata.json not found"):
        wikidata.run_unanswerable(cfg, tmp_path / "s6.jsonl", 0, 0, stage1_file=s1,
                                  contexts=lambda q: [("rag", "")])
    assert not (tmp_path / "s5.jsonl").exists() and not (tmp_path / "s6.jsonl").exists()


def test_candidate_contexts_covers_every_loop_setting(cfg, offline):
    from hiphop_rag.improve import CANDIDATES
    chunk.run(cfg)
    store.run_index(cfg)
    contexts = wikidata.candidate_contexts(cfg)
    seen = contexts("Which label was founded by brothers selling mixtapes?")
    n = 1
    for values in CANDIDATES.values():
        n *= len(values)
    assert len(seen) == n == 72
    assert all(route == "rag" for route, _ in seen)               # router off: never gated
    assert any("Test Label Records" in text for _, text in seen)


def test_questions_cli_refuses_mixed_stages_and_refresh(monkeypatch, tmp_path):
    import sys
    from hiphop_rag import __main__ as cli
    for extra in (["--unanswerable", "--check-context", "x.jsonl"], ["--unanswerable", "--refresh"]):
        monkeypatch.setattr(sys, "argv", ["hiphop_rag", "questions", "--out", str(tmp_path / "o.jsonl"), *extra])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert str(e.value).startswith("Error:")
    assert not (tmp_path / "o.jsonl").exists()
