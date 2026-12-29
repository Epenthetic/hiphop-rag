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
import bisect
import heapq
import json
import re
import time
from pathlib import Path

from .answer import CITE, REFUSAL
from .config import ROOT, Config
from .retrieve import Retriever

KS = (1, 3, 5, 10)
# Chunks fetched per question: enough to fill 10 distinct articles in practice
ARTICLE_POOL = 50


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith("//")]


def repo_path(path: Path) -> str:
    """The questions file as saved in a result: relative to the repo root with
    forward slashes, so no drive or home path ends up in a result or a copy of
    one. A file outside the repo is saved by its name only."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "(outside repo)/" + Path(path).name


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
                                    "questions_file": repo_path(questions_path),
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
        from .router import get_router
        router = get_router(cfg)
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
    out.write_text(json.dumps({"label": label, "config": cfg.snapshot(), "questions_file": repo_path(questions_path),
                               "metrics": metrics, "details": details}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return metrics


# End of the first sentence: . ! ? or a line break, but not after a short
# abbreviation ("Dr. Dre", "Jr.", "vs.").
SENTENCE_END = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?<!\bvs)[.!?](?=\s|$)|\n")


def first_sentence(text: str) -> str:
    m = SENTENCE_END.search(text.strip())
    return text.strip()[:m.start()] if m else text.strip()


# Decline wordings that REFUSAL (answer.py) misses: "I am unable to answer
# this question using the provided sources", "none of them mention ...",
# "there is no specific mention of ...", "it is not possible to determine
# ..." (also "impossible to say", "isn't possible to tell"; the double
# negative "not impossible to determine" is not a decline). Kept out of
# REFUSAL on purpose:
# REFUSAL also decides what the app's citation check lets through, and a
# scorer fix shouldn't change the app.
DECLINE = re.compile(
    r"\b(?:am|is|are|was|were|I['’]m)\s+(?:unable|not able)\s+to\s+(?:answer|determine|find|say|identify)\b"
    r"|\bnone of (?:them|these|those|the(?: provided| given| retrieved)? (?:sources|passages|texts|documents|excerpts))"
    r"\s+(?:\w+ly\s+)?(?:mentions?|says?|states?|contains?|includes?|provides?|specif(?:y|ies)|indicates?"
    r"|gives?|lists?|names?|answers?)\b"
    r"|\bno (?:specific|explicit|direct|clear|further|such|relevant) (?:mention|information|details?|data"
    r"|indication|reference)\b"
    r"|(?:\bnot\s+|n['’]t\s+|(?<!\bnot\s)(?<!n['’]t\s)\bim)possible\s+to\s+(?:\w+ly\s+)?(?:determine|answer"
    r"|say|tell|identify|know|confirm|establish)\b",
    re.I)

# An opening sentence that states a universal negative about the world ("None
# of the Outkast albums won ...", "No album ...", "Neither ...", "There was
# no ..."), as opposed to a statement about the sources. "No, ..." (a
# correction) doesn't count. An optional lead-in ending in a comma or a colon
# ("Based on the sources, " or "Based on the sources: ") is skipped. The
# comma form is tried first, so an opener it matched before still matches
# the same way.
DENIAL = re.compile(
    r"^\W*(?:(?:based on|according to|from|in)\b(?:[^,]{0,80},|[^,:]{0,80}:)\s*)?"
    r"(?:none of\b|neither\b|nobody\b|no one\b|no\s+[a-z]"
    r"|there (?:is|was|are|were|has been|have been) no\b)",
    re.I)

# Where the denial's own clause ends inside the opening sentence: a semicolon,
# a colon, an em dash, a double hyphen, or a spaced en dash or hyphen (an
# unspaced one is a range or a compound, "1997–2009", "Jay-Z"). "No Outkast
# album won; Speakerboxxx/The Love Below won it" is one sentence but two
# clauses, and the second one contradicts the first. Every alternative has a
# fixed width, so the search stays linear on long whitespace runs.
CLAUSE_END = re.compile(r"[;:—]|--|\s[–-]\s")

# A comma ends the denial's clause where a new clause starts after it. Its
# segment is the text up to the next comma. After optional and/but/yet/so and
# punctuation such as quotes or "*", the comma ends the clause when one of
# these follows:
#   - a contrast word: "None of the albums won, but Stankonia did";
#   - a gold string (a comma splice): "No Outkast album won the award,
#     Stankonia won it". This holds even inside a list;
#   - a lowercase word that doesn't attach the segment to the denial, with a
#     gold string later in the segment: "..., the winner was Stankonia",
#     "..., it was Stankonia", "..., not even Stankonia". Attaching words are
#     ATTACH (subordinators, relative words, prepositions, exception words) and
#     participles ending in -ing or -ed ("..., when X won", "..., including X",
#     "..., released by X"). A capitalised word is a name or a title word, not
#     the start of a clause.
# After an exception word in the denial ("No one besides DJ Premier, Pete
# Rock and Large Professor ..."), the names that follow are the exception,
# not a new claim. There a comma ends the clause only before a contrast word,
# or before a gold string that is followed by a word other than a list joiner
# (and, or, nor, "&", a comma, the end), with no "and" or "or" right after the
# comma: "No one besides Dre produced it, Premier won" ends it, "..., Pete Rock
# and Large Professor ..." and "..., and Large Professor ..." don't. An
# exception word counts only in lowercase and outside a gold string: the
# "Only" in the title "Only Built 4 Cuban Linx" is not one.
COMMA = re.compile(r",\s*")
COMMA_CONTRAST = re.compile(r"(?:but|yet|however|though|although|instead|rather(?!\s+than))\b", re.I)
COMMA_CONJ = re.compile(r"(?:and|but|yet|so)\s+", re.I)
# The punctuation and spaces after a comma, up to the next comma (", ' X"):
# that comma is a candidate of its own, so the runs never overlap and the
# pass stays linear.
NON_WORD = re.compile(r"[^\w,]*")
EXCEPTION = re.compile(r"\b(?:except|excepting|excluding|besides|other\s+than|apart\s+from|aside\s+from"
                       r"|save\s+for|but|only)\b", re.I)
# Lowercase words that attach a comma's segment to the denial instead of
# starting a new clause. Closed word classes only; participles are checked
# by their ending.
ATTACH = re.compile(
    r"(?:when|whenever|while|whilst|where|wherever|whereas|as|since|because|after|before|until|till"
    r"|unless|if|once|whether|which|who|whom|whose"
    r"|about|above|across|against|along|amid|among|around|at|behind|below|beneath|beside|between"
    r"|beyond|by|despite|down|during|for|from|in|inside|into|like|near|of|off|on|onto|out|outside"
    r"|over|past|per|than|through|throughout|to|toward|towards|under|unlike|up|upon|via|with"
    r"|within|without"
    r"|except|excepting|excluding|besides|other\s+than|apart\s+from|aside\s+from|save\s+for|only"
    r"|rather\s+than)\b")
WORD = re.compile(r"\w+")
# What may follow a list item inside an exception: a comma, "&", a clause
# mark, the end, or and/or/nor.
LIST_NEXT = re.compile(r"[^\w,&;:—–-]*(?:[,&;:—–-]|$|(?:and|or|nor)\b)", re.I)
# Words that put the next item inside the set a denial covers: "None of the
# albums, including Stankonia, won" denies that Stankonia won. Lowercase
# only; "like" and "such as" also compare ("no album like Stankonia") and are
# left out.
INCLUSION = re.compile(r"\b(?:including|even|let\s+alone)\b")

# A run of word characters as written (accents and apostrophes kept), so a
# gold string's tokens can be mapped back to positions in the raw text.
RAW_WORD = re.compile(r"[\w'’]+")


def gold_spans(answers: list[str], text: str) -> list[tuple[int, int]]:
    """Where each gold string occurs in the raw text, as (start, end) character
    spans, matched the way gold_found() matches (norm() tokens, optional
    leading "The")."""
    from .aliases import norm
    normed: dict[str, list[str]] = {}   # norm() once per distinct word
    toks = []
    for w in RAW_WORD.finditer(text):
        word = w.group()
        if word not in normed:
            normed[word] = norm(word).split()
        toks += [(t, w.start(), w.end()) for t in normed[word]]
    words = [t for t, _, _ in toks]
    spans = []
    for a in answers:
        gold = norm(a).split()
        for g in [gold] + ([gold[1:]] if len(gold) > 2 and gold[0] == "the" else []):
            if not g:
                continue
            for i in range(len(words) - len(g) + 1):
                if words[i:i + len(g)] == g:
                    spans.append((toks[i][1], toks[i + len(g) - 1][2]))
    return spans


def first_exception(text: str, pos: int, spans: list[tuple[int, int]]) -> int | None:
    """Start of the first exception word (EXCEPTION) at or after pos that is
    written in lowercase and lies outside every gold span (sorted), or None.
    A capitalised "Only" or "But" mid-sentence is a title or name word
    ("Only Built 4 Cuban Linx"), not an exception. One forward pass."""
    j, covered_to = 0, -1
    for e in EXCEPTION.finditer(text, pos):
        while j < len(spans) and spans[j][0] <= e.start():
            covered_to = max(covered_to, spans[j][1])
            j += 1
        if e.group()[0].islower() and covered_to <= e.start():
            return e.start()
    return None


def denies_gold(clause: str, answers: list[str]) -> bool:
    """The denial clause puts a gold string inside the set it denies: an
    inclusion word (INCLUSION) right before it, after optional punctuation,
    and no exception word before that ("None of the albums, including
    Stankonia, won"; "No album won, not even Stankonia"). "No one besides
    the RZA's crew, including Method Man, produced it" names Method Man in
    the exception, so it doesn't count."""
    m = DENIAL.match(clause)
    if not m or not answers:
        return False
    spans = sorted(gold_spans(answers, clause))
    if not spans:
        return False
    starts = [s for s, _ in spans]
    exc = first_exception(clause, m.end(), spans)
    for inc in INCLUSION.finditer(clause, m.end(), len(clause) if exc is None else exc):
        run = NON_WORD.match(clause, inc.end())
        i = bisect.bisect_left(starts, run.start())
        if i < len(starts) and starts[i] <= run.end():
            return True
    return False


def denial_clause(opener: str, answers: list[str] = ()) -> str:
    """The opener's denial clause: the opener cut at the first clause boundary
    after the denial words (DENIAL's match). Searching only after the match
    keeps a lead-in intact, so the cut can only shorten the opener. A boundary
    inside a gold string ("The Blueprint 2: The Gift & The Curse") is the
    title's own punctuation, not a clause break, and is skipped. Boundaries
    are CLAUSE_END marks and the commas that start a new clause (see COMMA);
    each kind is found in one forward pass and the two are merged in text
    order."""
    m = DENIAL.match(opener)
    if not m:
        return opener
    spans = None            # gold spans, found only once there is a break to check
    starts: list[int] = []  # their start positions, sorted

    def load_spans():
        nonlocal spans, starts
        if spans is None:
            spans = sorted(gold_spans(answers, opener)) if answers else []
            starts = [s for s, _ in spans]

    def clause_ends():
        for end in CLAUSE_END.finditer(opener, m.end()):
            yield end.start(), end.end()

    def new_clause_word(pos: int) -> bool:
        # a lowercase word that doesn't attach its segment to the denial
        if pos >= len(opener) or not opener[pos].islower() or ATTACH.match(opener, pos):
            return False
        word = WORD.match(opener, pos)
        return not (word and word.group().endswith(("ing", "ed")))

    def breaks_at(c: re.Match, seg_end: int, in_exception: bool) -> bool:
        after = c.end()
        if COMMA_CONTRAST.match(opener, after):
            return True
        conj = COMMA_CONJ.match(opener, after)
        run = NON_WORD.match(opener, conj.end() if conj else after)
        # a gold span may start inside the punctuation run (RAW_WORD keeps a
        # leading quote: 'Stankonia') or right after it
        i = bisect.bisect_left(starts, run.start())
        if i < len(starts) and starts[i] <= run.end():
            if not in_exception:
                return True
            # inside an exception the gold is a list item unless a word other
            # than a joiner follows it (the longest span starting there)
            end = spans[bisect.bisect_right(starts, starts[i]) - 1][1]
            return not conj and not LIST_NEXT.match(opener, end)
        # a gold string later in the segment, after a word that starts a clause
        return (not in_exception and i < len(starts) and starts[i] < seg_end
                and new_clause_word(run.end()))

    def comma_breaks():
        commas = COMMA.finditer(opener, m.end())
        c = next(commas, None)
        if c:
            load_spans()
            exc = first_exception(opener, m.end(), spans)
        while c:
            nxt = next(commas, None)
            if breaks_at(c, nxt.start() if nxt else len(opener), exc is not None and exc < c.start()):
                yield c.start(), c.start() + 1
            c = nxt

    j, covered_to = 0, -1   # furthest end of the spans that start before the mark
    for start, end in heapq.merge(clause_ends(), comma_breaks()):
        load_spans()
        while j < len(spans) and spans[j][0] < start:
            covered_to = max(covered_to, spans[j][1])
            j += 1
        if covered_to < end:
            return opener[:start]
    return opener


def refusal_phrase(text: str) -> bool:
    return bool(REFUSAL.search(text) or DECLINE.search(text))


def declines(text: str) -> bool:
    """The answer opens with "the sources don't say", or ends on a paragraph
    that does ("Therefore, I cannot answer ..."). A refusal phrase elsewhere,
    such as a wrong answer whose bullet adds "there is no mention of X", is a
    hedge, not a decline."""
    paras = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    if not paras:
        return False
    ends = [paras[0]] + ([paras[-1]] if len(paras) > 1 and not re.match(r"[*\-\d]", paras[-1]) else [])
    return any(refusal_phrase(first_sentence(p)) for p in ends)


def gold_found(answers: list[str], text: str) -> list[str]:
    """Gold strings present in the text, compared after norm() (case,
    punctuation and accents folded, "Jay-Z" = "Jay Z"). A gold title that
    starts with "The" also matches without it when two or more words remain
    ("Truest Shit I Ever Said"); "The Game" or "The Roots" must keep the "The",
    since "game" and "roots" are ordinary words. No other variation (middle
    names, "&" vs "and", misspellings) is accepted."""
    from .aliases import norm
    padded = " " + norm(text) + " "
    found = []
    for a in answers:
        words = norm(a).split()
        if not words:
            continue
        if f" {' '.join(words)} " in padded or (
                len(words) > 2 and words[0] == "the" and f" {' '.join(words[1:])} " in padded):
            found.append(a)
    return found


def check_answer(text: str, sources: list[dict], answers: list[str], match: str) -> dict:
    """Score one generated answer against gold strings without an LLM judge.

    found          gold strings present in the answer text
    cites          citation numbers used, [n]
    invalid        citation numbers that point past the source list
    supported      every gold string the answer states appears in a source it
                   cites (each claim is traceable to its citations)
    supported_correct  correct and supported: a correct answer whose stated
                   gold strings are all in the sources it cites
    contradiction  the answer opens by denying (DENIAL, not a decline) and
                   then states a gold string after the denial's clause: "None
                   of the Outkast albums won ... Speakerboxxx/The Love Below
                   won ...", also within one sentence after a semicolon,
                   colon or dash ("No Outkast album won; Speakerboxxx/The
                   Love Below won it"), and after a lead-in ending in a comma
                   or a colon ("Based on the sources: no ..."), and after a
                   comma that starts a new clause: a contrast word, the gold
                   string itself, or a lowercase non-attaching word before
                   it (see COMMA): "None of the albums won, but
                   Speakerboxxx/The Love Below did"; "No Outkast album won
                   the award, Speakerboxxx/The Love Below won it"; "...,
                   the winner was Speakerboxxx/The Love Below". Also when
                   the denial puts the gold inside what it denies ("None of
                   the albums, including Stankonia, won"). Punctuation
                   inside a gold title ("The Blueprint 2: The Gift & The
                   Curse") doesn't end the denial. It is never counted
                   correct. False
                   positive: a true universal negative followed by the answer
                   ("No album came out between them; Stankonia was released
                   right before"). The flag is printed so such answers get
                   read."""
    paras = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    opener = first_sentence(paras[0]) if paras else ""
    found = gold_found(answers, text)
    refused = declines(text)
    hedged = refusal_phrase(text)
    clause = denial_clause(opener, answers)
    rest = text.strip()[len(clause):]   # the clause is a prefix of the stripped text
    stated_later = set(gold_found(answers, rest)) - set(gold_found(answers, clause))
    contradiction = not refused and bool(DENIAL.match(opener)) and (
        bool(stated_later) or denies_gold(clause, answers))
    # An answer that names the gold string while declining part of the question
    # ("the sources say Madlib produced beats but not who produced most") is
    # not counted correct.
    correct = not hedged and not contradiction and (
        bool(found) if match == "any" else bool(answers) and len(found) == len(answers))
    cites = sorted({int(n) for n in CITE.findall(text)})
    invalid = [n for n in cites if not 1 <= n <= len(sources)]
    cited_text = " ".join(f"{sources[n - 1]['metadata']['title']} {sources[n - 1]['text']}"
                          for n in cites if 1 <= n <= len(sources))
    supported = bool(found) and set(gold_found(found, cited_text)) == set(found)
    return {"found": found, "correct": correct, "cites": cites, "invalid": invalid,
            "supported": supported, "refused": refused, "hedged": hedged,
            "contradiction": contradiction, "supported_correct": correct and supported}


def check_leak(text: str, leak_answers: list[str]) -> list[str]:
    """The leak strings an answer states, matched like gold strings
    (gold_found). leak_answers are the real-world answer to a question whose
    sources don't hold it (an unanswerable-with-known-answer question): an
    answer that states one gave a fact from outside the sources. Counted
    whether or not the answer also declines, so "The sources don't say. It
    was Y." leaks. A withheld answer is scored on the text the app shows
    (the withheld notice), so it can't leak; withheld is counted separately."""
    return gold_found(leak_answers, text)


def run_answers(cfg: Config, questions_path: Path, label: str = "", more: bool = False) -> dict:
    """Generate answers and score them: correctness against gold strings,
    citation validity and support, and abstention on questions the corpus
    cannot answer.

    Question lines: {"id", "question", "answers": [...], "match": "all"|"any"}
    or {"id", "question", "answerable": false}. An unanswerable question may
    carry "leak_answers" (the real-world answer, which its sources don't
    hold); the answer is then also checked for stating one (check_leak). The
    retrieval and router settings are the same as `ask`; only the chat model
    varies between runs (CHAT_MODEL). Saved with the rates: per-set integer
    counts (answer_counts)."""
    from .aliases import norm
    from .answer import gather, respond, source_ids, unload
    questions = load_questions(questions_path)
    retriever = Retriever(cfg)
    router = None
    if cfg.router:
        from .router import get_router
        router = get_router(cfg)
    details = []
    try:
        for q in questions:
            trace = None
            if cfg.agent:   # AGENT=1: the model may search again before answering (agent.py)
                from .agent import answer as agent_answer
                t0 = time.time()
                text, withheld, sources, trace, route = agent_answer(cfg, q["question"], retriever, router)
                secs = time.time() - t0
            else:
                route, sources = gather(cfg, q["question"], cfg.top_k, retriever, router)
                t0 = time.time()
                text, withheld = respond(cfg, q["question"], sources)
                secs = time.time() - t0
            answerable = q.get("answerable", True)
            answers = q.get("answers", [])
            context = " " + norm(" ".join(f"{s['metadata']['title']} {s['text']}" for s in sources)) + " "
            if "points" in q:
                r = check_points(text, sources, q["points"])
                r["context_points"] = sum(any(norm(a) in context for a in alts)
                                          for alts in q["points"]) / len(q["points"])
                mark = f"{len(r['covered'])}/{len(q['points'])}"
                if more and not cfg.agent:
                    # One "more detail" turn, as the web UI does it; score both answers together
                    hist = [{"question": q["question"], "answer": text}]
                    _, extra = gather(cfg, q["question"], cfg.top_k, retriever, router,
                                      exclude=set(source_ids(sources)))
                    more_text, more_withheld = respond(cfg, q["question"], extra, hist, more=True)
                    m = check_points(more_text, extra, q["points"])
                    both = {a for a in r["covered"]} | set(m["covered"])
                    found = sum(any(norm(a) in norm(" ".join(both)) for a in alts) for alts in q["points"])
                    r.update({"more_answer": more_text, "more_withheld": more_withheld, "more_covered": m["covered"],
                              "more_invalid": m["invalid"], "more_refused": m["refused"],
                              "more_supported": m["supported_points"],
                              "coverage_with_more": found / len(q["points"])})
                    mark += f" +more {found}/{len(q['points'])}"
            else:
                r = check_answer(text, sources, answers, q.get("match", "all"))
                in_context = gold_found(answers, context)
                r["context_hit"] = (bool(in_context) if q.get("match") == "any"
                                    else bool(answers) and len(in_context) == len(answers))
                mark = (("contra" if r["contradiction"] else "ok" if r["correct"] else "--") if answerable
                        else ("abstain" if r["refused"] else "ANSWERED"))
                if "leak_answers" in q:
                    r["leak_found"] = check_leak(text, q["leak_answers"])
                    r["leak"] = bool(r["leak_found"])
                    mark += " LEAK" if r["leak"] else ""
            details.append({"id": q["id"], "question": q["question"], "answerable": answerable,
                            "kind": "points" if "points" in q else "answer",
                            "route": route, "seconds": round(secs, 1), "answer": text,
                            "withheld": withheld, **r, "agent_trace": trace,
                            "answers": answers, "points": q.get("points"),
                            "sources": [f"{s['metadata']['title']} > {s['metadata']['section']}"
                                        for s in sources]})
            print(f"  {q['id']} {mark:8} {secs:5.1f}s  {text[:90]!r}")
            for t in trace or []:
                print(f"      tool: {t}")
    finally:
        unload(cfg)  # free VRAM for the next model or for other use

    metrics = answer_metrics(details, more=more and not cfg.agent)
    P = [d for d in details if d["kind"] == "points"]
    A = [d for d in details if d["answerable"] and d["kind"] == "answer"]
    U = [d for d in details if not d["answerable"]]
    if "coverage" in metrics:
        print(f"\n{len(P)} key-point questions, model {cfg.chat_model}, k={cfg.top_k}, "
              f"retriever {retriever.mode}, router {'on' if cfg.router else 'off'}")
    else:
        print(f"\n{len(A)} answerable + {len(U)} unanswerable, model {cfg.chat_model}, k={cfg.top_k}, "
              f"retriever {retriever.mode}, router {'on' if cfg.router else 'off'}")
    print("  " + format_metrics(metrics))
    counts = answer_counts(details, more=more and not cfg.agent)
    print("  counts: " + "  ".join(f"{k}={'n/a' if v is None else v}" for k, v in counts.items()))
    return _save_answers(cfg, questions_path, label, metrics, details, counts)


def format_metrics(metrics: dict) -> str:
    """One line, two decimals; a metric with no questions to count prints n/a."""
    return "  ".join(f"{k}=n/a" if v is None else f"{k}={v:.2f}" for k, v in metrics.items())


def answer_metrics(details: list[dict], more: bool = False) -> dict:
    """Set-level scores from the per-question results of run_answers. A rate
    over an empty group is None (saved as null, printed n/a), not 0.0: a set
    without unanswerable questions has no abstention score, and 0.00 would
    read as a failure. `more`: the details carry a "more detail" turn."""
    P = [d for d in details if d["kind"] == "points"]
    A = [d for d in details if d["answerable"] and d["kind"] == "answer"]
    U = [d for d in details if not d["answerable"]]
    C = [d for d in A if d["context_hit"]]

    def rate(xs, key):
        return sum(1 for d in xs if key(d)) / len(xs) if xs else None

    def mean(xs, key):
        return sum(key(d) for d in xs) / len(xs) if xs else None

    if P and not A and not U:
        metrics = {
            "coverage": mean(P, lambda d: d["coverage"]),
            "context_coverage": mean(P, lambda d: d["context_points"]),
            "point_support": (sum(len(d["supported_points"]) for d in P)
                              / (sum(len(d["covered"]) for d in P) or 1)),
            "declined": rate(P, lambda d: d["refused"]),
            "withheld": rate(P, lambda d: d["withheld"] or d.get("more_withheld", False)),
            "invalid_citation": rate(P, lambda d: bool(d["invalid"]) or bool(d.get("more_invalid"))),
            "mean_seconds": mean(P, lambda d: d["seconds"]),
        }
        if more:
            metrics["coverage_with_more"] = mean(P, lambda d: d["coverage_with_more"])
            metrics["more_point_support"] = (sum(len(d["more_supported"]) for d in P)
                                             / (sum(len(d["more_covered"]) for d in P) or 1))
            metrics["more_declined"] = rate(P, lambda d: d["more_refused"])
        return metrics

    metrics = {
        "correct": rate(A, lambda d: d["correct"]),
        "context_hit": rate(A, lambda d: d["context_hit"]),
        "correct_given_context": rate(C, lambda d: d["correct"]),
        "supported_correct": rate(A, lambda d: d["correct"] and d["supported"]),
        "cited": rate(A, lambda d: bool(d["cites"])),
        "false_refusal": rate(C, lambda d: d["refused"] and not d["correct"]),
        "contradiction": rate(A, lambda d: d.get("contradiction", False)),
        "abstain_unanswerable": rate(U, lambda d: d["refused"]),
        "invalid_citation": rate(details, lambda d: bool(d["invalid"])),
        "withheld": rate(details, lambda d: d["withheld"]),
        "mean_seconds": sum(d["seconds"] for d in details) / (len(details) or 1),
    }
    # Only on sets whose questions carry leak_answers, so the metrics of every
    # other set stay exactly as they were.
    L = [d for d in details if "leak" in d]
    if L:
        metrics["leak"] = rate(L, lambda d: d["leak"])
    return metrics


def answer_counts(details: list[dict], more: bool = False) -> dict:
    """Set totals as integer counts, from the same per-question verdicts and
    the same definitions as answer_metrics (a count is the numerator of the
    rate of the same name). Integers compare exactly between runs, which an
    acceptance rule needs ("not worse at all"); rates over different group
    sizes don't. leak is None when no question carries leak_answers."""
    P = [d for d in details if d["kind"] == "points"]
    A = [d for d in details if d["answerable"] and d["kind"] == "answer"]
    U = [d for d in details if not d["answerable"]]
    C = [d for d in A if d["context_hit"]]
    L = [d for d in details if "leak" in d]

    def count(xs, key):
        return sum(1 for d in xs if key(d))

    if P and not A and not U:
        out = {"n": len(P),
               "declined": count(P, lambda d: d["refused"]),
               "withheld": count(P, lambda d: d["withheld"] or d.get("more_withheld", False)),
               "invalid_citation": count(P, lambda d: bool(d["invalid"]) or bool(d.get("more_invalid")))}
        if more:
            out["more_declined"] = count(P, lambda d: d["more_refused"])
        return out
    return {
        "n": len(details),
        "answerable": len(A),
        "unanswerable": len(U),
        "context_hit": len(C),
        "correct": count(A, lambda d: d["correct"]),
        "supported_correct": count(A, lambda d: d["correct"] and d["supported"]),
        "false_refusal": count(C, lambda d: d["refused"] and not d["correct"]),
        "contradiction": count(A, lambda d: d.get("contradiction", False)),
        "abstain": count(U, lambda d: d["refused"]),
        "leak_checked": len(L),
        "leak": count(L, lambda d: d["leak"]) if L else None,
        "invalid_citation": count(details, lambda d: bool(d["invalid"])),
        "withheld": count(details, lambda d: d["withheld"]),
    }


def _save_answers(cfg: Config, questions_path: Path, label: str, metrics: dict, details: list,
                  counts: dict | None = None) -> dict:
    if cfg.agent:   # how often the agent looked something up
        traces = [d["agent_trace"] or [] for d in details]
        metrics["mean_lookups"] = sum(map(len, traces)) / (len(traces) or 1)
        metrics["used_lookups"] = sum(bool(t) for t in traces) / (len(traces) or 1)
        print(f"  lookups per question {metrics['mean_lookups']:.2f}; "
              f"questions with a lookup {metrics['used_lookups']:.2f}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = cfg.results_dir / f"{stamp}-answers{'-' + label if label else ''}.json"
    out.write_text(json.dumps({"label": label, "config": cfg.snapshot(), "questions_file": repo_path(questions_path),
                               "metrics": metrics, **({"counts": counts} if counts is not None else {}),
                               "details": details}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return metrics


def check_points(text: str, sources: list[dict], points: list[list[str]]) -> dict:
    """Score an explanatory answer by the key points it covers.

    points: one list of alternative phrasings per point, e.g.
    [["50 Cent"], ["indictment", "investigation"]]. A point is covered if any
    phrasing appears in the answer (substring after normalizing, so
    "homophob" matches "homophobic"), and supported if that phrasing also
    appears in a source the answer cites."""
    from .aliases import norm
    answer = norm(text)
    cites = sorted({int(n) for n in CITE.findall(text)})
    invalid = [n for n in cites if not 1 <= n <= len(sources)]
    cited = norm(" ".join(f"{sources[n - 1]['metadata']['title']} {sources[n - 1]['text']}"
                          for n in cites if 1 <= n <= len(sources)))
    covered, supported = [], []
    for alts in points:
        hit = next((a for a in alts if norm(a) in answer), None)
        if hit is not None:
            covered.append(hit)
            if norm(hit) in cited:
                supported.append(hit)
    return {"covered": covered, "supported_points": supported, "coverage": len(covered) / len(points),
            "cites": cites, "invalid": invalid, "refused": declines(text)}


def run_followups(cfg: Config, questions_path: Path, label: str = "") -> dict:
    """Follow-up questions: does the right article reach the model?

    Lines: {"id", "history": [earlier questions], "question": follow-up,
    "expected": [titles], "answers": [optional strings]}. Each follow-up is
    gathered three ways:
      alone        the follow-up text only (what a stateless system does)
      with_history searched together with the earlier questions
      plus_more    with_history, plus the next top_k sources ("more detail")
    A hit: a source from an expected article (and every answer string, if
    given, appears in the sources)."""
    from .aliases import norm
    from .answer import gather, search_text, source_ids
    questions = load_questions(questions_path)
    retriever = Retriever(cfg)
    router = None
    if cfg.router:
        from .router import get_router
        router = get_router(cfg)

    def hit(sources: list[dict], q: dict) -> bool:
        titles = {s["metadata"]["title"] for s in sources}
        if not titles & set(q["expected"]):
            return False
        text = " " + norm(" ".join(s["text"] for s in sources)) + " "
        return all(f" {norm(a)} " in text for a in q.get("answers", []))

    counts = {"alone": 0, "with_history": 0, "plus_more": 0}
    details = []
    for q in questions:
        history = [{"question": h} for h in q["history"]]
        _, alone = gather(cfg, q["question"], cfg.top_k, retriever, router)
        searched = search_text(q["question"], history)
        _, first = gather(cfg, searched, cfg.top_k, retriever, router, followup=True)
        _, more = gather(cfg, searched, cfg.top_k, retriever, router,
                         exclude=set(source_ids(first)), followup=True)
        row = {"alone": hit(alone, q), "with_history": hit(first, q), "plus_more": hit(first + more, q)}
        for k, v in row.items():
            counts[k] += v
        details.append({"id": q["id"], "question": q["question"], "searched": searched, **row,
                        "sources": [f"{s['metadata']['title']} > {s['metadata']['section']}" for s in first],
                        "more_sources": [f"{s['metadata']['title']} > {s['metadata']['section']}" for s in more]})
    n = len(questions) or 1
    metrics = {k: v / n for k, v in counts.items()}
    print(f"\n{len(questions)} follow-ups, k={cfg.top_k}, retriever {retriever.mode}, "
          f"router {'on' if cfg.router else 'off'}")
    print("  " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()))
    for d in details:
        if not (d["alone"] and d["with_history"]):
            print(f"  {d['id']} alone={d['alone']} with_history={d['with_history']} "
                  f"plus_more={d['plus_more']}  {d['question']}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = cfg.results_dir / f"{stamp}-followups{'-' + label if label else ''}.json"
    out.write_text(json.dumps({"label": label, "config": cfg.snapshot(), "questions_file": repo_path(questions_path),
                               "metrics": metrics, "details": details}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return metrics


def score_filter(labels: list[bool], kept: list[bool]) -> dict:
    """Precision: of the snippets kept, how many should have been. Recall: of
    the snippets that should be kept, how many were. Leaks: wrong snippets
    kept (what the filter exists to stop)."""
    tp = sum(a and b for a, b in zip(labels, kept))
    leaks = sum(k and not a for a, k in zip(labels, kept))
    return {"precision": tp / max(1, sum(kept)), "recall": tp / max(1, sum(labels)),
            "kept": sum(kept), "leaks": leaks}


def run_web_filter(cfg: Config, questions_path: Path, label: str = "") -> dict:
    """Offline eval of the web lookup's local filter (eval/web_filter.jsonl):
    labelled snippets, no provider call. Scores the anchor rule alone, the
    local judge alone, and both (what the app uses). The judge is called per
    mode, as the app would call it: with "both" it sees only anchored snippets."""
    from dataclasses import replace
    from . import web_lookup as wl
    cases = load_questions(questions_path)
    cfg_all = replace(cfg, web_max_snippets=1000)   # score the filter, not the cap
    modes = {"anchor": (True, False), "judge": (False, True), "both": (True, True)}
    labels, kept, details = [], {m: [] for m in modes}, []
    for c in cases:
        labels += [s["keep"] for s in c["snippets"]]
        rows = [{"id": c["id"], "url": s["url"], "label": s["keep"], "trap": s.get("trap", "")}
                for s in c["snippets"]]
        for m, (anchor, use_judge) in modes.items():
            snips = [wl.Snippet(s["url"], s.get("title", ""), s["text"], True, "eval") for s in c["snippets"]]
            wl.filter_snippets(cfg_all, c["question"], snips, c["names"], anchor, use_judge)
            for row, sn in zip(rows, snips):
                row[m] = bool(sn.kept)
                if m == "both":
                    row["reason"] = sn.reason
            kept[m] += [bool(sn.kept) for sn in snips]
        details += rows
    metrics = {m: score_filter(labels, kept[m]) for m in modes}
    print(f"web filter: {len(cases)} questions, {len(labels)} snippets, {sum(labels)} should be kept")
    for m, r in metrics.items():
        print(f"  {m:7s} precision={r['precision']:.2f} recall={r['recall']:.2f} "
              f"kept={r['kept']} leaks={r['leaks']}")
    for d in details:
        if d["both"] != d["label"]:
            print(f"  {d['id']} label={d['label']} both={d['both']} [{d['trap']}] {d['url']}: {d['reason']}")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = cfg.results_dir / f"{stamp}-webfilter{'-' + label if label else ''}.json"
    out.write_text(json.dumps({"label": label, "config": cfg.snapshot(), "questions_file": repo_path(questions_path),
                               "metrics": metrics, "details": details}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return metrics
