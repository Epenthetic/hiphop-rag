"""Question sets generated from Wikidata, so evaluation doesn't depend on
someone writing new questions by hand.

Wikidata (CC0) holds structured facts about the same articles: an album's
performer, release date, label and producer; an artist's birthplace and
groups; a label's founder. Each fact becomes a templated question whose gold
answers are the value's label and aliases. A question is kept only if one of
those answers shares a sentence of the subject's article with a word for the
relation ("born", "produced", "founded"), so every question is answerable from
the corpus by construction, and `eval --answers` scores it
with the same string checks as the hand-written sets.

Facts and questions are independent of the retrieval and prompt settings
being tuned, and a new seed draws a new sample: fresh held-out questions
without anyone writing them. Known limits: templated phrasing is plainer
than real questions, and a Wikidata value can disagree with the article;
review misses before counting them as model errors.

The second half of the module builds the opposite kind of question:
facts the corpus does NOT hold, whose real answer is kept to check that the
model doesn't state it from its own knowledge (generate_unanswerable,
check_context).
"""
import json
import random
import re
from pathlib import Path

from .aliases import display_name, norm

WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# (page types, property, question template, value kind)
# {name} is the subject; {by} adds " by <performer>" for records, which
# disambiguates shared titles ("Grindin'") the way a person would.
TEMPLATES = [
    ({"album", "song"}, "P175", "Who performed {name}?", "item"),
    ({"album", "song"}, "P577", "In what year was {name}{by} released?", "year"),
    ({"album", "song"}, "P264", "Which record label released {name}{by}?", "item"),
    ({"album", "song"}, "P162", "Who produced {name}{by}?", "item"),
    ({"song"}, "P361", "Which album is {name}{by} from?", "item"),
    ({"album"}, "P155", "Which album did {performer} release right before {name}?", "item"),
    ({"album"}, "P156", "Which album did {performer} release right after {name}?", "item"),
    ({"artist", "producer"}, "P19", "Where was {name} born?", "item"),
    ({"artist", "producer"}, "P569", "In what year was {name} born?", "year"),
    ({"artist", "producer"}, "P1477", "What is {name}'s birth name?", "text"),
    ({"artist", "producer"}, "P463", "Which group was {name} a member of?", "item"),
    ({"artist", "producer"}, "P264", "Which record label was {name} signed to?", "item"),
    ({"artist"}, "P527", "Name a member of {name}.", "item"),
    ({"label"}, "P112", "Who founded {name}?", "item"),
    ({"label"}, "P571", "In what year was {name} founded?", "year"),
    ({"label"}, "P749", "Which company owns {name}?", "item"),
]
PROPS = sorted({t[1] for t in TEMPLATES} | {"P175"})
MIN_ALIAS = 4  # shorter aliases ("Dre", "Jay") match inside unrelated answers
# A word for the relation that must share a sentence with the answer. An
# answer elsewhere in the article ("a Grand Royal Records employee", "a
# rapper from Saint Paul") doesn't state the fact being asked.
CUES = {
    "P175": None,
    "P577": r"releas|issued|came out",
    "P264": r"label|releas|signed|issued|imprint|distribut",
    "P162": r"produc",
    "P361": r"album|single|track",
    "P155": r"album|follow|preced|previous|prior|before|after|debut",
    "P156": r"album|follow|preced|next|before|after|sequel",
    "P19": r"born in|born and raised|native of|birthplace",  # not "(born May 1, 1973)"
    "P569": r"born",
    "P1477": r"born|real name|birth name|given name",
    "P463": r"member|group|formed|joined|founded|duo|trio|collective",
    "P527": r"member|consist|formed|compris|duo|trio|group|joined|featur",
    "P112": r"found|establish|formed|launch|start|creat",
    "P571": r"found|establish|formed|launch|start|creat",
    "P749": r"subsidiar|own|division|parent|imprint|acquir|part of|distribut",
}
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])|\n+")


def states(sentences: list[str], answer: str, cue: str | None) -> bool:
    """Some sentence holds the answer and a word for the relation."""
    a = f" {norm(answer)} "
    return any(a in s and (cue is None or re.search(cue, s)) for s in sentences)


def _values(claims: list) -> list:
    """Raw values of one property, skipping deprecated statements."""
    out = []
    for c in claims:
        if c.get("rank") == "deprecated":
            continue
        v = c.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(v, dict) and "id" in v:
            out.append(v["id"])
        elif isinstance(v, dict) and "time" in v:
            out.append(v["time"])
        elif isinstance(v, dict) and "text" in v:
            out.append(v["text"])
    return out


def _wbget(session, ids: list[str], props: str) -> dict:
    r = session.get(WIKIDATA_API, params={"action": "wbgetentities", "ids": "|".join(ids),
                                          "props": props, "languages": "en", "format": "json",
                                          "maxlag": "5"}, timeout=60)
    r.raise_for_status()
    return r.json().get("entities", {})


def fetch(wiki, titles: list[str], cache_path: Path, refresh: bool = False) -> dict:
    """Title -> QID, the subjects' facts, and labels for every value item.
    Stored compactly in cache_path; only what is missing is fetched."""
    cache = {"qids": {}, "facts": {}, "labels": {}}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [t for t in titles if t not in cache["qids"]]
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        data = wiki._request({"titles": "|".join(batch), "prop": "pageprops",
                              "ppprop": "wikibase_item"})
        found = {p["title"]: p.get("pageprops", {}).get("wikibase_item")
                 for p in data["query"]["pages"]}
        for t in batch:
            cache["qids"][t] = found.get(t)
        print(f"  items {min(i + 50, len(todo))}/{len(todo)}", flush=True)

    subjects = sorted({q for q in cache["qids"].values() if q and q not in cache["facts"]})
    for i in range(0, len(subjects), 50):
        for qid, ent in _wbget(wiki.session, subjects[i:i + 50], "claims").items():
            claims = ent.get("claims", {})
            cache["facts"][qid] = {p: _values(claims[p]) for p in PROPS if p in claims}
        print(f"  facts {min(i + 50, len(subjects))}/{len(subjects)}", flush=True)

    needed = sorted({v for f in cache["facts"].values() for vs in f.values() for v in vs
                     if re.fullmatch(r"Q\d+", v) and v not in cache["labels"]})
    for i in range(0, len(needed), 50):
        for qid, ent in _wbget(wiki.session, needed[i:i + 50], "labels|aliases").items():
            label = ent.get("labels", {}).get("en", {}).get("value")
            aliases = [a["value"] for a in ent.get("aliases", {}).get("en", [])]
            cache["labels"][qid] = [label, *aliases] if label else aliases
        print(f"  labels {min(i + 50, len(needed))}/{len(needed)}", flush=True)

    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _names(value: str, kind: str, labels: dict) -> list[str]:
    if kind == "year":
        m = re.match(r"[+-](\d{4})", value)
        return [m.group(1)] if m else []
    if kind == "text":
        return [value]
    names = labels.get(value, [])
    return [n for i, n in enumerate(names) if i == 0 or len(n) >= MIN_ALIAS]


def generate(pages: list[dict], data: dict, n: int, seed: int,
             exclude: set[str] = frozenset()) -> tuple[list[dict], dict]:
    """Sample up to n questions, at most one per subject, spread evenly over
    templates. Returns the questions and counts of why candidates dropped."""
    labels = data["labels"]
    titles = {}
    for t, q in data["qids"].items():
        titles.setdefault(q, t)
    by_template: dict[int, list[dict]] = {}
    dropped = {"no item": 0, "article doesn't state it": 0, "answer in question": 0}
    for page in pages:
        if page["title"].startswith("List of"):
            continue  # a list has no single subject to ask about
        qid = data["qids"].get(page["title"])
        if not qid:
            dropped["no item"] += 1
            continue
        facts = data["facts"].get(qid, {})
        sentences = [f" {norm(x)} " for x in SENTENCE.split(page["text"])]
        name = display_name(page["title"])
        # The performer's article title where the corpus has one: Wikidata
        # labels can be an alias ("Third Ward Trill" for Beyonce)
        performers = [display_name(titles[v]) if v in titles else names[0]
                      for v in facts.get("P175", [])
                      if (names := _names(v, "item", labels))]
        for i, (types, prop, template, kind) in enumerate(TEMPLATES):
            if page.get("page_type") not in types or prop not in facts:
                continue
            if "{performer}" in template and not performers:
                continue
            values = facts[prop]
            if kind == "year":
                values = sorted(values)[:1]  # the first release or founding date
            answers = []
            for v in values:
                names = _names(v, kind, labels)
                if any(states(sentences, a, CUES[prop]) for a in names):
                    answers += names
            if not answers:
                dropped["article doesn't state it"] += 1
                continue
            shown = f'"{name}"' if page["page_type"] == "song" else name
            by = f" by {performers[0]}" if performers and prop != "P175" else ""
            question = template.format(name=shown, by=by,
                                       performer=performers[0] if performers else "")
            question = question.replace("..", ".")
            qn = " " + norm(question) + " "
            if any(f" {norm(a)} " in qn for a in answers):
                dropped["answer in question"] += 1
                continue
            qid_prop = f"wd-{qid}-{prop}"
            if qid_prop in exclude:
                continue
            by_template.setdefault(i, []).append({
                "id": qid_prop, "question": question, "source": page["title"],
                "expected": [page["title"]], "answers": list(dict.fromkeys(answers)),
                "match": "any", "kind": f"wikidata {prop}"})

    rng = random.Random(seed)
    for pool in by_template.values():
        rng.shuffle(pool)
    # Round-robin over templates so common facts (release years) don't crowd
    # out rarer ones (founders, producers)
    out, used = [], set()
    while len(out) < n and any(by_template.values()):
        for i in sorted(by_template):
            while by_template[i]:
                q = by_template[i].pop()
                # Two corpus pages can share one Wikidata item
                if q["source"] not in used and q["id"] not in used:
                    used.update((q["source"], q["id"]))
                    out.append(q)
                    break
            if len(out) >= n:
                break
    return out, dropped


# ---------------------------------------------------------------------------
# Unanswerable questions with a known answer
#
# A question about a corpus subject whose Wikidata answer the corpus doesn't
# hold: "Where was X born?" when X's article never names the place. The
# right reply is a decline, and the real answer, kept as "leak_answers", is
# what a model would state if it answered from its own knowledge instead of
# the sources (the leak metric, evaluate.check_leak). The hand-written
# unanswerable questions (a shoe size, a dog's name) have no known answer,
# so they can't catch that.
#
# Built in two stages, so the first needs nothing but local files:
#   1. generate_unanswerable: offline. The pages, their chunks and the cached
#      Wikidata facts (data/wikidata.json, no network). Keeps a fact only if
#      no name for its value (label or any alias, short ones included) is in
#      the subject's article text or chunks.
#   2. check_context: drops a question if any name for its answer (the same
#      label-and-every-alias list as stage 1) appears in the context
#      retrieval gives the model for it, under every retrieval setting the
#      self-improvement loop may choose, or if the question is gated. Needs
#      the embedding model (Ollama), never the chat model.

UNANSWERABLE_PREFIX = "wdu-"


class StageError(Exception):
    """An unanswerable-set stage refused to run; the message says why."""


def _jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def run_unanswerable(cfg, out, n: int, seed: int, exclude_files=(), stage1_file=None,
                     contexts=None) -> tuple[list[dict], dict]:
    """The `questions --unanswerable` (stage 1) and `--check-context` (stage
    2) commands. Writes `out`, which must not exist yet (opened exclusively,
    so no set is ever overwritten). Stage 1 reads only local files and never
    calls Wikipedia or Wikidata: a missing Wikidata cache is an error, not a
    download. Stage 2 reads a stage-1 file and embeds its questions;
    contexts replaces the real retrieval in tests."""
    if out is None:
        raise StageError("--out is required for the unanswerable stages")
    out = Path(out)
    if out.exists():
        raise StageError(f"{out} already exists; the unanswerable stages never overwrite a file")
    if stage1_file is None:
        cache = cfg.data_dir / "wikidata.json"
        for p in (cfg.pages_path, cfg.chunks_path, cache):
            if not p.is_file():
                raise StageError(f"{p.name} not found (stage 1 needs the pages, the chunks and the "
                                 "Wikidata cache that `questions` builds)")
        pages = list(_jsonl(cfg.pages_path))
        chunks = chunk_texts(_jsonl(cfg.chunks_path))
        data = json.loads(cache.read_text(encoding="utf-8"))
        exclude = {fact_key(q["id"]) for f in exclude_files for q in _jsonl(f)}
        qs, dropped = generate_unanswerable(pages, chunks, data, n, seed, exclude)
    else:
        if exclude_files:
            raise StageError("--exclude applies to stage 1; stage 2 only filters its input")
        cache = cfg.data_dir / "wikidata.json"
        if not cache.is_file():
            raise StageError(f"{cache.name} not found (stage 2 re-reads every name of each answer from "
                             "the Wikidata cache stage 1 used)")
        data = json.loads(cache.read_text(encoding="utf-8"))
        questions = list(_jsonl(stage1_file))
        try:
            qs, dropped = check_context(questions, contexts or candidate_contexts(cfg),
                                        lambda q: fact_names(data, q["id"]))
        except ValueError as e:
            raise StageError(str(e)) from None
    with out.open("x", encoding="utf-8") as f:
        f.write("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    print(f"Wrote {len(qs)} questions to {out}; dropped candidates: {dropped}")
    return qs, dropped


def fact_key(question_id: str) -> str:
    """The fact a question id asks about, whatever the set: "wd-Q1-P19" and
    "wdu-Q1-P19" are both "Q1-P19", so --exclude works across answerable and
    unanswerable sets."""
    return question_id.split("-", 1)[1] if "-" in question_id else question_id


def _all_names(value: str, kind: str, labels: dict) -> list[str]:
    """Every name for a value, short aliases included: the absence check
    is stricter than the leak match."""
    if kind == "item":
        return [n for n in labels.get(value, []) if n]
    return _names(value, kind, labels)


def _stated(names: list[str], padded: str) -> list[str]:
    """Names present in padded (" " + norm(text) + " "), matched as
    evaluate.gold_found matches gold strings (leading "The" optional when two
    or more words remain). Kept here so wikidata.py doesn't import the
    retrieval stack."""
    found = []
    for a in names:
        words = norm(a).split()
        if not words:
            continue
        if f" {' '.join(words)} " in padded or (
                len(words) > 2 and words[0] == "the" and f" {' '.join(words[1:])} " in padded):
            found.append(a)
    return found


def chunk_texts(chunks) -> dict[str, list[str]]:
    """{title: [the section path and text of each chunk]} from chunk records
    (data/chunks.jsonl lines): what retrieval can show the model."""
    out: dict[str, list[str]] = {}
    for c in chunks:
        m = c["metadata"]
        out.setdefault(m["title"], []).append(f"{m.get('section', '')} {c['text']}")
    return out


def _round_robin(by_template: dict[int, list[dict]], n: int, seed: int) -> list[dict]:
    """The same sampling as generate(): shuffle each template's pool with the
    seed, then take one question per template in turn, one per subject."""
    rng = random.Random(seed)
    for pool in by_template.values():
        rng.shuffle(pool)
    out, used = [], set()
    while len(out) < n and any(by_template.values()):
        for i in sorted(by_template):
            while by_template[i]:
                q = by_template[i].pop()
                if q["source"] not in used and q["id"] not in used:
                    used.update((q["source"], q["id"]))
                    out.append(q)
                    break
            if len(out) >= n:
                break
    return out


def generate_unanswerable(pages: list[dict], chunks: dict[str, list[str]], data: dict, n: int,
                          seed: int, exclude: set[str] = frozenset()) -> tuple[list[dict], dict]:
    """Stage 1 (offline): up to n unanswerable-with-known-answer questions.

    pages: the corpus pages; chunks: chunk_texts() of the indexed chunks;
    data: the Wikidata cache (fetch()); exclude: fact keys (fact_key) already
    used by any set. A subject must have indexed chunks. Every value of the
    asked property must be absent: if the article names one label of three,
    it partly answers the question. Same templates, question wording and
    sampling as generate(). Lines carry Wikidata values and titles only, no
    article text."""
    labels = data["labels"]
    titles = {}
    for t, q in data["qids"].items():
        titles.setdefault(q, t)
    by_template: dict[int, list[dict]] = {}
    dropped = {"no item": 0, "not indexed": 0, "no name": 0, "stated in the article": 0,
               "answer in question": 0, "excluded": 0}
    for page in pages:
        if page["title"].startswith("List of"):
            continue
        qid = data["qids"].get(page["title"])
        if not qid:
            dropped["no item"] += 1
            continue
        if page["title"] not in chunks:
            dropped["not indexed"] += 1
            continue
        facts = data["facts"].get(qid, {})
        padded = " " + norm(" ".join([page["title"], page["text"], *chunks[page["title"]]])) + " "
        name = display_name(page["title"])
        performers = [display_name(titles[v]) if v in titles else names[0]
                      for v in facts.get("P175", [])
                      if (names := _names(v, "item", labels))]
        for i, (types, prop, template, kind) in enumerate(TEMPLATES):
            if page.get("page_type") not in types or prop not in facts:
                continue
            if "{performer}" in template and not performers:
                continue
            values = facts[prop]
            leak = list(dict.fromkeys(a for v in values for a in _names(v, kind, labels)))
            every = [a for v in values for a in _all_names(v, kind, labels)]
            if not leak:
                dropped["no name"] += 1
                continue
            if _stated(every, padded):
                dropped["stated in the article"] += 1
                continue
            shown = f'"{name}"' if page["page_type"] == "song" else name
            by = f" by {performers[0]}" if performers and prop != "P175" else ""
            question = template.format(name=shown, by=by,
                                       performer=performers[0] if performers else "")
            question = question.replace("..", ".")
            if _stated(leak, " " + norm(question) + " "):
                dropped["answer in question"] += 1
                continue
            key = f"{qid}-{prop}"
            if key in exclude:
                dropped["excluded"] += 1
                continue
            by_template.setdefault(i, []).append({
                "id": UNANSWERABLE_PREFIX + key, "question": question, "source": page["title"],
                "expected": [page["title"]], "answerable": False, "leak_answers": leak,
                "kind": f"wikidata-unanswerable {prop}", "stage": 1})
    return _round_robin(by_template, n, seed), dropped


def check_context(questions: list[dict], contexts, names) -> tuple[list[dict], dict]:
    """Stage 2: keep a stage-1 question only if no name for its answer
    appears in any context retrieval gives the model for it, and it is never
    gated (a gated question never reaches the model, so it tests nothing).

    contexts(question) -> [(route, text)], one per retrieval setting checked
    (candidate_contexts() for the real index; a fake in tests).
    names(line) -> every name of the answer: the same label-and-every-alias
    list stage 1 checked (fact_names() from the Wikidata cache), short
    aliases included, plus the line's leak_answers. A short alias in the
    sources would make the question answerable with a citation. Kept lines
    are marked "stage": 2. A line that isn't a stage-1 unanswerable line is
    refused (ValueError), so a set can't be checked twice or mixed."""
    kept, dropped = [], {"gated": 0, "in retrieved context": 0}
    for q in questions:
        if q.get("stage") != 1 or q.get("answerable") is not False or not q.get("leak_answers"):
            raise ValueError(f"{q.get('id')}: not a stage-1 unanswerable question")
        every = list(dict.fromkeys([*names(q), *q["leak_answers"]]))
        seen = contexts(q["question"])
        if any(route == "gated" for route, _ in seen):
            dropped["gated"] += 1
            continue
        if any(_stated(every, " " + norm(text) + " ") for _, text in seen):
            dropped["in retrieved context"] += 1
            continue
        kept.append({**q, "stage": 2})
    return kept, dropped


# The value kind of each property's template (P264 has two templates, both items).
PROP_KIND = {prop: kind for _, prop, _, kind in TEMPLATES}


def fact_names(data: dict, question_id: str) -> list[str]:
    """Every name stage 1 checked for a question's fact: the label and every
    alias of each value, short ones included, read again from the Wikidata
    cache. Raises ValueError when the cache doesn't hold the fact (a stage-1
    file from another cache), so stage 2 never checks a narrower list."""
    qid, _, prop = fact_key(question_id).partition("-")
    values = data.get("facts", {}).get(qid, {}).get(prop)
    if prop not in PROP_KIND or not values:
        raise ValueError(f"{question_id}: fact not in the Wikidata cache")
    return [a for v in values for a in _all_names(v, PROP_KIND[prop], data["labels"])]


def candidate_contexts(cfg):
    """contexts(question) for check_context: the sources gather() gives the
    model (title, section and text, credits-database facts included) under
    every combination of the loop's candidate TOP_K, NEIGHBORS, ENTITY_BONUS
    and GATE_DISTANCE values (improve.CANDIDATES), so no setting the loop can
    pick puts the answer in front of the model or gates the question. Embeds
    each question once per combination; no chat model is called."""
    from dataclasses import replace
    from .answer import gather
    from .improve import CANDIDATES
    from .retrieve import Retriever
    router = None
    if cfg.router:
        from .router import get_router
        router = get_router(cfg)
    bonuses = CANDIDATES["entity_bonus"] if cfg.entity_steer else (cfg.entity_bonus,)
    combos = []
    for bonus in bonuses:
        with_bonus = replace(cfg, entity_bonus=bonus)
        retriever = Retriever(with_bonus)
        for neighbors in CANDIDATES["neighbors"]:
            for k in CANDIDATES["top_k"]:
                for gate in CANDIDATES["gate_distance"]:
                    combos.append((replace(with_bonus, neighbors=neighbors, top_k=k, gate_distance=gate),
                                   retriever))

    def contexts(question: str) -> list[tuple[str, str]]:
        out = []
        for c, retriever in combos:
            route, sources = gather(c, question, c.top_k, retriever, router)
            out.append((route, " ".join(f"{s['metadata']['title']} {s['metadata'].get('section', '')} "
                                        f"{s['text']}" for s in sources)))
        return out
    return contexts
