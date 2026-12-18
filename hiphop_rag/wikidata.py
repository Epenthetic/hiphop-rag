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
