"""Route a question to the credits database, to retrieval, or to both.

Rules, not a model: the decision is deterministic, cheap, and its accuracy
can be measured directly.

1. Intent: keywords map the question to credit role groups
   ("produced" -> producer, "played"/"bass" -> instrument, ...).
2. Entities: release titles (album and song pages), track titles from the
   track listings, and people (artist/producer pages, aliases, and names
   credited on several releases), matched on whole tokens, longest first.
   A one-word name only counts if the corpus mostly capitalizes it, so
   "changes" or "closer" in a sentence is not read as a title.
3. Route:
     sql   a credit intent and at least one entity: answer from the database
     both  the same, plus words asking for a story ("how", "why",
           "background"): database facts and retrieved chunks
     rag   anything else
"""
import re
import sqlite3
from dataclasses import dataclass, field

from .aliases import case_counts, display_name, norm
from .config import Config

INSTRUMENT_WORDS = (r"guitar|bass\b|keyboard|drums|piano|\borgan\b|instrument|"
                    r"scratch|turntabl|strings|horns|synth")
# "What role did the feud play": the idiom, not an instrument credit
PLAY_IDIOM = r"\b(?:role|part)\b"
INTENTS = [
    ("executive producer", r"executive produc"),
    ("producer", r"produc|beats?\b"),
    ("writer", r"\bwr[io]te\b|\bwrit|songwrit|\bpenned\b|lyrics"),
    ("instrument", r"\bplay(?:s|ed|ing)?\b|" + INSTRUMENT_WORDS),
    ("engineer", r"\bmix(?:ed|ing)?\b|engineer|master(?:ed|ing)\b"),
    ("vocals", r"featur|guest|appears? on|rapped on|verse on"),
    ("any", r"\bcredits?\b|personnel|who worked on|contribut"),
]
STORY = r"\bhow\b|\bwhy\b|story|background|describe|what happened|explain"
GENERIC_TRACKS = {"intro", "outro", "skit", "interlude", "untitled", "hidden track", "bonus track"}


@dataclass
class Route:
    route: str                                   # sql | both | rag
    intents: list[str] = field(default_factory=list)
    releases: list[str] = field(default_factory=list)   # release page titles
    tracks: list[str] = field(default_factory=list)     # track titles (any release)
    people: list[str] = field(default_factory=list)
    pages: list[str] = field(default_factory=list)      # article titles of matched releases/people


class Router:
    def __init__(self, cfg: Config):
        self.db = sqlite3.connect(cfg.credits_path)
        import json
        with cfg.pages_path.open(encoding="utf-8") as f:
            pages = [json.loads(line) for line in f if line.strip()]
        cases = case_counts(p["text"] for p in pages)
        self.entities: dict[str, tuple[str, str]] = {}   # norm text -> (kind, value)
        self.page_of: dict[str, str] = {}                # norm text -> article title, if it has one

        def add(text: str, kind: str, value: str, page: str | None = None) -> None:
            key = norm(text)
            if not key or key in self.entities:
                return
            if " " not in key:
                c = cases.get(key)
                if len(key) < 4 or not c or c[0] >= c[1]:
                    return                         # ordinary word or too short
            self.entities[key] = (kind, value)
            if page:
                self.page_of[key] = page

        # Releases first: an album title wins over a track or person of the same name
        for (title,) in self.db.execute("SELECT title FROM releases"):
            add(display_name(title), "release", title, title)
        for p in pages:
            if p.get("page_type") in ("artist", "producer"):
                add(display_name(p["title"]), "person", display_name(p["title"]), p["title"])
        if cfg.aliases_path.exists():
            for line in cfg.aliases_path.open(encoding="utf-8"):
                r = json.loads(line)
                if r["title"] in {p["title"] for p in pages if p.get("page_type") in ("artist", "producer")}:
                    add(r["alias"], "person", display_name(r["title"]), r["title"])
        for (person,) in self.db.execute(
                "SELECT person FROM credits WHERE person LIKE '% %' GROUP BY person "
                "HAVING COUNT(DISTINCT release) >= 3"):
            add(person, "person", person)
        for (title,) in self.db.execute("SELECT DISTINCT title FROM tracks"):
            if title.lower() not in GENERIC_TRACKS and len(norm(title).split()) >= 2:
                add(title, "track", title)
        self.by_length = sorted(self.entities, key=lambda k: -len(k))

    def route(self, question: str) -> Route:
        q = question.lower()
        intents = [name for name, pat in INTENTS if re.search(pat, q)]
        if "executive producer" in intents:
            intents.remove("producer")
        if "instrument" in intents and re.search(PLAY_IDIOM, q) and not re.search(INSTRUMENT_WORDS, q):
            intents.remove("instrument")
        text = " " + norm(question) + " "
        r = Route("rag", intents)
        for key in self.by_length:
            if f" {key} " in text:
                kind, value = self.entities[key]
                bucket = {"release": r.releases, "track": r.tracks, "person": r.people}[kind]
                if value not in bucket:
                    bucket.append(value)
                page = self.page_of.get(key)
                if page and page not in r.pages:
                    r.pages.append(page)
                text = text.replace(f" {key} ", " | ")
        if intents and (r.releases or r.tracks or r.people):
            r.route = "both" if re.search(STORY, q) else "sql"
        return r


_shared: dict[tuple, Router] = {}


def get_router(cfg: Config) -> Router:
    """One Router per corpus and credits database in this process. Building
    one reads the whole corpus (~3 s and several hundred MB while counting
    capitalization), so the retriever and the answer pipeline share it."""
    key = (str(cfg.pages_path), str(cfg.credits_path), str(cfg.aliases_path))
    if key not in _shared:
        _shared[key] = Router(cfg)
    return _shared[key]
