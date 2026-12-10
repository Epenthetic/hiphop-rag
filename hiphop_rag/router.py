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
ORDINARY_SHARE = 0.15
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
    # Detection rules added in D41, kept as switches so each can be measured alone
    ONE_WORD_TRACKS = True    # one-word song titles count (if the corpus mostly capitalizes them)
    CAPS_FOR_ORDINARY = True  # a title made only of ordinary words must be capitalized in the question
    TRACK_ALBUMS = True       # a matched song adds the article of its album(s) to Route.pages
    PEOPLE_ALSO_RAG = True    # credit questions naming only people also get retrieved text

    def __init__(self, cfg: Config):
        self.db = sqlite3.connect(cfg.credits_path)
        import json
        with cfg.pages_path.open(encoding="utf-8") as f:
            pages = [json.loads(line) for line in f if line.strip()]
        cases = case_counts(p["text"] for p in pages)
        self.entities: dict[str, tuple[str, str]] = {}   # norm text -> (kind, value)
        self.page_of: dict[str, str] = {}                # norm text -> article title, if it has one
        self.needs_caps: set[str] = set()                # keys made only of ordinary words

        def add(text: str, kind: str, value: str, page: str | None = None) -> None:
            key = norm(text)
            if not key or key in self.entities:
                return
            if " " not in key:
                c = cases.get(key)
                if len(key) < 4 or not c or c[0] >= c[1]:
                    return                         # ordinary word or too short
            self.entities[key] = (kind, value)
            # "the beat", "changes": ordinary words; only a capitalized
            # "The Beat" in the question is taken as the title
            # A word is ordinary if the corpus writes it in lowercase at least
            # ORDINARY_SHARE of the time, or it has three letters or fewer. In
            # a corpus full of titles, "water", "your" or "get" are capitalized
            # most of the time; names are lowercase in 0-11% of uses
            # ("Blueprint" 8%, "Encore" 11%; "water" 19%, "your" 33%).
            if all(len(w) <= 3 or (c := cases.get(w)) is None or c[0] >= ORDINARY_SHARE * (c[0] + c[1])
                   for w in key.split()):
                self.needs_caps.add(key)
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
            if title.lower() not in GENERIC_TRACKS and (
                    self.ONE_WORD_TRACKS or len(norm(title).split()) >= 2):
                add(title, "track", title)
        # song title -> [(release, page type, names on that track listing line)]
        self.track_releases: dict[str, list[tuple[str, str, str]]] = {}
        for title, release, ptype, artists, feat in self.db.execute(
                "SELECT t.title, t.release, r.page_type, COALESCE(r.artists, ''), "
                "COALESCE(t.featuring, '') FROM tracks t JOIN releases r ON r.title = t.release"):
            self.track_releases.setdefault(title.lower(), []).append(
                (release, ptype, f"{artists} {feat}"))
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
                if self.CAPS_FOR_ORDINARY and key in self.needs_caps and not capitalized(key, question):
                    continue
                kind, value = self.entities[key]
                bucket = {"release": r.releases, "track": r.tracks, "person": r.people}[kind]
                if value not in bucket:
                    bucket.append(value)
                page = self.page_of.get(key)
                if page and page not in r.pages:
                    r.pages.append(page)
                text = text.replace(f" {key} ", " | ")
        if self.TRACK_ALBUMS:
            for t in r.tracks:
                for page in self.albums_for(t, r.people):
                    if page not in r.pages:
                        r.pages.append(page)
        if intents and (r.releases or r.tracks or r.people):
            r.route = "both" if re.search(STORY, q) else "sql"
            # Names only, no release or song: the database can list their
            # credits but not tell what happened ("the beat Dr. Dre first
            # played for Eminem"), so retrieved text joins the list (D41)
            if self.PEOPLE_ALSO_RAG and not (r.releases or r.tracks):
                r.route = "both"
        return r

    def albums_for(self, track: str, people: list[str], n: int = 2) -> list[str]:
        """The releases most likely meant by a song title: those whose artist
        or featured guests include the most people named in the question
        ("Jay-Z ... Eminem ... Renegade" -> The Blueprint, where Jay-Z is the
        artist and Eminem the guest). With no named person to go by, only an
        unambiguous title (one or two releases) is used."""
        options = self.track_releases.get(track.lower(), [])
        scored = [(sum(p.lower() in names.lower() for p in people), ptype == "album", rel)
                  for rel, ptype, names in options]
        if people and any(s[0] for s in scored):
            scored = [s for s in scored if s[0]]
        elif len(options) > 2:
            return []
        return [rel for *_, rel in sorted(scored, key=lambda s: (-s[0], not s[1]))[:n]]


def capitalized(key: str, question: str) -> bool:
    """Whether the words of `key` appear capitalized in the question. Words
    of three letters or fewer ("the", "of") don't count, except as the only
    word."""
    words = key.split()
    m = re.search(r"[\W_]+".join(re.escape(w) for w in words), question, re.I)
    if not m:
        return True             # spelled differently from the key (accents, punctuation): don't block
    found = re.findall(r"[^\W_]+", m.group())
    long = [w for w in found if len(w) > 3] or found
    return all(w[0].isupper() for w in long)


_shared: dict[tuple, Router] = {}


def get_router(cfg: Config) -> Router:
    """One Router per corpus and credits database in this process. Building
    one reads the whole corpus (~3 s and several hundred MB while counting
    capitalization), so the retriever and the answer pipeline share it."""
    key = (str(cfg.pages_path), str(cfg.credits_path), str(cfg.aliases_path))
    if key not in _shared:
        _shared[key] = Router(cfg)
    return _shared[key]
