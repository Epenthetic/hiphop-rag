"""Structured credits from article wikitext, in SQLite.

Three sources inside each album or song article:
  track listing  {{Track listing}} templates: per track title, featured
                 artists (noteN), writers (writerN) and, when the extra
                 column is labelled "Producer(s)", producers (extraN)
  personnel      the bullet list under "Personnel" / "Credits":
                 "* [[Name]] – role, role (tracks)" or "* Role: Name, Name"
  infobox        producer and writer fields (song pages often have only these)

The plain-text extracts lose about half of these lists (D13); the wikitext
keeps them. Wikilinks give canonical names: "[[Big Boi|Antwan Patton]]" is
stored as Big Boi, with "Antwan Patton" as the raw text. Unlinked names are
matched against corpus titles and the alias table, else kept as written.

Tables:
  releases(title, page_type, year, artists, url)
  tracks(release, list_no, num, title, featuring, length)
  credits(release, list_no, track_num, track_title, person, person_raw,
          role, role_group, scope, source)
"""
import html
import json
import re
import sqlite3
from datetime import datetime, timezone

from .aliases import display_name, norm
from .config import Config

RELEASES = {"album", "song"}

# role text -> group, first match wins
ROLE_GROUPS = [
    ("executive producer", r"executive produc"),
    ("producer", r"produc|beats?\b|co-prod"),
    ("writer", r"writ|lyric|compos|songwrit|^music$"),
    ("engineer", r"engineer|mix|master|record(ing|ed)\b|edit"),
    ("instrument", r"guitar|bass|keyboard|key\b|drum|piano|organ|synth|percussion|string|horn|"
                   r"trumpet|sax|trombone|flute|violin|viola|cello|turntabl|scratch|congas?|"
                   r"vibraphone|kalimba|harmonica|banjo|clavinet|rhodes|programming|talk ?box|"
                   r"instrument|sampl"),
    ("vocals", r"vocal|rap|perform|sing|featur|verse|hook|chorus|lead|mc\b"),
    ("art", r"art|design|photo|layout|illustrat"),
]

LIST_TEMPLATES = r"hlist|flatlist|plainlist|ubl|unbulleted list|flat list|plain list"


def role_group(role: str) -> str:
    for group, pat in ROLE_GROUPS:
        if re.search(pat, role, re.I):
            return group
    return "other"


# --- wikitext helpers ---------------------------------------------------------

def strip_noise(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    return html.unescape(text).replace(" ", " ")   # &ndash; -> –, &nbsp; -> space


def find_templates(text: str, names: str) -> list[str]:
    """Bodies of every {{name ...}} template (balanced braces), name matched
    case-insensitively against the regex alternatives in `names`."""
    out = []
    for m in re.finditer(r"\{\{\s*(?:" + names + r")\s*[|\n}]", text, re.I):
        depth, i = 0, m.start()
        while i < len(text) - 1:
            if text.startswith("{{", i):
                depth += 1
                i += 2
            elif text.startswith("}}", i):
                depth -= 1
                i += 2
                if depth == 0:
                    out.append(text[m.start() + 2:i - 2])
                    break
            else:
                i += 1
    return out


def split_top(text: str, sep: str = "|") -> list[str]:
    """Split on sep outside [[...]] and {{...}}."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(text):
        two = text[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1
            cur.append(two)
            i += 2
            continue
        if two in ("]]", "}}"):
            depth -= 1
            cur.append(two)
            i += 2
            continue
        if text[i] == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(text[i])
        i += 1
    parts.append("".join(cur))
    return parts


def template_params(body: str) -> dict[str, str]:
    params = {}
    for part in split_top(body)[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            params[k.strip().lower()] = v.strip()
    return params


def unlist(text: str) -> str:
    """{{hlist|A|B}} -> "A\nB"; {{small|x}} and similar one-arg wrappers keep
    their argument; any other template is dropped."""
    for _ in range(3):  # nested templates, innermost first
        def repl(m):
            parts = split_top(m.group(1))
            name = parts[0].strip().lower()
            if re.fullmatch(LIST_TEMPLATES, name):
                return "\n".join(p for p in parts[1:] if "=" not in p.split("[[")[0])
            if name in ("'-", "'"):
                return "'"
            if len(parts) == 2 and "=" not in parts[1]:
                return parts[1]
            return ""
        text = re.sub(r"\{\{((?:(?!\{\{|\}\}).)*)\}\}", repl, text, flags=re.S)
    return text


def plain(text: str) -> str:
    """Wikilinks to their text, quotes and HTML removed."""
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(text.split()).strip(' "')  # keep apostrophes: Frontin', Lil' Kim


def protect(text: str) -> tuple[str, list[str]]:
    """Replace [[links]] with placeholders, so splitting on commas or
    removing "(notes)" never cuts inside "[[Earth, Wind & Fire]]" or
    "[[George Clinton (funk musician)|George Clinton]]"."""
    links: list[str] = []

    def keep(m):
        links.append(m.group(0))
        return f"\x00{len(links) - 1}\x00"
    return re.sub(r"\[\[.*?\]\]", keep, text), links


def restore(text: str, links: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: links[int(m.group(1))], text)


NOTE = re.compile(r"\(([^)]*)\)|<small>(.*?)</small>")
SUFFIX = re.compile(r"(?:Jr|Sr)\.?|II|III|IV", re.I)


def drop_notes(text: str) -> tuple[str, str]:
    """(text without parenthetical/<small> notes, the notes), links intact."""
    t, links = protect(text)
    notes = " ".join(a or b for a, b in NOTE.findall(t))
    return restore(NOTE.sub("", t), links), restore(notes, links)


def names(value: str) -> list[tuple[str, str | None, str]]:
    """Split a credit field into (raw name, link target or None, note).
    Separators: list templates, <br>, newlines, bullets, commas, " and ".
    A note is what sat in parentheses or <small>: "(co.)", "(tracks 1-3)"."""
    value = unlist(strip_noise(value))
    value = re.sub(r"<br\s*/?>|\n\s*\*|^\s*\*", "\n", value)
    value, links = protect(value)
    out: list[tuple[str, str | None, str]] = []
    for piece in re.split(r"\n|,|;|\s+and\s+", value):
        piece, note = drop_notes(restore(piece, links))
        link = re.search(r"\[\[([^|\]#]+)(?:\|([^\]]*))?\]\]", piece)
        raw = plain(piece)
        if raw.lower().startswith("featuring "):
            raw = raw[10:]
        if SUFFIX.fullmatch(raw) and out:       # "Sean Combs, Jr." was split on the comma
            prev = out[-1]
            out[-1] = (f"{prev[0]} {raw}", prev[1], prev[2])
            continue
        if not raw or len(raw) > 60 or raw.lower() in ("etc", "uncredited", "various"):
            continue
        out.append((raw, link.group(1).strip() if link else None, note.strip()))
    return out


# --- parsers ----------------------------------------------------------------

def parse_track_listings(text: str) -> tuple[list[dict], list[dict]]:
    """(tracks, credits) from every track listing template on the page."""
    tracks, credits = [], []
    bodies = find_templates(text, r"track ?listing|tracklist")
    for list_no, body in enumerate(bodies, 1):
        p = template_params(body)
        extra_is_producer = bool(re.search(r"produc", p.get("extra_column", ""), re.I))
        nums = sorted({int(m.group(1)) for k in p for m in [re.fullmatch(r"title(\d+)", k)] if m})
        for n in nums:
            title_raw = strip_noise(p.get(f"title{n}", ""))
            title = plain(unlist(title_raw)).strip('"')
            note = strip_noise(p.get(f"note{n}", ""))
            feat = []
            fm = re.search(r"(?:featuring|feat\.|ft\.)\s+(.*)", note, re.I | re.S)
            if fm:
                feat = names(fm.group(1))
            tracks.append({"list_no": list_no, "num": n, "title": title,
                           "featuring": ", ".join(r for r, _, _ in feat),
                           "length": plain(p.get(f"length{n}", ""))})
            fields = [("writer", p.get(f"writer{n}", "")), ("lyrics", p.get(f"lyrics{n}", "")),
                      ("music", p.get(f"music{n}", "")), ("featured artist", None)]
            if extra_is_producer:
                fields.append(("producer", p.get(f"extra{n}", "")))
            for role, val in fields:
                entries = feat if role == "featured artist" else names(val or "")
                for raw, link, nnote in entries:
                    r = role
                    if role == "producer" and re.search(r"\bco\b|co-|additional", nnote, re.I):
                        r = "co-producer" if "co" in nnote.lower() else "additional producer"
                    credits.append({"list_no": list_no, "track_num": n, "track_title": title,
                                    "person_raw": raw, "link": link, "role": r,
                                    "scope": nnote, "source": "track listing"})
    return tracks, credits


def parse_infobox(text: str) -> list[dict]:
    """Producer and writer fields of the song/single/album infobox. Song
    pages often have no track listing or personnel list; this is where their
    credits are ("Hot in Herre": producer The Neptunes)."""
    credits = []
    for body in find_templates(text, r"infobox (?:song|single|album)")[:1]:
        p = template_params(body)
        for field, role in (("producer", "producer"), ("writer", "writer"),
                            ("lyricist", "writer"), ("composer", "writer")):
            for raw, link, note in names(p.get(field, "")):
                credits.append({"list_no": None, "track_num": None, "track_title": None,
                                "person_raw": raw, "link": link, "role": role,
                                "scope": note, "source": "infobox"})
    return credits


def personnel_section(text: str) -> str:
    m = re.search(r"^(==+)\s*(personnel|credits(?: and personnel)?|personnel and credits)\s*\1\s*$",
                  text, re.I | re.M)
    if not m:
        return ""
    level = len(m.group(1))
    rest = text[m.end():]
    end = re.search(r"^={2,%d}[^=].*?=+\s*$" % level, rest, re.M)
    return rest[:end.start()] if end else rest


DASH = re.compile(r"\s*[–—]\s*|\s+-\s+")


def parse_personnel(text: str) -> list[dict]:
    credits = []
    section = unlist(strip_noise(personnel_section(text)))
    for line in re.findall(r"^\*+\s*(.+)$", section, re.M):
        body, scope = drop_notes(line)
        d = DASH.search(body)
        if d:                                   # "Name – role, role"
            people, roles = [body[:d.start()]], body[d.end():]
            # "Producer – Timbaland": the role came first
            if ("[[" not in people[0] and role_group(plain(people[0])) != "other"
                    and ("[[" in roles or role_group(plain(roles)) == "other")):
                people, roles = [roles], people[0]
        elif ":" in plain(body):                 # "Role: Name, Name"
            roles, rest = plain_split_colon(body)
            people = [rest]
        else:
            continue
        role_list = [r for r in (plain(x).lower() for x in re.split(r",|;|/|\s+and\s+", roles)) if r]
        for person_text in people:
            for raw, link, note in names(person_text):
                for role in role_list or ["credited"]:
                    credits.append({"list_no": None, "track_num": None, "track_title": None,
                                    "person_raw": raw, "link": link, "role": role,
                                    "scope": (scope + " " + note).strip(), "source": "personnel"})
    return credits


def plain_split_colon(body: str) -> tuple[str, str]:
    """Split "Role: names" on the first colon outside a wikilink."""
    depth = 0
    for i, ch in enumerate(body):
        if body.startswith("[[", i):
            depth += 1
        elif body.startswith("]]", i):
            depth -= 1
        elif ch == ":" and depth == 0:
            return body[:i], body[i + 1:]
    return body, ""


# --- names --------------------------------------------------------------------

class NameResolver:
    """Map a credit to a canonical person: link target through Wikipedia
    redirects, or an unlinked name through corpus titles and aliases."""

    def __init__(self, titles: set[str], redirects: dict[str, list[str]], aliases: dict[str, str]):
        self.by_redirect = {src: dst for dst, srcs in redirects.items() for src in srcs}
        self.by_norm = {norm(display_name(t)): t for t in titles}
        self.aliases = aliases

    def __call__(self, raw: str, link: str | None) -> str:
        if link:
            target = link[0].upper() + link[1:]
            target = self.by_redirect.get(target, target)
            return display_name(self.by_norm.get(norm(display_name(target)), target))
        n = norm(raw)
        if n in self.by_norm:
            return display_name(self.by_norm[n])
        if n in self.aliases:
            return display_name(self.aliases[n])
        return raw


# --- build --------------------------------------------------------------------

SCHEMA = """
DROP TABLE IF EXISTS releases; DROP TABLE IF EXISTS tracks; DROP TABLE IF EXISTS credits;
CREATE TABLE releases (title TEXT PRIMARY KEY, page_type TEXT, year INTEGER,
                       artists TEXT, url TEXT);
CREATE TABLE tracks (release TEXT, list_no INTEGER, num INTEGER, title TEXT,
                     featuring TEXT, length TEXT);
CREATE TABLE credits (release TEXT, list_no INTEGER, track_num INTEGER, track_title TEXT,
                      person TEXT, person_raw TEXT, role TEXT, role_group TEXT,
                      scope TEXT, source TEXT);
CREATE INDEX credits_person ON credits(person COLLATE NOCASE);
CREATE INDEX credits_release ON credits(release);
CREATE INDEX tracks_title ON tracks(title COLLATE NOCASE);
"""


def fetch(cfg: Config, titles: list[str], refresh: bool = False) -> dict[str, str]:
    """Wikitext for titles, from the cache when present."""
    from .cache import Cache
    cache = Cache(cfg.cache_path)
    have = {} if refresh else {t: x for t, x in cache.db.execute("SELECT title, text FROM wikitext")}
    todo = [t for t in titles if t not in have]
    if todo:
        from .wiki import Wiki
        wiki = Wiki()
        print(f"Fetching wikitext for {len(todo)} pages")
        got = wiki.wikitext(todo)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with cache.db:
            cache.db.executemany("INSERT OR REPLACE INTO wikitext VALUES (?, ?, ?, ?)",
                                 [(t, r, x, now) for t, (r, x) in got.items()])
        have.update({t: x for t, (_, x) in got.items()})
        print(f"  {len(got)} fetched in {wiki.requests} requests")
    return {t: have[t] for t in titles if t in have}


def build(cfg: Config, refresh: bool = False) -> None:
    from .aliases import load as load_aliases
    with cfg.pages_path.open(encoding="utf-8") as f:
        pages = [json.loads(line) for line in f if line.strip()]
    releases = [p for p in pages if p.get("page_type") in RELEASES]
    texts = fetch(cfg, [p["title"] for p in releases], refresh)
    raw_redirects = cfg.data_dir / "redirects.json"
    redirects = json.loads(raw_redirects.read_text(encoding="utf-8")) if raw_redirects.exists() else {}
    resolve = NameResolver({p["title"] for p in pages}, redirects, load_aliases(cfg))

    db = sqlite3.connect(cfg.credits_path)
    db.executescript(SCHEMA)
    n_tracks = n_credits = with_credits = 0
    with db:
        for p in releases:
            db.execute("INSERT INTO releases VALUES (?, ?, ?, ?, ?)",
                       (p["title"], p["page_type"], p.get("year"),
                        ", ".join(p.get("artists") or []), p.get("url")))
            text = texts.get(p["title"])
            if not text:
                continue
            tracks, credits = parse_track_listings(text)
            credits += parse_personnel(text) + parse_infobox(text)
            db.executemany("INSERT INTO tracks VALUES (?, ?, ?, ?, ?, ?)",
                           [(p["title"], t["list_no"], t["num"], t["title"], t["featuring"], t["length"])
                            for t in tracks])
            rows = {}
            resolved = [resolve(c["person_raw"], c["link"]) for c in credits]
            # Writer fields name people in full once, then by surname
            # ("Shawn Carter ... Carter"): map an unlinked one-word name to the
            # page's only full name ending in that word.
            by_last: dict[str, set[str]] = {}
            for c, person in zip(credits, resolved):
                for full in (person, c["person_raw"]):   # "[[Jay-Z|Shawn Carter]]": Carter -> Jay-Z
                    if " " in full:
                        by_last.setdefault(full.split()[-1].lower(), set()).add(person)
            for c, person in zip(credits, resolved):
                if not c["link"] and person == c["person_raw"] and " " not in person:
                    full = by_last.get(person.lower(), set())
                    if len(full) == 1:
                        person = next(iter(full))
                key = (c["list_no"], c["track_num"], person.lower(), c["role"], c["source"])
                rows.setdefault(key, (p["title"], c["list_no"], c["track_num"], c["track_title"],
                                      person, c["person_raw"], c["role"], role_group(c["role"]),
                                      c["scope"], c["source"]))
            db.executemany("INSERT INTO credits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows.values())
            n_tracks += len(tracks)
            n_credits += len(rows)
            with_credits += bool(rows)
    print(f"{len(releases)} releases ({len(texts)} with wikitext), {with_credits} with credits; "
          f"{n_tracks} tracks, {n_credits} credits. Wrote {cfg.credits_path}")


# --- queries ------------------------------------------------------------------

def connect(cfg: Config) -> sqlite3.Connection | None:
    if not cfg.credits_path.exists():
        return None
    db = sqlite3.connect(cfg.credits_path)
    db.row_factory = sqlite3.Row
    return db


ALL_GROUPS = [g for g, _ in ROLE_GROUPS] + ["other"]


def _groups(intents: list[str]) -> list[str]:
    g = [i for i in intents if i != "any"]
    return g or ALL_GROUPS


def _fmt_rows(rows) -> str:
    """Release-wide credits first, then one line per track.

    Track by track, not person by person: listed per person, the model had
    to search each person's track list to say who did a track, and it
    misattributed tracks (D38)."""
    whole: dict[str, list] = {}
    scoped: dict[str, list] = {}
    # One line per song: a title that repeats in another track listing
    # (deluxe edition, bonus disc) is merged into its first appearance. Any
    # marker for "other listing" ("list 3", "second listing", "another
    # listing") was read by the model as a separate citation number.
    tracks: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: (r["list_no"] or 0, r["track_num"] or 0)):
        if r["track_num"] is not None:
            key = (r["track_title"] or "").lower() or f'{r["list_no"]}:{r["track_num"]}'
            t = tracks.setdefault(key, {"num": r["track_num"], "title": r["track_title"],
                                        "order": len(tracks), "people": {}})
            t["people"].setdefault(r["person"], []).append(r["role"])
        elif r["scope"]:
            scoped.setdefault(r["person"], []).append(f'{r["role"]} ({r["scope"]})')
        else:
            whole.setdefault(r["person"], []).append(r["role"])
    fmt = lambda d: "; ".join(f"{p}: {', '.join(dict.fromkeys(rs))}" for p, rs in d.items())
    lines = []
    if whole:
        lines.append("Whole release (personnel section, infobox): " + fmt(whole))
    if scoped:
        lines.append("Specific parts: " + fmt(scoped))
    if tracks:
        lines.append("Track by track:")
        for t in sorted(tracks.values(), key=lambda t: t["order"]):
            lines.append(f'{t["num"]}. "{t["title"]}": {fmt(t["people"])}')
    return "\n".join(lines)


def _source(title: str, section: str, url: str | None, text: str) -> dict:
    return {"id": f"credits:{title}:{section}", "text": text[:3000],
            "metadata": {"title": title, "section": section, "url": url or "", "kind": "credits"}}


def facts(db: sqlite3.Connection, route) -> list[dict]:
    """Database facts for a routed question, as citable sources."""
    groups = _groups(route.intents)
    marks = ",".join("?" * len(groups))
    url = lambda t: (db.execute("SELECT url FROM releases WHERE title = ?", (t,)).fetchone() or [None])[0]
    out = []
    targets = [(t, "release") for t in route.releases] + [(t, "track") for t in route.tracks]
    for name, kind in targets:
        if kind == "release":
            rows = db.execute(f"SELECT * FROM credits WHERE release = ? AND role_group IN ({marks}) "
                              f"ORDER BY list_no, track_num", (name, *groups)).fetchall()
            if rows:
                out.append(_source(name, "Credits (track listing, personnel, infobox)", url(name),
                                   f"Credits for {name} ({', '.join(groups)}):\n{_fmt_rows(rows)}"))
            kind_row = db.execute("SELECT page_type FROM releases WHERE title = ?", (name,)).fetchone()
            if kind_row and kind_row[0] == "album":
                continue       # an album's title track elsewhere is a different question
            title = display_name(name)
        else:
            title = name
        # A song or track also appears in album track listings
        by_album = db.execute(f"SELECT * FROM credits WHERE track_title = ? COLLATE NOCASE "
                              f"AND role_group IN ({marks}) AND release != ? ORDER BY release",
                              (title, *groups, name)).fetchall()
        albums: dict[str, list] = {}
        for r in by_album:
            albums.setdefault(r["release"], []).append(r)
        for album, rows in list(albums.items())[:3]:
            out.append(_source(album, f'Track listing: "{title}"', url(album),
                               f'Credits for "{title}" on {album}:\n{_fmt_rows(rows)}'))
    if not targets and route.people:
        if len(route.people) == 1:
            person = route.people[0]
            rows = db.execute(
                f"SELECT c.release, r.year, GROUP_CONCAT(DISTINCT c.role) AS roles, "
                f"COUNT(DISTINCT c.track_num) AS tracks FROM credits c JOIN releases r ON r.title = c.release "
                f"WHERE c.person = ? COLLATE NOCASE AND c.role_group IN ({marks}) "
                f"GROUP BY c.release ORDER BY r.year, c.release", (person, *groups)).fetchall()
            if rows:
                lines = [f"- {r['release']} ({r['year'] or 'year unknown'}): {r['roles']}"
                         + (f", {r['tracks']} track(s)" if r["tracks"] else "") for r in rows]
                out.append(_source(person, f"Credited releases ({', '.join(groups)})", None,
                                   f"Releases crediting {person} ({', '.join(groups)}), "
                                   f"{len(rows)} found:\n" + "\n".join(lines)))
        else:
            sets = []
            for person in route.people:
                sets.append({r[0] for r in db.execute(
                    f"SELECT DISTINCT release FROM credits WHERE person = ? COLLATE NOCASE "
                    f"AND role_group IN ({marks})", (person, *groups))})
            both = sorted(set.intersection(*sets))
            names_ = " and ".join(route.people)
            text = (f"Releases crediting both {names_} ({', '.join(groups)}), {len(both)} found:\n"
                    + "\n".join(f"- {t}" for t in both)) if both else \
                f"No release in the database credits both {names_} ({', '.join(groups)})."
            out.append(_source(names_, "Shared credits", None, text))
    return out
