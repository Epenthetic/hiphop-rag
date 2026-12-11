"""Local SQLite cache of everything fetched from Wikipedia.

Each page row holds its categories, links and extract together with the
revision id they came from. By default a cached value is trusted, so a
repeated ingest makes no requests for pages it already has. With
refresh=True, CachedWiki first asks Wikipedia for the current revision ids
(one request per 50 titles) and drops only the rows whose page changed.

CachedWiki has the same methods and return shapes as the old Wiki client,
so ingest code doesn't need to know whether it is talking to the cache.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    title      TEXT PRIMARY KEY,  -- resolved (canonical) title
    revid      INTEGER,           -- revision the cached fields came from
    categories TEXT,              -- JSON list, NULL = not fetched
    links      TEXT,              -- JSON list, NULL = not fetched
    url        TEXT,
    text       TEXT,              -- NULL = not fetched
    no_text    INTEGER DEFAULT 0, -- 1 = page has no extract
    fetched_at TEXT
);
-- Article source, for parsing credits (credits.py). Kept apart from pages so
-- a newer revision here never invalidates the corpus row.
CREATE TABLE IF NOT EXISTS wikitext (
    title      TEXT PRIMARY KEY,
    revid      INTEGER,
    text       TEXT,
    fetched_at TEXT
);
-- Category listings (JSON lists), for the second ingest hop.
CREATE TABLE IF NOT EXISTS members (
    category   TEXT PRIMARY KEY,
    pages      TEXT,
    subcats    TEXT,
    fetched_at TEXT
);
-- Requested title -> resolved title. dst NULL marks a missing page, so it
-- isn't asked for again.
CREATE TABLE IF NOT EXISTS titles (
    src TEXT PRIMARY KEY,
    dst TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    # Title resolution -------------------------------------------------
    def lookup(self, src: str) -> tuple[bool, str | None]:
        """(known, resolved). known=False means the title was never resolved."""
        row = self.db.execute("SELECT dst FROM titles WHERE src = ?", (src,)).fetchone()
        return (False, None) if row is None else (True, row[0])

    def set_titles(self, mapping: dict[str, str | None]) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO titles VALUES (?, ?)",
                                mapping.items())

    # Page fields ------------------------------------------------------
    def get(self, title: str, field: str):
        row = self.db.execute(f"SELECT {field} FROM pages WHERE title = ?",
                              (title,)).fetchone()
        return None if row is None else row[0]

    def revid(self, title: str) -> int | None:
        return self.get(title, "revid")

    def put(self, title: str, revid: int | None, **fields) -> None:
        """Store fields for a page. A new revid invalidates the other fields."""
        old = self.revid(title)
        with self.db:
            if old is not None and revid is not None and old != revid:
                self.db.execute("DELETE FROM pages WHERE title = ?", (title,))
            self.db.execute("INSERT OR IGNORE INTO pages (title) VALUES (?)", (title,))
            sets = ", ".join(f"{k} = ?" for k in fields)
            self.db.execute(
                f"UPDATE pages SET {sets}, revid = COALESCE(?, revid), fetched_at = ? "
                f"WHERE title = ?", (*fields.values(), revid, _now(), title))

    def invalidate(self, titles: list[str]) -> None:
        with self.db:
            self.db.executemany("DELETE FROM pages WHERE title = ?", [(t,) for t in titles])

    def stats(self) -> dict:
        q = lambda sql: self.db.execute(sql).fetchone()[0]
        return {"pages": q("SELECT COUNT(*) FROM pages"),
                "with_categories": q("SELECT COUNT(*) FROM pages WHERE categories IS NOT NULL"),
                "with_text": q("SELECT COUNT(*) FROM pages WHERE text IS NOT NULL"),
                "titles": q("SELECT COUNT(*) FROM titles")}


class CachedWiki:
    def __init__(self, wiki, cache: Cache, refresh: bool = False):
        self.wiki = wiki
        self.cache = cache
        self.refresh = refresh
        self._checked: set[str] = set()  # titles revalidated in this run

    def _revalidate(self, titles: list[str]) -> None:
        """With refresh on: drop cached pages whose revision changed."""
        todo = [t for t in titles if t not in self._checked]
        if not self.refresh or not todo:
            return
        revids, resolved = self.wiki.revisions(todo)
        changed = []
        for t in todo:
            dst = resolved.get(t, t)
            self._checked.update((t, dst))
            old = self.cache.revid(dst)
            if old is not None and revids.get(dst) != old:
                changed.append(dst)
        self.cache.set_titles({t: (resolved.get(t, t) if resolved.get(t, t) in revids else None)
                               for t in todo})
        self.cache.invalidate(changed)
        if changed:
            print(f"  {len(changed)} cached pages changed on Wikipedia; refetching them")

    def links(self, title: str) -> tuple[str | None, list[str]]:
        self._revalidate([title])
        known, dst = self.cache.lookup(title)
        if known:
            if dst is None:
                return None, []
            if (cached := self.cache.get(dst, "links")) is not None:
                return dst, json.loads(cached)
        resolved, links, revid = self.wiki.links(title)
        self.cache.set_titles({title: resolved})
        if resolved:
            self.cache.put(resolved, revid, links=json.dumps(links))
        return resolved, links

    def categories(self, titles: list[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
        self._revalidate(titles)
        result: dict[str, list[str]] = {}
        resolved: dict[str, str] = {}
        todo = []
        for t in titles:
            known, dst = self.cache.lookup(t)
            if known and dst is None:
                continue  # missing page
            if known and (cached := self.cache.get(dst, "categories")) is not None:
                result[dst] = json.loads(cached)
                if dst != t:
                    resolved[t] = dst
            else:
                todo.append(t)
        if todo:
            print(f"  {len(titles) - len(todo)} cached, fetching categories for {len(todo)}")
        # Store in slices so an interrupted run keeps what it fetched.
        for i in range(0, len(todo), 500):
            batch = todo[i:i + 500]
            cats, res, revids = self.wiki.categories(batch)
            for title, c in cats.items():
                self.cache.put(title, revids.get(title), categories=json.dumps(c))
            mapping = {}
            for t in batch:
                dst = res.get(t, t)
                mapping[t] = dst if dst in cats else None
            self.cache.set_titles(mapping)
            result.update(cats)
            resolved.update({t: d for t, d in res.items() if d in cats})
        return result, resolved

    def members(self, category: str) -> tuple[list[str], list[str]]:
        """Category listing. Listings have no revision id, so --refresh
        refetches every one it is asked for."""
        row = self.cache.db.execute("SELECT pages, subcats FROM members WHERE category = ?",
                                    (category,)).fetchone()
        if row and not (self.refresh and category not in self._checked):
            return json.loads(row[0]), json.loads(row[1])
        pages, subcats = self.wiki.members(category)
        self._checked.add(category)
        with self.cache.db:
            self.cache.db.execute("INSERT OR REPLACE INTO members VALUES (?, ?, ?, ?)",
                                  (category, json.dumps(pages), json.dumps(subcats), _now()))
        return pages, subcats

    def wikitext(self, titles: list[str]) -> dict[str, str]:
        """Article source per resolved title, from the table credits.py also
        reads, so pages checked here aren't downloaded again there."""
        have = {}
        for i in range(0, len(titles), 500):
            part = titles[i:i + 500]
            have.update(self.cache.db.execute(
                f"SELECT title, text FROM wikitext WHERE title IN ({','.join('?' * len(part))})",
                part).fetchall())
        todo = [t for t in titles if t not in have]
        if todo:
            got = self.wiki.wikitext(todo)
            with self.cache.db:
                self.cache.db.executemany("INSERT OR REPLACE INTO wikitext VALUES (?, ?, ?, ?)",
                                          [(t, r, x, _now()) for t, (r, x) in got.items()])
            have.update({t: x for t, (_, x) in got.items()})
        return {t: have[t] for t in titles if t in have}

    def extract(self, title: str) -> dict | None:
        """title should already be resolved (it comes from categories())."""
        if self.cache.get(title, "no_text"):
            return None
        if (text := self.cache.get(title, "text")) is not None:
            return {"title": title, "url": self.cache.get(title, "url"), "text": text}
        page = self.wiki.extract(title)
        if page is None:
            self.cache.put(title, None, no_text=1)
            return None
        self.cache.put(page["title"], page.get("revid"), url=page["url"], text=page["text"])
        return {k: page[k] for k in ("title", "url", "text")}
