"""Minimal MediaWiki API client: links, categories and plain-text extracts.

Every method also reports each page's latest revision id, so a cache can tell
whether its copy is still current (see cache.py)."""
import os
import time

import requests

API = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks every client for a descriptive User-Agent with contact info.
# Requests with a generic UA can be throttled or blocked. The email comes from
# the WikiEmail environment variable so it never lands in the git history.
USER_AGENT_TEMPLATE = "hiphop-rag/0.1 (personal learning project; contact: {email})"


class Wiki:
    def __init__(self, delay: float = 0.1):
        email = os.getenv("WikiEmail")
        if not email:
            raise SystemExit("Set the WikiEmail environment variable to your contact email "
                             "(Wikimedia requires contact info in the User-Agent).")
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT_TEMPLATE.format(email=email)
        self.delay = delay
        self.requests = 0  # HTTP requests made, for measuring cache savings

    def _request(self, params: dict) -> dict:
        params = {"action": "query", "format": "json", "formatversion": "2",
                  "maxlag": "5", **params}
        for attempt in range(5):
            r = self.session.get(API, params=params, timeout=30)
            self.requests += 1
            if r.status_code == 429 or "maxlag" in r.text[:200]:
                wait = int(r.headers.get("Retry-After", 5 * (attempt + 1)))
                print(f"  throttled, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            time.sleep(self.delay)
            return r.json()
        raise RuntimeError(f"Gave up after retries: {params}")

    def _query_all(self, params: dict):
        """Yield every page of a query, following 'continue' tokens."""
        cont: dict = {}
        while True:
            data = self._request({**params, **cont})
            yield data
            if "continue" not in data:
                return
            cont = data["continue"]

    def links(self, title: str) -> tuple[str | None, list[str], int | None]:
        """Article links (namespace 0) on a page: (resolved title, links, revid)."""
        resolved, out, revid = None, [], None
        for data in self._query_all({"titles": title, "prop": "links|info",
                                     "plnamespace": "0", "pllimit": "max",
                                     "redirects": "1"}):
            for page in data["query"]["pages"]:
                if page.get("missing"):
                    return None, [], None
                resolved = page["title"]
                revid = page.get("lastrevid", revid)
                out.extend(link["title"] for link in page.get("links", []))
        return resolved, out, revid

    def members(self, category: str) -> tuple[list[str], list[str]]:
        """A category's articles and subcategories: (pages, subcategories).
        A category that doesn't exist gives ([], [])."""
        pages, subcats = [], []
        for data in self._query_all({"list": "categorymembers", "cmtitle": category,
                                     "cmtype": "page|subcat", "cmnamespace": "0|14",
                                     "cmlimit": "max"}):
            for m in data["query"]["categorymembers"]:
                (subcats if m["ns"] == 14 else pages).append(m["title"])
        return pages, subcats

    def categories(self, titles: list[str]
                   ) -> tuple[dict[str, list[str]], dict[str, str], dict[str, int]]:
        """Visible categories for each title, keyed by the resolved title.

        Also returns {requested title: resolved title} for titles that were
        normalized or redirected (e.g. "Jay Dee" -> "J Dilla"), and
        {resolved title: revid}. Missing pages are absent from both dicts."""
        result: dict[str, list[str]] = {}
        resolved: dict[str, str] = {}
        revids: dict[str, int] = {}
        for i in range(0, len(titles), 50):  # API limit: 50 titles per request
            if i % 500 == 0:
                print(f"  categories: {i}/{len(titles)}", flush=True)
            batch = titles[i:i + 50]
            for data in self._query_all({"titles": "|".join(batch),
                                         "prop": "categories|info", "clshow": "!hidden",
                                         "cllimit": "max", "redirects": "1"}):
                q = data["query"]
                for key in ("normalized", "redirects"):
                    for r in q.get(key, []):
                        resolved[r["from"]] = r["to"]
                for page in q["pages"]:
                    if page.get("missing"):
                        continue
                    if "lastrevid" in page:
                        revids[page["title"]] = page["lastrevid"]
                    cats = result.setdefault(page["title"], [])
                    cats.extend(c["title"].removeprefix("Category:")
                                for c in page.get("categories", []))
        # Continuation responses can repeat a page's categories; dedupe, keep order.
        result = {t: list(dict.fromkeys(c)) for t, c in result.items()}
        return result, _collapse(resolved), revids

    def revisions(self, titles: list[str]) -> tuple[dict[str, int], dict[str, str]]:
        """Latest revision id per resolved title, 50 titles per request.

        The cheap freshness check: one request answers for 50 pages, where
        re-downloading them would take 50 extract requests."""
        revids: dict[str, int] = {}
        resolved: dict[str, str] = {}
        for i in range(0, len(titles), 50):
            data = self._request({"titles": "|".join(titles[i:i + 50]),
                                  "prop": "info", "redirects": "1"})
            q = data["query"]
            for key in ("normalized", "redirects"):
                for r in q.get(key, []):
                    resolved[r["from"]] = r["to"]
            for page in q["pages"]:
                if not page.get("missing") and "lastrevid" in page:
                    revids[page["title"]] = page["lastrevid"]
        return revids, _collapse(resolved)

    def redirects(self, titles: list[str]) -> dict[str, list[str]]:
        """Titles that redirect to each page (article namespace only), e.g.
        "J Dilla" <- ["Jay Dee", "James Dewitt Yancey", ...]."""
        out: dict[str, list[str]] = {}
        for i in range(0, len(titles), 50):
            if i % 500 == 0:
                print(f"  redirects: {i}/{len(titles)}", flush=True)
            for data in self._query_all({"titles": "|".join(titles[i:i + 50]),
                                         "prop": "redirects", "rdnamespace": "0",
                                         "rdlimit": "max"}):
                for page in data["query"]["pages"]:
                    if page.get("missing"):
                        continue
                    out.setdefault(page["title"], []).extend(
                        r["title"] for r in page.get("redirects", []))
        return {t: list(dict.fromkeys(r)) for t, r in out.items()}

    def wikitext(self, titles: list[str]) -> dict[str, tuple[int, str]]:
        """Article source (wikitext) per resolved title: {title: (revid, text)}.
        The plain-text extracts drop lists inside templates and column
        layouts, which is where many Personnel sections live; the source
        still has them."""
        out: dict[str, tuple[int, str]] = {}
        for i in range(0, len(titles), 50):
            if i % 500 == 0:
                print(f"  wikitext: {i}/{len(titles)}", flush=True)
            for data in self._query_all({"titles": "|".join(titles[i:i + 50]),
                                         "prop": "revisions", "rvprop": "content|ids",
                                         "rvslots": "main", "redirects": "1"}):
                for page in data["query"]["pages"]:
                    revs = page.get("revisions")
                    if page.get("missing") or not revs:
                        continue  # absent here: content may come in a continuation
                    out[page["title"]] = (revs[0]["revid"],
                                          revs[0]["slots"]["main"]["content"])
        return out

    def extract(self, title: str) -> dict | None:
        """Full plain-text article with '== Heading ==' section markers kept."""
        data = self._request({"titles": title, "prop": "extracts|info",
                              "explaintext": "1", "exsectionformat": "wiki",
                              "inprop": "url", "redirects": "1"})
        page = data["query"]["pages"][0]
        if page.get("missing") or not page.get("extract"):
            return None
        return {"title": page["title"], "url": page["fullurl"],
                "text": page["extract"], "revid": page.get("lastrevid")}


def _collapse(resolved: dict[str, str]) -> dict[str, str]:
    """Collapse chains like normalized -> redirect into one hop."""
    for src in list(resolved):
        dst = resolved[src]
        for _ in range(5):  # guard against redirect loops
            if dst not in resolved or resolved[dst] == dst:
                break
            dst = resolved[dst]
        resolved[src] = dst
    return resolved
