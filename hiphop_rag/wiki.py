"""Minimal MediaWiki API client: links, categories and plain-text extracts."""
import time

import requests

API = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks every client for a descriptive User-Agent with contact info.
# Requests with a generic UA can be throttled or blocked. Put your email here.
USER_AGENT = "hiphop-rag/0.1 (personal learning project; contact: YOUR_EMAIL_HERE)"


class Wiki:
    def __init__(self, delay: float = 0.1):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay = delay

    def _request(self, params: dict) -> dict:
        params = {"action": "query", "format": "json", "formatversion": "2",
                  "maxlag": "5", **params}
        for attempt in range(5):
            r = self.session.get(API, params=params, timeout=30)
            if r.status_code == 429 or "maxlag" in r.text[:200]:
                wait = int(r.headers.get("Retry-After", 5 * (attempt + 1)))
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

    def links(self, title: str) -> tuple[str | None, list[str]]:
        """Article links (namespace 0) on a page. Returns (resolved title, links)."""
        resolved, out = None, []
        for data in self._query_all({"titles": title, "prop": "links",
                                     "plnamespace": "0", "pllimit": "max",
                                     "redirects": "1"}):
            for page in data["query"]["pages"]:
                if page.get("missing"):
                    return None, []
                resolved = page["title"]
                out.extend(link["title"] for link in page.get("links", []))
        return resolved, out

    def categories(self, titles: list[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
        """Visible categories for each title, keyed by the resolved title.

        Also returns {requested title: resolved title} for titles that were
        normalized or redirected (e.g. "Jay Dee" -> "J Dilla")."""
        result: dict[str, list[str]] = {}
        resolved: dict[str, str] = {}
        for i in range(0, len(titles), 50):  # API limit: 50 titles per request
            batch = titles[i:i + 50]
            for data in self._query_all({"titles": "|".join(batch),
                                         "prop": "categories", "clshow": "!hidden",
                                         "cllimit": "max", "redirects": "1"}):
                q = data["query"]
                for key in ("normalized", "redirects"):
                    for r in q.get(key, []):
                        resolved[r["from"]] = r["to"]
                for page in q["pages"]:
                    if page.get("missing"):
                        continue
                    cats = result.setdefault(page["title"], [])
                    cats.extend(c["title"].removeprefix("Category:")
                                for c in page.get("categories", []))
        # Collapse chains like normalized -> redirect into one hop
        for src in list(resolved):
            dst = resolved[src]
            for _ in range(5):  # guard against redirect loops
                if dst not in resolved or resolved[dst] == dst:
                    break
                dst = resolved[dst]
            resolved[src] = dst
        return result, resolved

    def extract(self, title: str) -> dict | None:
        """Full plain-text article with '== Heading ==' section markers kept."""
        data = self._request({"titles": title, "prop": "extracts|info",
                              "explaintext": "1", "exsectionformat": "wiki",
                              "inprop": "url", "redirects": "1"})
        page = data["query"]["pages"][0]
        if page.get("missing") or not page.get("extract"):
            return None
        return {"title": page["title"], "url": page["fullurl"],
                "text": page["extract"]}
