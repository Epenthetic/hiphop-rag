"""Alias expansion for queries, from Wikipedia redirects.

Wikipedia already maps old and alternate names to the current article with
redirects: "Jay Dee" -> J Dilla, "Puff Daddy" -> Sean Combs, "Mos Def" ->
Yasiin Bey. Using those instead of a hand-written list keeps the table
independent of the eval questions.

`build` fetches the redirects of every artist, producer and label page and
filters out the ones that would fire on ordinary text. `expand` appends the
article's name to a query that mentions one of its aliases, so both the
embedding and BM25 see the name the article uses.
"""
import json
import re
from collections import Counter

from .bm25 import tokenize
from .config import Config

PEOPLE = {"artist", "producer", "label"}
ORDINARY_SHARE = 0.15  # the router's rule for ordinary words (router.py)
MIN_CHARS = 4  # "Ye", "Hov", "Dre": too short to match safely


def display_name(title: str) -> str:
    """Article title without its disambiguator: "Lloyd (singer)" -> "Lloyd"."""
    return re.sub(r"\s*\([^)]*\)$", "", title)


def norm(text: str) -> str:
    return " ".join(tokenize(text))


WORD = re.compile(r"[A-Za-z0-9']+")


def case_counts(corpus) -> dict[str, list[int]]:
    """{word: [lowercase uses, capitalized uses]} in one pass over the corpus
    (a string, or an iterable of strings such as one per article). "baby" or
    "game" are mostly lowercase (ordinary words); "Diddy" or "Ludacris" never
    are. finditer, not findall: a list of every word in the corpus peaked at
    ~300 MB (D40)."""
    counts: dict[str, list[int]] = {}
    for text in [corpus] if isinstance(corpus, str) else corpus:
        for m in WORD.finditer(text):
            w = m.group()
            c = counts.setdefault(w.lower().replace("'", ""), [0, 0])
            c[0 if w[0].islower() else 1] += 1
    return counts


def phrase_counts(corpus, phrases: set[str]) -> dict[str, list[int]]:
    """{phrase: [all-lowercase uses, other uses]} for the multi-word phrases
    given, matched on WORD tokens. Only phrases whose words are each ordinary
    somewhere in the corpus are counted, to keep the n-gram scan small."""
    cases = case_counts(corpus)
    wanted = {tuple(p.split()) for p in phrases if " " in p
              and all((c := cases.get(w)) and c[0] for w in p.split())}
    sizes = {len(p) for p in wanted}
    counts: dict[str, list[int]] = {}
    for text in [corpus] if isinstance(corpus, str) else corpus:
        toks = [m.group() for m in WORD.finditer(text)]
        low = [t.lower().replace("'", "") for t in toks]
        for n in sizes:
            for i in range(len(low) - n + 1):
                if (key := tuple(low[i:i + n])) in wanted:
                    lower = all(t[0].islower() for t in toks[i:i + n])
                    counts.setdefault(" ".join(key), [0, 0])[0 if lower else 1] += 1
    return counts


def select(redirects: dict[str, list[str]], titles: set[str], corpus: str
           ) -> tuple[dict[str, str], Counter]:
    """{normalized alias: article title}, plus counts of why aliases were
    dropped. Rules, in order:
      same     the alias is the article's own name, re-spelled
      short    fewer than MIN_CHARS letters and digits
      title    the alias is itself an article in the corpus (another page
               whose title has no parenthetical disambiguator)
      word     a one-word alias that the corpus mostly uses as a lowercase word
      phrase   a longer alias that the corpus writes in lowercase, as a
               whole phrase, in at least ORDINARY_SHARE of its uses (R.
               Kelly's "It On" fired on "what album was it on?"; "Organized
               Noise" and "Large Pro" stay). The expansion runs on lowercased
               text, so capitals can't vouch for it the way they do in
               router.py.
      ambiguous  a one-word alias from a disambiguated redirect ("Drop (Ying
               Yang Twins song)"): Wikipedia itself marks the bare word as
               ambiguous. Title case in song names defeats the "word" check.
      clash    the alias redirects to more than one article here
    """
    dropped: Counter = Counter()
    found: dict[str, set[str]] = {}
    cases = case_counts(corpus)
    phrases = phrase_counts(corpus, {norm(display_name(s)) for v in redirects.values() for s in v})
    # Only titles without a disambiguator: "Diddy (song)" doesn't own the
    # bare name, and dropping "Diddy" -> Sean Combs for it was a loss (D44).
    norm_titles = {norm(t) for t in titles if display_name(t) == t}
    for title, sources in redirects.items():
        own = norm(display_name(title))
        for src in sources:
            alias = norm(display_name(src))
            if not alias or alias == own:
                dropped["same"] += 1
            elif len(alias.replace(" ", "")) < MIN_CHARS:
                dropped["short"] += 1
            elif alias in norm_titles:
                dropped["title"] += 1
            elif " " not in alias and (c := cases.get(alias)) and c[0] >= c[1]:
                dropped["word"] += 1
            elif " " in alias and (c := phrases.get(alias)) and c[0] >= ORDINARY_SHARE * sum(c):
                dropped["phrase"] += 1
            elif " " not in alias and src != display_name(src):
                dropped["ambiguous"] += 1
            else:
                found.setdefault(alias, set()).add(title)
    table = {}
    for alias, targets in found.items():
        if len(targets) > 1:
            dropped["clash"] += 1
        else:
            table[alias] = next(iter(targets))
    return table, dropped


def build(cfg: Config, wiki=None, refresh: bool = False) -> None:
    """Fetch redirects once (kept in data/redirects.json), then select."""
    with cfg.pages_path.open(encoding="utf-8") as f:
        pages = [json.loads(line) for line in f if line.strip()]
    people = [p["title"] for p in pages if p.get("page_type") in PEOPLE]
    raw = cfg.data_dir / "redirects.json"
    requests = 0
    if raw.exists() and not refresh:
        redirects = json.loads(raw.read_text(encoding="utf-8"))
        print(f"Using cached redirects in {raw} (--refresh to refetch)")
    else:
        from .wiki import Wiki
        wiki = wiki or Wiki()
        print(f"Fetching redirects for {len(people)} artist, producer and label pages")
        redirects = wiki.redirects(people)
        raw.write_text(json.dumps(redirects, ensure_ascii=False), encoding="utf-8")
        requests = wiki.requests
    corpus = [p["text"] for p in pages]
    table, dropped = select(redirects, {p["title"] for p in pages}, corpus)
    with cfg.aliases_path.open("w", encoding="utf-8") as f:
        for alias, title in sorted(table.items()):
            f.write(json.dumps({"alias": alias, "title": title}, ensure_ascii=False) + "\n")
    total = sum(len(v) for v in redirects.values())
    print(f"{total} redirects, kept {len(table)} aliases; dropped "
          + ", ".join(f"{k} {v}" for k, v in dropped.most_common())
          + f" ({requests} requests). Wrote {cfg.aliases_path}")


def load(cfg: Config) -> dict[str, str]:
    if not cfg.aliases_path.exists():
        print(f"Note: {cfg.aliases_path} not found, searching without alias expansion "
              f"(run the aliases command to build it)")
        return {}
    with cfg.aliases_path.open(encoding="utf-8") as f:
        return {r["alias"]: r["title"] for r in map(json.loads, f)}


def expand(query: str, table: dict[str, str]) -> str:
    """Append the article name for each alias found in the query, matched on
    whole tokens, longest alias first, skipping names the query already has."""
    original = " " + norm(query) + " "
    text = original
    names: list[str] = []
    for alias in sorted(table, key=lambda a: -len(a)):
        if f" {alias} " in text:
            name = display_name(table[alias])
            if f" {norm(name)} " not in original and name not in names:
                names.append(name)
            text = text.replace(f" {alias} ", " ")  # a shorter alias inside it can't fire again
    return f"{query} ({', '.join(names)})" if names else query
