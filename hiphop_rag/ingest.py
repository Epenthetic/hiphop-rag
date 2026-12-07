"""Build the corpus: Wikipedia articles for albums, artists, producers and labels.

Wikipedia has no "hip-hop albums of 1999" category, so the seeds are the
"<year> in hip hop music" overview pages. Every article they link to is a
candidate; each candidate is kept or dropped based on its categories.
Anything listed in data/seeds.txt is added regardless.
"""
import json
import re

from .config import Config
from .wiki import Wiki

YEAR_PAGE_NAMES = ["{y} in hip hop music", "{y} in hip-hop"]

ARTIST_HINTS = ("rappers", "hip hop groups", "hip-hop groups",
                "hip hop musicians", "hip-hop musicians", "hip hop dj")
GENRE_WORDS = re.compile(r"\b(hip[ -]hop|rap|r&b|soul|rock|pop|funk|jazz|music|"
                         r"compilation|soundtrack|live|debut|video)\b", re.I)


def classify(categories: list[str]) -> str | None:
    lower = [c.lower() for c in categories]
    if any(c.endswith(" albums") for c in lower):
        return "album"
    if any("record producers" in c for c in lower):
        return "producer"
    if any(h in c for c in lower for h in ARTIST_HINTS):
        return "artist"
    if any("record labels" in c for c in lower):
        return "label"
    return None


def album_facts(categories: list[str]) -> dict:
    """Pull year, artist, producers and labels out of album category names.

    These are heuristics over naming conventions like "1998 albums",
    "Outkast albums", "Albums produced by Organized Noize" and
    "LaFace Records albums". Expect some noise; the raw categories are kept
    in pages.jsonl so you can refine this without re-downloading.
    """
    facts = {"year": None, "artists": [], "producers": [], "labels": []}
    for cat in categories:
        if m := re.fullmatch(r"(\d{4}) albums", cat):
            facts["year"] = int(m.group(1))
        elif m := re.fullmatch(r"Albums produced by (.+)", cat):
            facts["producers"].append(m.group(1))
        elif m := re.fullmatch(r"(.+ (?:Records|Recordings|Entertainment)) albums", cat):
            facts["labels"].append(m.group(1))
        elif m := re.fullmatch(r"(.+) albums", cat):
            name = m.group(1)
            if not name[0].isdigit() and not GENRE_WORDS.search(name) \
                    and " by " not in name and not name.startswith("Albums"):
                facts["artists"].append(name)
    return facts


def _load_existing(path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["title"] for line in f if line.strip()}


def run(cfg: Config, limit: int | None = None) -> None:
    wiki = Wiki()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Candidate titles from the year overview pages
    candidates: list[str] = []
    for year in range(cfg.first_year, cfg.last_year + 1):
        for pattern in YEAR_PAGE_NAMES:
            resolved, links = wiki.links(pattern.format(y=year))
            if resolved:
                print(f"{resolved}: {len(links)} links")
                candidates.extend(links)
                break
        else:
            print(f"No overview page found for {year}")

    seeds: list[str] = []
    if cfg.seeds_path.exists():
        seeds = [line.strip() for line in cfg.seeds_path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    candidates = list(dict.fromkeys(seeds + candidates))  # dedupe, keep order
    print(f"{len(candidates)} unique candidate titles ({len(seeds)} from seeds.txt)")

    # 2. Classify by category
    cats, resolved = wiki.categories(candidates)
    seed_set = {resolved.get(s, s) for s in seeds}
    keep = []
    for title, c in cats.items():
        page_type = classify(c)
        if page_type is None and title in seed_set:
            page_type = "other"
        if page_type:
            keep.append((title, page_type, c))
    counts: dict[str, int] = {}
    for _, t, _ in keep:
        counts[t] = counts.get(t, 0) + 1
    print(f"Keeping {len(keep)}: {counts}")

    # 3. Download text, appending so an interrupted run can resume
    done = _load_existing(cfg.pages_path)
    todo = [k for k in keep if k[0] not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} already downloaded, fetching {len(todo)}")

    with cfg.pages_path.open("a", encoding="utf-8") as out:
        for i, (title, page_type, categories) in enumerate(todo, 1):
            page = wiki.extract(title)
            if not page:
                continue
            record = {**page, "page_type": page_type, "categories": categories}
            if page_type == "album":
                record.update(album_facts(categories))
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")
    print(f"Done. Corpus at {cfg.pages_path}")
