"""Build the corpus: Wikipedia articles for albums, artists, producers and labels.

Wikipedia has no "hip-hop albums of 1999" category, so the seeds are the
"<year> in hip hop music" overview pages. Every article they link to is a
candidate; each candidate is kept or dropped based on its categories.
Anything listed in data/seeds.txt is added regardless.
"""
import json
import os
import re
from dataclasses import dataclass

from .cache import Cache, CachedWiki
from .config import Config
from .wiki import Wiki

YEAR_PAGE_NAMES = ["{y} in hip hop music", "{y} in hip-hop"]

ARTIST_HINTS = ("rappers", "singers", "hip hop groups", "hip-hop groups",
                "hip hop duos", "hip-hop duos", "hip hop trios", "hip-hop trios",
                "hip hop collectives", "hip-hop collectives", "musical groups",
                "musical duos", "musical trios", "girl groups", "boy bands",
                "hip hop musicians", "hip-hop musicians", "hip hop dj", "hip-hop dj",
                "turntablists", "beatboxers")
# Only applied to "<name> albums" names that match no known page, so a real
# artist like Pete Rock or De La Soul is not lost to the "rock"/"soul" words.
# Besides genres, it catches categories that aren't credits at all
# ("Self-released albums", "Juno Award for ... albums").
GENRE_WORDS = re.compile(r"\b(hip[ -]hop|rap|r&b|soul|rock|pop|funk|jazz|music|"
                         r"compilation|soundtrack|live|debut|video|horrorcore|sequel|"
                         r"remix|concept|covers?|tribute|mixtape|instrumental|"
                         r"plunderphonics|house|self-released|unreleased|split|duet|"
                         r"awards?|prize|winning|registry|record label|novelty|protest|"
                         r"satirical|theme|disco)\b", re.I)
# "1997 albums", "1997 debut albums", "1997 soundtrack albums", "1997 debut EPs".
# Anchored on the release-type suffix: an unknown shape yields no year rather
# than a wrong one (births, establishments and deaths also start with a year).
# Years are 19xx/20xx only: "1017 Records albums" (a label) and
# "1200 Techniques albums" (a group) also start with four digits.
YEAR_CAT = re.compile(r"((?:19|20)\d{2}) (?:[\w&'-]+ )*(?:albums|EPs)")
DECADE_OR_YEAR = re.compile(r"(?:19|20)\d{2}s?(?: |$)")


# "<name> albums", "<name> compilation albums", "<name> EPs", "<name> live
# video albums"...: the name is the credit, the trailing words are the release
# type. The lazy name match strips every release-type word.
RELEASE_CAT = re.compile(r"(.+?)((?: (?:compilation|live|remix|video|mixtape|film|"
                         r"soundtrack|covers|concept|instrumental|collaborative|"
                         r"greatest hits))*) (?:albums|EPs)")
# Names ending in one of these are labels. Labels without one ("Definitive
# Jux") are caught by the known_labels cross-check in album_facts instead.
LABEL_WORDS = re.compile(r" (?:Records|Recordings|Recordz|Entertainment|Productions|"
                         r"Music Group|Label Group|Records Inc\.?)"
                         r"(?: \([^)]*\))?$|record label\)$")
# A label without its own article is often merged into its founder's page,
# which then carries label categories (E-40 / Sick Wid It). Labels have no birth year.
PERSON_HINT = re.compile(r"^\d{4} births$|^living people$")


def roles(categories: list[str]) -> list[str]:
    """Every type the categories support, in priority order.

    Label first: label pages carry "<label> albums" categories for their
    releases. Artist (performer) before producer: a rapper who also produces
    is primarily a performer, and producer is kept as a secondary role.
    Album last, because artist pages rarely carry album categories but label
    pages do.
    """
    lower = [c.lower() for c in categories]
    is_person = any(PERSON_HINT.match(c) for c in lower)
    found = []
    if not is_person and any("record labels" in c for c in lower):
        found.append("label")
    if any(h in c for c in lower for h in ARTIST_HINTS):
        found.append("artist")
    # "Song recordings produced by Stargate (record producers)" is on song
    # pages: "produced by" categories describe a work, not a person.
    if any("record producers" in c and "produced by" not in c for c in lower):
        found.append("producer")
    if not found and any(c.endswith((" albums", " eps")) for c in lower):
        found.append("album")
    # Songs last, and only on a dated song category: artist and album pages
    # don't carry "2002 songs" or "2003 debut singles".
    if not found and any(SONG_YEAR_CAT.fullmatch(c) for c in categories):
        found.append("song")
    return found


def classify(categories: list[str]) -> str | None:
    """The primary type: the first of roles(), or None to drop the page."""
    found = roles(categories)
    return found[0] if found else None


def label_name(title: str) -> str:
    """'Nature Sounds (record label)' -> 'Nature Sounds', to match category names."""
    return re.sub(r"\s*\([^)]*\)$", "", title)


ACT_HINT = re.compile(r"^\d{4} births$|^living people$|musicians|bands|musical groups"
                      r"|musical duos|rappers|singers")


def is_act(categories: list[str]) -> bool:
    """A person or a band, whatever genre. Used only for names that already
    head an "<name> albums" category, where a person or band page means the
    albums are theirs (Cex, an electronic musician, has no hip-hop category)."""
    return any(ACT_HINT.search(c.lower()) for c in categories)


def credit_names(categories: list[str]) -> list[str]:
    """The names in an album's "<name> [release type] albums|EPs" categories."""
    out = []
    for cat in categories:
        if YEAR_CAT.fullmatch(cat) or cat.startswith("Albums "):
            continue
        if (m := RELEASE_CAT.fullmatch(cat)) and m.group(1) != "Record label":
            out.append(m.group(1))
    return out


def album_facts(categories: list[str], known_labels: frozenset[str] = frozenset(),
                known_artists: frozenset[str] = frozenset(),
                names: dict[str, tuple[str, str | None]] | None = None) -> dict:
    """Pull year, artist, producers and labels out of album category names.

    These are heuristics over naming conventions like "1998 debut albums",
    "Outkast albums", "Albums produced by Organized Noize" and
    "LaFace Records albums". known_labels and known_artists hold the names
    of pages classified in the same run; a "<name> albums" category that
    matches one is trusted. names maps other names to what their own
    Wikipedia page says: ("artist", canonical title), ("label", name) or
    ("none", None) for genres, franchises and the like. Only names with no
    page at all go through the genre-word filter. The year is the earliest one found (reissues and
    re-releases sometimes add a later one). Expect some noise; the raw
    categories are kept in pages.jsonl so you can refine this without
    re-downloading.
    """
    facts = {"year": None, "artists": [], "producers": [], "labels": []}
    years = []
    for cat in categories:
        if m := YEAR_CAT.fullmatch(cat):
            years.append(int(m.group(1)))
        elif m := re.fullmatch(r"Albums produced by (.+)", cat):
            facts["producers"].append(m.group(1))
        elif m := RELEASE_CAT.fullmatch(cat):
            kind, canonical = type_credit(m.group(1), known_labels, known_artists, names)
            if kind:
                facts[kind + "s"].append(canonical)
    for key in ("artists", "producers", "labels"):
        facts[key] = list(dict.fromkeys(facts[key]))  # "X albums" + "X EPs" -> once
    facts["year"] = min(years) if years else None
    return facts


def type_credit(name: str, known_labels: frozenset[str], known_artists: frozenset[str],
                names: dict | None) -> tuple[str | None, str | None]:
    """("artist" | "label" | None, canonical name) for a credit name taken from
    an "<name> albums" or "<name> songs" category. Order: the name's own page
    (names), then pages of this run, then label suffixes, then the genre-word
    filter for names with no page at all."""
    if names and name in names:
        kind, canonical = names[name]
        return (kind, canonical) if kind in ("artist", "label") else (None, None)
    if name in known_artists:
        return "artist", name
    if name in known_labels or label_name(name) in known_labels or LABEL_WORDS.search(name):
        return "label", label_name(name)
    if not DECADE_OR_YEAR.match(name) and not GENRE_WORDS.search(name) \
            and " by " not in name and not name.startswith(("Albums", "Songs")):
        return "artist", name
    return None, None


# Song pages: "2002 songs", "2003 debut singles", "Nelly songs",
# "Song recordings produced by the Neptunes", "Songs written by Nelly",
# "Universal Records singles".
SONG_YEAR_CAT = re.compile(r"((?:19|20)\d{2}) (?:[\w&'-]+ )*(?:songs|singles)")


def song_credit_names(categories: list[str]) -> list[str]:
    """Performer names from a song's "<name> songs" categories. Note that
    cover versions also add "<name> songs" ("Frontin'" has "Jamie Cullum songs")."""
    out = []
    for cat in categories:
        if SONG_YEAR_CAT.fullmatch(cat) or cat.startswith(("Songs ", "Song ")):
            continue
        if m := re.fullmatch(r"(.+) songs", cat):
            out.append(m.group(1))
    return out


def song_facts(categories: list[str], known_labels: frozenset[str] = frozenset(),
               known_artists: frozenset[str] = frozenset(),
               names: dict | None = None) -> dict:
    """Year, performers, producers, writers and label of a song, from its
    categories, with performer names typed the same way as album credits."""
    facts = {"year": None, "artists": [], "producers": [], "writers": [], "labels": []}
    years, single_years = [], []
    for cat in categories:
        if m := SONG_YEAR_CAT.fullmatch(cat):
            (single_years if cat.endswith("singles") else years).append(int(m.group(1)))
        elif m := re.fullmatch(r"Song recordings produced by (.+)", cat):
            facts["producers"].append(m.group(1))
        elif m := re.fullmatch(r"Songs written by (.+)", cat):
            facts["writers"].append(m.group(1))
        elif m := re.fullmatch(r"(.+) singles", cat):
            kind, canonical = type_credit(m.group(1), known_labels, frozenset(), names)
            if kind == "label":
                facts["labels"].append(canonical)
    for name in song_credit_names(categories):
        kind, canonical = type_credit(name, known_labels, known_artists, names)
        if kind == "artist":
            facts["artists"].append(canonical)
    for key in ("artists", "producers", "writers", "labels"):
        facts[key] = list(dict.fromkeys(facts[key]))
    # Release year: "YYYY singles" when there is one. "YYYY songs" can be the
    # recording year (2Pac's "Changes": 1992 songs, 1998 singles).
    pool = single_years or years
    facts["year"] = min(pool) if pool else None
    return facts



def performer_evidence(title: str, categories: list[str], credited: frozenset[str],
                       known_labels: frozenset[str],
                       discography: frozenset[str] = frozenset()) -> list[str]:
    """Reasons to believe a page's subject is a primary performer on records.

    The bar is performing, not occupation: a producer who also has records
    of their own (or performs as a group's DJ) is an artist, one who only
    makes tracks for others is a producer. Evidence, any of:
      - credited as the artist of an album in the corpus;
      - a "Category:<title> albums" or "... songs" page exists on Wikipedia
        (passed in as discography; covers records outside the 1997-2009 pages);
      - on a label's roster ("Def Jam Recordings artists"). Genre categories
        such as "Hardcore hip-hop artists" don't count: they describe
        style, and producers get them too ("Sample-based artists");
      - a person who is a member of a group ("Gang Starr Foundation
        members"). A production team being part of a collective
        (Organized Noize in the Dungeon Family) doesn't count.
    """
    found = []
    if title in credited or label_name(title) in credited:
        found.append("album or song credit")
    if title in discography:
        found.append("own albums/songs category")
    for cat in categories:
        if (m := re.fullmatch(r"(.+) artists", cat)) and \
                (LABEL_WORDS.search(m.group(1)) or label_name(m.group(1)) in known_labels):
            found.append(cat)
            break
    is_person = any(PERSON_HINT.match(c.lower()) for c in categories)
    if is_person:
        for cat in categories:
            if cat.endswith(" members") and not cat.startswith("Members"):
                found.append(cat)
                break
    return found


def primary_roles(title: str, categories: list[str], credited: frozenset[str],
                  known_labels: frozenset[str],
                  discography: frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    """(roles with the primary one first, performer evidence).

    Only pages with a producer role are re-ranked: they are artists if
    performer_evidence finds anything, producers otherwise. Producer stays
    in the list as a secondary role either way."""
    found = roles(categories)
    if "producer" not in found or found[0] == "label":
        return found, []
    evidence = performer_evidence(title, categories, credited, known_labels, discography)
    rest = [r for r in found if r not in ("artist", "producer")]
    if evidence:
        return ["artist", "producer", *rest], evidence
    return ["producer", *rest], evidence


@dataclass
class Plan:
    keep: list            # (title, roles, performer evidence, categories), candidate order
    resolved: dict        # requested title -> resolved title
    known_labels: frozenset
    known_artists: frozenset
    names: dict           # album credit name -> (kind, canonical), see album_facts


def classify_candidates(wiki, candidates: list[str], seeds: list[str]) -> Plan:
    """Type every candidate. Two passes: the cross-checks (known labels,
    album credits, name lookups) need the first-pass types of every page."""
    fetched, resolved = wiki.categories(candidates)
    # Candidate order (seeds, then year by year), so --limit N always selects
    # the same pages whether categories came from the API or the cache.
    order = dict.fromkeys(resolved.get(t, t) for t in candidates)
    cats = {t: fetched[t] for t in order if t in fetched}
    seed_set = {resolved.get(s, s) for s in seeds}
    first = {title: roles(c) for title, c in cats.items()}
    known_labels = frozenset(label_name(t) for t, r in first.items() if r[:1] == ["label"])
    people = [t for t, r in first.items() if r[:1] in (["artist"], ["producer"])]
    known_artists = frozenset(people) | frozenset(label_name(t) for t in people)

    # Album credit names that match no candidate page: look up each name's
    # own page (following redirects, so "Mos Def" -> "Yasiin Bey") and type
    # it with the same rules. Replaces guessing from the words in the name.
    raw = {n for t, r in first.items() if r == ["album"] for n in credit_names(cats[t])}
    raw |= {n for t, r in first.items() if r == ["song"] for n in song_credit_names(cats[t])}
    # Names with a label suffix stay labels without a lookup: a label's page
    # can redirect to its group's ("D-Block Records" -> "The Lox").
    unknown = sorted(n for n in raw if n not in known_artists and n not in known_labels
                     and label_name(n) not in known_labels and not LABEL_WORDS.search(n))
    looked_up, res_u = wiki.categories(unknown) if unknown else ({}, {})
    names: dict[str, tuple[str, str | None]] = {}
    for n in unknown:
        dst = res_u.get(n, n)
        r = first.get(dst) if dst in first else roles(looked_up[dst]) if dst in looked_up else None
        if r is None:
            continue  # no page: album_facts falls back to its heuristics
        page_cats = cats.get(dst) or looked_up.get(dst, [])
        if r[:1] in (["artist"], ["producer"]) or (not r and is_act(page_cats)):
            names[n] = ("artist", dst)
        elif r[:1] == ["label"]:
            names[n] = ("label", label_name(dst))
        else:
            names[n] = ("none", None)

    # Performer credits on albums and songs: the evidence for D3's bar.
    credited = frozenset(
        [a for t, r in first.items() if r == ["album"]
         for a in album_facts(cats[t], known_labels, known_artists, names)["artists"]]
        + [a for t, r in first.items() if r == ["song"]
           for a in song_facts(cats[t], known_labels, known_artists, names)["artists"]])

    # Producer-role pages with no evidence yet: ask whether Wikipedia has a
    # discography category for them. One request per 50 probes, cached.
    unproven = [t for t, r in first.items() if "producer" in r and r[0] != "label"
                and not performer_evidence(t, cats[t], credited, known_labels)]
    probes = {f"Category:{t} {kind}": t for t in unproven for kind in ("albums", "songs")}
    existing, _ = wiki.categories(list(probes)) if probes else ({}, {})
    discography = frozenset(probes[p] for p in probes if p in existing)

    keep = []  # (title, roles, evidence, categories)
    for title, c in cats.items():
        found, evidence = primary_roles(title, c, credited, known_labels, discography)
        if not found and title in seed_set:
            found = ["other"]
        if found:
            keep.append((title, found, evidence, c))
    return Plan(keep, resolved, known_labels, known_artists, names)


# Second hop: genres that put a record in scope. Read from the infobox's
# genre field, which is what a reader sees at the top of the article.
# Listeners file R&B with hip-hop in this era, so it counts ("Get It
# Shawty": Lloyd, R&B). "rap" also admits rap rock; pop, rock and country
# alone do not.
SCOPE_GENRE = re.compile(r"hip[ -]?hop|\brap\b|\br&b\b|rhythm and blues|\bsoul\b|crunk|"
                         r"g-funk|new jack swing|hyphy|horrorcore|gangsta|\btrap\b|"
                         r"snap music|bounce music", re.I)
RELEASE_KINDS = ("songs", "albums")


def infobox_genres(wikitext: str) -> str:
    """The genre field of the song/single/album infobox, as plain text."""
    from .credits import find_templates, plain, strip_noise, template_params
    for body in find_templates(strip_noise(wikitext), r"infobox (?:song|single|album)")[:1]:
        return plain(template_params(body).get("genre", ""))
    return ""


def scope_genre(wikitext: str, categories: list[str]) -> str | None:
    """Why a record counts as hip-hop/R&B, or None. The infobox genre first;
    stub categories ("2000s rhythm and blues song stubs") second, for
    articles whose infobox has no genre."""
    genres = infobox_genres(wikitext)
    if SCOPE_GENRE.search(genres):
        return f"genre: {genres}"
    for c in categories:
        if c.endswith(" stubs") and SCOPE_GENRE.search(c):
            return c
    return None


def second_hop(wiki, plan: Plan, first_year: int, last_year: int) -> tuple[list, dict, dict]:
    """Songs and albums by the corpus's artists that the year pages don't link.

    The year pages list notable releases, not every hit: "Get It Shawty"
    (Lloyd, 2007) has its own article but no link from "2007 in hip hop
    music", so it was never a candidate. Wikipedia files each record under
    its performer ("Lloyd (singer) songs"), so this reads
    "Category:<artist> songs" and "... albums" (and their subcategories,
    one level) for every artist and producer kept in the first pass. A
    record is kept if it is a song or album by the same category rules,
    dated first_year..last_year, with a hip-hop/R&B genre (scope_genre).
    Returns (keep rows, {title: why kept}, counts of what was dropped)."""
    corpus = {t for t, *_ in plan.keep}
    performers = [t for t, r, _, _ in plan.keep if r[0] in ("artist", "producer")]
    via: dict[str, str] = {}  # record title -> the category it was listed in
    for i, p in enumerate(performers):
        if i % 200 == 0:
            print(f"  artist categories: {i}/{len(performers)}", flush=True)
        for kind in RELEASE_KINDS:
            cat = f"Category:{p} {kind}"
            pages, subcats = wiki.members(cat)
            for t in pages:
                via.setdefault(t, cat)
            for sub in subcats:  # "Jay-Z live albums" under "Jay-Z albums"
                if sub.startswith(f"Category:{p} "):
                    for t in wiki.members(sub)[0]:
                        via.setdefault(t, sub)
    new = [t for t in via if t not in corpus]
    cats, resolved = wiki.categories(new) if new else ({}, {})
    dropped = {"already in corpus": len(via) - len(new), "not a song or album": 0,
               "outside the years": 0, "genre not hip-hop/R&B": 0}
    dated, seen = [], set()
    for t in new:
        dst = resolved.get(t, t)
        if dst not in cats or dst in corpus or dst in seen:
            continue
        seen.add(dst)
        found = roles(cats[dst])
        if found not in (["song"], ["album"]):
            dropped["not a song or album"] += 1
            continue
        facts = (song_facts if found == ["song"] else album_facts)(cats[dst])
        if facts["year"] is None or not first_year <= facts["year"] <= last_year:
            dropped["outside the years"] += 1
            continue
        dated.append((dst, found, via[t]))
    texts = wiki.wikitext([d[0] for d in dated]) if dated else {}
    keep, reasons = [], {}
    for title, found, source in dated:
        why = scope_genre(texts.get(title, ""), cats[title])
        if why is None:
            dropped["genre not hip-hop/R&B"] += 1
            continue
        keep.append((title, found, [], cats[title]))
        reasons[title] = [source.removeprefix("Category:"), why]
    return keep, reasons, dropped


def spread(groups: list[list], n: int) -> list:
    """Pick n items spread evenly over groups and within each group.

    Quotas are as equal as group sizes allow (a small group gives its unused
    share to the others). Within a group the picks are evenly spaced rather
    than the first k, because year-page links come back in alphabetical
    order. Deterministic: the same input always gives the same sample.
    """
    quotas = [0] * len(groups)
    left = min(n, sum(len(g) for g in groups))
    while left:
        open_ = [i for i, g in enumerate(groups) if quotas[i] < len(g)]
        share = max(1, left // len(open_))
        for i in open_:
            take = min(share, len(groups[i]) - quotas[i], left)
            quotas[i] += take
            left -= take
            if not left:
                break
    return [g[j * len(g) // q] for g, q in zip(groups, quotas) for j in range(q)]


def run(cfg: Config, limit: int | None = None, refresh: bool = False) -> None:
    wiki = CachedWiki(Wiki(), Cache(cfg.cache_path), refresh=refresh)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Candidate titles from the year overview pages. group[title] records
    # where a title was first seen ("seeds" or a year), for --limit sampling.
    candidates: list[str] = []
    group: dict[str, str] = {}
    for year in range(cfg.first_year, cfg.last_year + 1):
        for pattern in YEAR_PAGE_NAMES:
            resolved, links = wiki.links(pattern.format(y=year))
            if resolved:
                print(f"{resolved}: {len(links)} links")
                candidates.extend(links)
                for link in links:
                    group.setdefault(link, str(year))
                break
        else:
            print(f"No overview page found for {year}")

    seeds: list[str] = []
    if cfg.seeds_path.exists():
        seeds = [line.strip() for line in cfg.seeds_path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    candidates = list(dict.fromkeys(seeds + candidates))  # dedupe, keep order
    group.update({s: "seeds" for s in seeds})
    print(f"{len(candidates)} unique candidate titles ({len(seeds)} from seeds.txt)")

    # 2. Classify by category
    plan = classify_candidates(wiki, candidates, seeds)
    keep, resolved = plan.keep, plan.resolved
    known_labels, known_artists, names = plan.known_labels, plan.known_artists, plan.names
    counts: dict[str, int] = {}
    for _, r, _, _ in keep:
        counts[r[0]] = counts.get(r[0], 0) + 1
    print(f"Keeping {len(keep)}: {counts}")

    # 2b. Records by those artists that no year page links (second_hop).
    reasons: dict[str, list[str]] = {}
    if cfg.second_hop:
        extra, reasons, dropped = second_hop(wiki, plan, cfg.first_year, cfg.last_year)
        kinds = {}
        for _, r, _, _ in extra:
            kinds[r[0]] = kinds.get(r[0], 0) + 1
        print(f"Second hop: adding {len(extra)} {kinds}; dropped {dropped}")
        keep = keep + extra
        for title, *_ in extra:
            group[title] = "second hop"

    # 3. Write the corpus. Extracts come from the cache when present, so a
    # re-run only downloads what is new, and pages.jsonl always reflects the
    # current classification rules. --limit N writes a sample spread evenly
    # over the seeds and every year, so a test corpus covers the whole era.
    if limit:
        first_group: dict[str, str] = {}
        for t in candidates:  # a resolved title takes its first source's group
            first_group.setdefault(resolved.get(t, t), group.get(t, "seeds"))
        first_group.update({t: "second hop" for t in reasons})
        groups: dict[str, list] = {}
        for k in keep:
            groups.setdefault(first_group.get(k[0], "seeds"), []).append(k)
        todo = spread(list(groups.values()), limit)
    else:
        todo = keep
    tmp = cfg.pages_path.with_suffix(".jsonl.tmp")
    written = 0
    with tmp.open("w", encoding="utf-8") as out:
        for i, (title, found, evidence, categories) in enumerate(todo, 1):
            page = wiki.extract(title)
            if not page:
                continue
            record = {**page, "page_type": found[0], "roles": found,
                      "categories": categories}
            if evidence:
                record["performer_evidence"] = evidence
            if title in reasons:  # second hop: the listing and the genre that admitted it
                record["found_via"] = reasons[title]
            if found[0] == "album":
                record.update(album_facts(categories, known_labels, known_artists, names))
            elif found[0] == "song":
                record.update(song_facts(categories, known_labels, known_artists, names))
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    os.replace(tmp, cfg.pages_path)
    requests = getattr(wiki.wiki, "requests", None)
    print(f"Done. {written} pages in {cfg.pages_path}"
          + (f"; {requests} Wikipedia requests this run" if requests is not None else ""))
