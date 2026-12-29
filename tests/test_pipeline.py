"""Offline tests: chunking, indexing, retrieval and eval with the hash embedder.
No network or Ollama needed. Run with: python -m pytest -q"""
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from hiphop_rag import chunk, evaluate, ingest, store
from hiphop_rag.answer import build_messages, retrieve
from hiphop_rag.retrieve import Retriever
from hiphop_rag.config import CFG

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cfg(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(FIXTURES / "pages.jsonl", data / "pages.jsonl")
    return replace(CFG, data_dir=data, chroma_dir=tmp_path / "chroma",
                   results_dir=tmp_path / "results", embedder="hash",
                   collection="test", chunk_words=40, overlap_words=10)


def test_split_sections_skips_references_and_children():
    text = json.loads((FIXTURES / "pages.jsonl").read_text().splitlines()[0])["text"]
    sections = dict((" > ".join(p), body) for p, body in chunk.split_sections(text))
    assert "Recording > Studio" in sections
    assert "Legacy" in sections  # sibling after a skipped section comes back
    joined = " ".join(sections.values())
    assert "never be indexed" not in joined
    assert "Neither should" not in joined


def test_pack_respects_size_and_overlap():
    body = "\n".join(" ".join(f"w{p}_{i}" for i in range(30)) for p in range(5))
    chunks = chunk.pack(body, max_words=70, overlap=10)
    assert all(len(c.split()) <= 70 for c in chunks)
    first, second = chunks[0].split(), chunks[1].split()
    assert first[-10:] == second[:10]


def test_long_paragraph_is_split():
    body = " ".join(f"w{i}" for i in range(250))
    chunks = chunk.pack(body, max_words=100, overlap=20)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 100 for c in chunks)


def test_album_facts_and_classify():
    cats = ["1998 albums", "Outkast albums", "Albums produced by Organized Noize",
            "LaFace Records albums", "Southern hip hop albums", "Hip hop albums by American artists"]
    facts = ingest.album_facts(cats)
    assert facts["year"] == 1998
    assert facts["artists"] == ["Outkast"]
    assert facts["producers"] == ["Organized Noize"]
    assert facts["labels"] == ["LaFace Records"]
    assert ingest.classify(cats) == "album"
    # Performer outranks producer; producer stays as a secondary role.
    assert ingest.classify(["American hip hop record producers", "Rappers from Detroit"]) == "artist"
    assert ingest.roles(["American hip hop record producers", "Rappers from Detroit"]) == ["artist", "producer"]
    assert ingest.classify(["American hip hop record producers", "1971 births"]) == "producer"
    assert ingest.classify(["Rappers from Detroit"]) == "artist"
    assert ingest.classify(["1975 births"]) is None


def test_label_pages_are_not_albums():
    # Label pages carry a category for their own releases; this used to make
    # Stones Throw Records classify as an album.
    stones_throw = ["American independent record labels", "Hip hop record labels",
                    "Stones Throw Records albums", "Record labels established in 1996"]
    assert ingest.classify(stones_throw) == "label"
    # A label check beats artist hints too (group-and-label collectives).
    assert ingest.classify(["Hip hop record labels", "Hip hop groups from Minnesota"]) == "label"
    # ...but not for a person whose page absorbed their label's categories.
    e40 = ["1967 births", "Living people", "Hip-hop record labels",
           "American hip-hop record producers", "Rappers from California"]
    assert ingest.classify(e40) == "artist"


def test_album_labels_widened_and_cross_checked():
    cats = ["2003 albums", "Ruff Ryders Entertainment albums", "Lench Mob Productions albums",
            "Mello Music Group albums", "Definitive Jux albums", "Big Dada albums",
            "Big Beat Records (American record label) albums", "El-P albums"]
    known = frozenset(ingest.label_name(t) for t in ["Definitive Jux", "Big Dada (record label)"])
    facts = ingest.album_facts(cats, known)
    assert facts["labels"] == ["Ruff Ryders Entertainment", "Lench Mob Productions",
                               "Mello Music Group", "Definitive Jux", "Big Dada",
                               "Big Beat Records"]
    assert facts["artists"] == ["El-P"]
    # Without the cross-check, suffixless labels are mistaken for artists.
    assert "Definitive Jux" in ingest.album_facts(cats)["artists"]


def test_album_year_variants():
    for cat, year in [("1997 debut albums", 1997), ("1999 soundtrack albums", 1999),
                      ("2004 compilation albums", 2004), ("2001 debut EPs", 2001)]:
        assert ingest.album_facts([cat])["year"] == year, cat
    # Earliest year wins; decade stubs and non-album year categories are ignored.
    assert ingest.album_facts(["2005 remix albums", "1998 albums"])["year"] == 1998
    assert ingest.album_facts(["1990s hip-hop album stubs", "1997 births"])["year"] is None
    # Names that start with four digits are not years.
    f = ingest.album_facts(["2009 albums", "1017 Records albums", "1200 Techniques albums"])
    assert f["year"] == 2009 and f["labels"] == ["1017 Records"] and f["artists"] == ["1200 Techniques"]


def test_producer_is_not_credited_as_album_artist():
    # Kanye West produced The Blueprint but it is Jay-Z's album.
    blueprint = ["2001 albums", "Jay-Z albums", "Albums produced by Kanye West",
                 "Roc-A-Fella Records albums"]
    f = ingest.album_facts(blueprint, known_artists=frozenset({"Jay-Z", "Kanye West"}))
    assert f["artists"] == ["Jay-Z"] and f["producers"] == ["Kanye West"]
    # A producer's own (e.g. instrumental) album credits them as the artist.
    donuts = ["2006 albums", "J Dilla albums", "Albums produced by J Dilla"]
    f = ingest.album_facts(donuts, known_artists=frozenset({"J Dilla"}))
    assert f["artists"] == ["J Dilla"] and f["producers"] == ["J Dilla"]


def test_album_artist_names():
    cats = ["8Ball & MJG albums", "Horrorcore albums", "Sequel albums",
            "East West Records remix albums", "Pete Rock albums", "1990s concept albums"]
    assert ingest.album_facts(cats)["artists"] == ["8Ball & MJG"]
    # A known page bypasses the genre-word filter ("rock").
    facts = ingest.album_facts(cats, known_artists=frozenset({"Pete Rock"}))
    assert facts["artists"] == ["8Ball & MJG", "Pete Rock"]


def test_chunk_metadata(cfg):
    chunk.run(cfg)
    rows = [json.loads(l) for l in cfg.chunks_path.read_text().splitlines()]
    album = [r for r in rows if r["metadata"]["title"] == "Test Album One"]
    kinds = {r["metadata"]["section"]: r["metadata"]["kind"] for r in album}
    assert kinds["Personnel"] == "structured"
    assert kinds["Background"] == "prose"
    assert album[0]["metadata"]["year"] == 1999
    assert album[0]["embed_text"].startswith("Test Album One > ")
    assert all(v is not None for r in rows for v in r["metadata"].values())
    assert len({r["id"] for r in rows}) == len(rows)


def test_index_retrieve_and_eval(cfg, capsys):
    chunk.run(cfg)
    store.run_index(cfg)
    store.run_index(cfg)  # second run should skip everything already indexed
    assert "embedding 0" in capsys.readouterr().out

    hits = retrieve(cfg, "label founded by brothers selling mixtapes", k=3)
    assert hits[0]["metadata"]["title"] == "Test Label Records"

    filtered = retrieve(cfg, "production", k=5, where={"page_type": "album"})
    assert {h["metadata"]["title"] for h in filtered} == {"Test Album One"}

    msgs = build_messages("q?", hits)
    assert "[1] Test Label Records" in msgs[1]["content"]

    qfile = cfg.data_dir / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in [
        {"id": "a", "question": "drums sampled from funk records on an MPC", "expected": ["Test Album One"]},
        {"id": "b", "question": "producer borrowed sampler Detroit", "expected": ["Test Producer"]},
        {"id": "c", "question": "something", "expected": ["Not A Real Title"]},
    ]))
    metrics = evaluate.run(cfg, qfile, label="test")
    out = capsys.readouterr().out
    assert "not in index: ['Not A Real Title']" in out
    assert metrics["hit@1"] == pytest.approx(2 / 3)
    assert list(cfg.results_dir.glob("*-test.json"))


def test_embedder_mismatch_is_refused(cfg):
    chunk.run(cfg)
    store.run_index(cfg)
    with pytest.raises(SystemExit, match="was built with"):
        store.Store(cfg, "ollama:some-other-model")


def test_score():
    m = evaluate.score([1, 3, None, 12])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@10"] == 0.5
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 12) / 4)


class FakeWiki:
    """Stands in for the HTTP client; counts calls so cache hits are visible."""
    revid = 1

    def __init__(self):
        self.calls = 0

    def links(self, title):
        self.calls += 1
        if title.startswith("1999"):
            return title, ["Album X", "Some City", "Gone Page"], self.revid
        return None, [], None

    def categories(self, titles):
        self.calls += 1
        cats = {"Album X": ["1999 albums", "Artist Y albums"],
                "Some City": ["Cities in Georgia"], "Seed Page": ["Whatever"]}
        redirects = {"seed page": "Seed Page"}
        resolved = [redirects.get(t, t) for t in titles]
        return ({t: cats[t] for t in resolved if t in cats}, redirects,
                {t: self.revid for t in resolved if t in cats})

    def revisions(self, titles):
        self.calls += 1
        redirects = {"seed page": "Seed Page"}
        known = {"Album X", "Some City", "Seed Page"} | {t for t in titles if t.startswith("1999")}
        return {redirects.get(t, t): self.revid for t in titles
                if redirects.get(t, t) in known}, redirects

    def extract(self, title):
        self.calls += 1
        return {"title": title, "url": f"https://x/{title}",
                "text": f"Body text r{self.revid}.", "revid": self.revid}


def test_ingest_flow_with_fake_wiki(cfg, monkeypatch):
    """ingest.run end to end with the HTTP layer replaced, through the cache."""
    fake = FakeWiki()
    monkeypatch.setattr(ingest, "Wiki", lambda: fake)
    cfg.pages_path.unlink()
    cfg.seeds_path.write_text("# comment\nseed page\n")
    c = replace(cfg, first_year=1999, last_year=1999)
    ingest.run(c)
    rows = {json.loads(l)["title"]: json.loads(l) for l in c.pages_path.read_text().splitlines()}
    assert set(rows) == {"Album X", "Seed Page"}
    assert rows["Album X"]["year"] == 1999 and rows["Album X"]["artists"] == ["Artist Y"]
    assert rows["Seed Page"]["page_type"] == "other"
    first_calls = fake.calls

    # A second run is served entirely from the cache (missing pages included).
    ingest.run(c)
    assert fake.calls == first_calls
    assert len(c.pages_path.read_text().splitlines()) == 2

    # --refresh: one revision check per batch; unchanged pages aren't refetched.
    fake.calls = 0
    ingest.run(c, refresh=True)
    assert fake.calls == 3  # revision checks: year page, candidates, album credit names
    # After an edit on Wikipedia, refresh refetches the changed pages.
    fake.revid = 2
    ingest.run(c, refresh=True)
    assert "r2" in c.pages_path.read_text()


def test_performer_vs_producer():
    credited = frozenset({"DJ Pooh"})
    labels = frozenset({"Ruff Ryders"})
    producer_cats = ["American hip-hop record producers", "Rappers from New York"]
    # Roster on a label -> artist; genre "artists" categories are not evidence.
    r, ev = ingest.primary_roles("X", producer_cats + ["Hardcore hip-hop artists"], credited, labels)
    assert r == ["producer"] and ev == []
    r, ev = ingest.primary_roles("X", producer_cats + ["Ruff Ryders artists"], credited, labels)
    assert r == ["artist", "producer"]
    # Album credit in the corpus -> artist.
    assert ingest.primary_roles("DJ Pooh", producer_cats, credited, labels)[0][0] == "artist"
    # Group membership counts for a person, not for a production team.
    team = ["American hip-hop record producers", "Hip-hop groups from Georgia",
            "Dungeon Family members"]
    assert ingest.primary_roles("Organized Noize", team, credited, labels)[0][0] == "producer"
    person = ["1966 births", "American hip-hop record producers", "Hip-hop DJs",
              "Gang Starr Foundation members"]
    assert ingest.primary_roles("DJ Premier", person, credited, labels)[0] == ["artist", "producer"]
    # Pure producer.
    assert ingest.primary_roles("Just Blaze", ["American hip-hop record producers"],
                                credited, labels)[0] == ["producer"]

def test_discography_category_and_song_pages():
    mix = ["1963 births", "American rappers", "Record producers from Washington (state)"]
    assert ingest.primary_roles("Sir Mix-a-Lot", mix, frozenset(), frozenset())[0][0] == "producer"
    r, ev = ingest.primary_roles("Sir Mix-a-Lot", mix, frozenset(), frozenset(),
                                 discography=frozenset({"Sir Mix-a-Lot"}))
    assert r == ["artist", "producer"] and ev == ["own albums/songs category"]
    # Song pages carry "produced by ... (record producers)" categories.
    assert ingest.classify(["Song recordings produced by Stargate (record producers)"]) is None


def test_spread_sample():
    groups = [list("ab"), [f"x{i}" for i in range(10)], [f"y{i}" for i in range(10)]]
    picked = ingest.spread(groups, 10)
    assert len(picked) == 10 and picked[:2] == ["a", "b"]  # small group fully used
    assert sum(p.startswith("x") for p in picked) == 4 and sum(p.startswith("y") for p in picked) == 4
    assert [p for p in picked if p.startswith("x")] == ["x0", "x2", "x5", "x7"]  # evenly spaced
    assert ingest.spread(groups, 100) == [x for g in groups for x in g]
    assert ingest.spread(groups, 10) == picked  # deterministic


def test_release_type_categories():
    cats = ["2007 compilation albums", "Common (rapper) compilation albums", "Slum Village EPs",
            "Slum Village albums", "Death Row Records compilation albums",
            "Conglomerate (record label) albums", "Hip-hop compilation albums",
            "Self-released albums", "Juno Award for International Album of the Year albums"]
    f = ingest.album_facts(cats)
    assert f["year"] == 2007
    assert f["artists"] == ["Common (rapper)", "Slum Village"]
    assert f["labels"] == ["Death Row Records", "Conglomerate"]
    # Duos and R&B groups are performers.
    assert ingest.classify(["American hip-hop duos", "Def Jam Recordings artists"]) == "artist"
    assert ingest.classify(["American contemporary R&B musical groups"]) == "artist"


def test_credit_names_resolved_through_their_own_page():
    cats = ["2004 albums", "Mos Def albums", "Fast & Furious albums", "Quannum Projects albums",
            "Unknown Crew albums"]
    names = {"Mos Def": ("artist", "Yasiin Bey"), "Fast & Furious": ("none", None),
             "Quannum Projects": ("label", "Quannum Projects")}
    f = ingest.album_facts(cats, names=names)
    assert f["artists"] == ["Yasiin Bey", "Unknown Crew"]  # no page: heuristic keeps it
    assert f["labels"] == ["Quannum Projects"]


def test_song_pages():
    hot = ["2002 singles", "2002 songs", "Billboard Hot 100 number-one singles", "Nelly songs",
           "Song recordings produced by the Neptunes", "Songs written by Pharrell Williams",
           "Songs written by Nelly", "Universal Records singles", "Snap songs"]
    assert ingest.classify(hot) == "song"
    f = ingest.song_facts(hot, known_artists=frozenset({"Nelly"}),
                          names={"Snap": ("none", None)})
    assert f == {"year": 2002, "artists": ["Nelly"], "producers": ["the Neptunes"],
                 "writers": ["Pharrell Williams", "Nelly"], "labels": ["Universal Records"]}
    # Artist and album pages carry no dated song category.
    assert ingest.classify(["1974 births", "Rappers from St. Louis"]) == "artist"
    assert ingest.classify(["2002 albums", "Nelly albums"]) == "album"
    # A song credit is performer evidence for a producer-role page.
    r, ev = ingest.primary_roles("Pharrell Williams", ["American hip-hop record producers"],
                                 frozenset({"Pharrell Williams"}), frozenset())
    assert r[0] == "artist" and ev == ["album or song credit"]


def test_song_year_and_style_categories():
    changes = ["1992 songs", "1998 singles", "Tupac Shakur songs", "American protest songs"]
    f = ingest.song_facts(changes, known_artists=frozenset({"Tupac Shakur"}))
    assert f["year"] == 1998 and f["artists"] == ["Tupac Shakur"]
    assert ingest.song_facts(["2005 songs", "American novelty songs", "Film theme songs"])["artists"] == []


def test_tokenize():
    from hiphop_rag.bm25 import tokenize
    assert tokenize("Beyoncé's \u201cFrontin'\u201d, don't Jay-Z") == \
        ["beyonce", "frontin", "dont", "jay", "z"]


def test_bm25_ranks_rare_terms_and_filters():
    from hiphop_rag.bm25 import BM25
    def c(i, text, t="album"):
        return {"id": i, "text": text, "embed_text": text,
                "metadata": {"title": i, "page_type": t}}
    idx = BM25([c("a", "the album was recorded in Atlanta"),
                c("b", "the album the album the album"),
                c("c", "Southside is a nickname from Atlanta", "artist")])
    assert [h["id"] for h in idx.search("Southside album", 3)][0] == "c"
    assert [h["id"] for h in idx.search("Atlanta", 3, where={"page_type": "album"})] == ["a"]
    assert idx.search("zzz", 3) == []


def test_rrf_rewards_agreement():
    from hiphop_rag.bm25 import rrf
    a = [{"id": "x"}, {"id": "y"}, {"id": "z"}]
    b = [{"id": "y"}, {"id": "w"}]
    assert [h["id"] for h in rrf([a, b], 3)] == ["y", "x", "w"]


def test_bm25_and_hybrid_retrieval(cfg, capsys):
    from hiphop_rag import bm25
    chunk.run(cfg)
    store.run_index(cfg)
    first = bm25.load(cfg)
    assert bm25.load(cfg).lengths == first.lengths   # served from the pickle
    assert (cfg.data_dir / "bm25.pkl").exists()

    for mode in ("bm25", "hybrid"):
        mcfg = replace(cfg, retriever=mode)
        hits = retrieve(mcfg, "label founded by brothers selling mixtapes", k=3)
        assert hits[0]["metadata"]["title"] == "Test Label Records"
        qfile = cfg.data_dir / "q.jsonl"
        qfile.write_text(json.dumps({"id": "a", "question": "producer borrowed sampler Detroit",
                                     "expected": ["Test Producer"]}))
        assert evaluate.run(mcfg, qfile, label=mode)["hit@1"] == 1.0
        assert f"retriever {mode}" in capsys.readouterr().out


def test_rrf_articles_ignores_repeat_chunks():
    from hiphop_rag.bm25 import rrf, rrf_articles
    def h(cid):
        return {"id": cid, "metadata": {"title": cid.split("#")[0]}}
    # Four chunks of X push B to chunk rank 5 in the vector list, although
    # B is the second article there. BM25 also has B second.
    vec = [h("X#0"), h("X#1"), h("X#2"), h("X#3"), h("B#0")]
    kw = [h("A#0"), h("B#1")]
    assert rrf([vec, kw], 1)[0]["metadata"]["title"] != "B"
    assert rrf_articles([vec, kw], 1)[0]["id"] == "B#1"   # B's better chunk
    # Best chunk of each article first, then second chunks
    out = rrf_articles([[h("A#0"), h("A#1"), h("B#0")], [h("B#0"), h("A#0")]], 3)
    assert [x["id"] for x in out] == ["A#0", "B#0", "A#1"]


def test_alias_selection_and_expansion():
    from hiphop_rag import aliases
    redirects = {
        "J Dilla": ["Jay Dee", "Jay dee", "J. Dilla"],
        "Sean Combs": ["Puff Daddy", "Diddy", "P. Diddy"],
        "Birdman (rapper)": ["Baby (rapper)", "Bryan Williams"],
        "Kanye West": ["Ye"],
        "Lloyd (singer)": ["Lloyd Polite"],
        "Lloyd Banks": ["Lloyd Polite"],          # same alias, two targets
        "Nas": ["Illmatic (rapper)"],             # alias is another page's title
        "Ying Yang Twins": ["Drop (Ying Yang Twins song)", "Get Low (remix)"],
    }
    corpus = "the baby cried. a baby. Baby Boy. Diddy said. Diddy again."
    table, dropped = aliases.select(redirects, {"Illmatic", "J Dilla"}, corpus)
    assert table["jay dee"] == "J Dilla" and table["puff daddy"] == "Sean Combs"
    assert table["diddy"] == "Sean Combs"       # capitalized in the corpus
    assert "baby" not in table                  # mostly an ordinary word
    assert "ye" not in table and "lloyd polite" not in table and "illmatic" not in table
    assert dropped["word"] == 1 and dropped["short"] == 1 and dropped["clash"] == 1
    assert "drop" not in table and table["get low"] == "Ying Yang Twins"  # one word vs two
    assert aliases.expand("What was Jay Dee's debut?", table) == "What was Jay Dee's debut? (J Dilla)"
    assert aliases.expand("Did Sean Combs record as Puff Daddy?", table) == \
        "Did Sean Combs record as Puff Daddy?"   # name already in the query
    assert aliases.expand("nothing here", table) == "nothing here"


def test_rerank_reorders_head_only():
    from hiphop_rag.rerank import rerank
    hits = [{"id": f"c{i}", "text": f"chunk {i}", "metadata": {"title": f"T{i}", "section": "S"}}
            for i in range(5)]
    rcfg = replace(CFG, rerank_depth=3)
    # Fake scorer: prefers higher chunk numbers
    out = rerank(rcfg, "q", hits, scorer=lambda q, ps: [float(p[-1]) for p in ps])
    assert [h["id"] for h in out] == ["c2", "c1", "c0", "c3", "c4"]
    assert out[0]["rerank"] == 2.0 and "rerank" not in out[3]


WIKITEXT = """{{Infobox album
| name = Test Album One
| producer = {{hlist|[[Test Producer]]|Other Person}}
}}
{{Track listing
| extra_column = Producer(s)
| title1 = [[Basement Song (song)|Basement Song]]
| note1 = feat. [[Guest Rapper]]
| writer1 = {{hlist|[[Test Artist|Tess Artiste]]|Artiste|[[Earth, Wind & Fire]]}}
| extra1 = [[Test Producer]] <small>(co.)</small>
| title2 = Second Cut
| writer2 = Sean Combs, Jr.
| extra2 = Test Producer
}}
==Personnel==
{{div col}}
* [[Session Player (musician)|Session Player]] &ndash; [[bass guitar|bass]], keyboards {{small|(track 2)}}
* Producer \u2013 [[Test Producer]]
* A&R: Some Person
==Charts==
* Not A Credit \u2013 nope
"""


def test_credit_parsers():
    from hiphop_rag import credits
    tracks, cr = credits.parse_track_listings(WIKITEXT)
    assert [t["title"] for t in tracks] == ["Basement Song", "Second Cut"]
    assert tracks[0]["featuring"] == "Guest Rapper"                    # "feat." form
    got = {(c["track_num"], c["person_raw"], c["role"]) for c in cr}
    assert (1, "Earth, Wind & Fire", "writer") in got                  # comma inside a link
    assert (1, "Test Producer", "co-producer") in got                  # "(co.)" note
    assert (2, "Sean Combs Jr.", "writer") in got                      # suffix rejoined
    pe = {(c["person_raw"], c["link"], c["role"]) for c in credits.parse_personnel(WIKITEXT)}
    assert ("Session Player", "Session Player (musician)", "bass") in pe   # &ndash; and link parens
    assert ("Test Producer", "Test Producer", "producer") in pe          # role-first line swapped
    assert ("Some Person", None, "a&r") in pe                            # "Role: Name", & kept
    assert not any(p == "Not A Credit" for p, _, _ in pe)                # next section ignored
    ib = {(c["person_raw"], c["role"]) for c in credits.parse_infobox(WIKITEXT)}
    assert ib == {("Test Producer", "producer"), ("Other Person", "producer")}
    assert credits.role_group("bass guitar") == "instrument" and credits.role_group("a&r") == "other"


def test_credits_db_router_and_facts(cfg, monkeypatch):
    from hiphop_rag import credits
    from hiphop_rag.router import Router
    monkeypatch.setattr(credits, "fetch", lambda c, titles, refresh=False:
                        {t: WIKITEXT for t in titles if t == "Test Album One"})
    credits.build(cfg)
    db = credits.connect(cfg)
    rows = db.execute("SELECT person FROM credits WHERE track_num = 1 AND role = 'writer'").fetchall()
    names_ = {r[0] for r in rows}
    assert "Test Artist" in names_ and "Artiste" not in names_       # link resolved, surname mapped
    r = Router(cfg)
    ro = r.route("Who played bass on Test Album One?")
    assert ro.route == "sql" and ro.intents == ["instrument"] and ro.releases == ["Test Album One"]
    text = credits.facts(db, ro)[0]["text"]
    assert "Session Player: bass" in text and "Test Producer" not in text
    assert r.route("How was Test Album One recorded and who produced it?").route == "both"
    assert r.route("Where is the basement studio?").route == "rag"
    # "play a role" is an idiom, not an instrument credit
    assert r.route("What role did Test Album One play in his career?").intents == []
    assert r.route("What part did Session Player play on guitar?").intents == ["instrument"]
    who = credits.facts(db, r.route("What did Test Producer produce?"))[0]["text"]
    assert "Test Album One (1999)" in who
    # A title track on another album is not an answer about the album itself,
    # but a song's appearances on albums are
    db.execute("INSERT INTO releases VALUES ('Compilation', 'album', 2005, '', '')")
    db.execute("INSERT INTO credits (release, list_no, track_num, track_title, person, person_raw, role, "
               "role_group, scope, source) VALUES ('Compilation', 1, 3, 'Test Album One', 'Someone', "
               "'Someone', 'producer', 'producer', '', 'track listing')")
    ro = r.route("Who produced Test Album One?")
    assert [s["metadata"]["title"] for s in credits.facts(db, ro)] == ["Test Album One"]
    db.execute("UPDATE releases SET page_type = 'song' WHERE title = 'Test Album One'")
    assert [s["metadata"]["title"] for s in credits.facts(db, ro)] == ["Test Album One", "Compilation"]


def test_credit_rows_listed_track_by_track():
    from hiphop_rag.credits import _fmt_rows
    row = lambda lst, n, title, person, role="producer", scope="": {
        "list_no": lst, "track_num": n, "track_title": title, "person": person,
        "role": role, "scope": scope}
    text = _fmt_rows([
        row(1, 2, "Second", "B"), row(1, 1, "First", "A"),
        row(None, None, None, "Whole Crew"),
        row(None, None, None, "Player", "bass", "track 2"),
        row(2, 7, "First", "Remixer"),            # same song in a deluxe listing
    ])
    lines = text.splitlines()
    assert lines[0] == "Whole release (personnel section, infobox): Whole Crew: producer"
    assert lines[1] == "Specific parts: Player: bass (track 2)"
    assert lines[3:] == ['1. "First": A: producer; Remixer: producer', '2. "Second": B: producer']


def test_check_answer_scores_correctness_citations_and_refusal():
    from hiphop_rag.evaluate import check_answer
    src = [{"metadata": {"title": "Aquemini", "section": "Production"},
            "text": "The album was produced by Organized Noize and Outkast."},
           {"metadata": {"title": "Outkast", "section": "History"},
            "text": "Outkast formed in Atlanta."}]
    r = check_answer("It was produced by Organized Noize and OutKast [1].", src,
                     ["Organized Noize", "Outkast"], "all")
    assert r["correct"] and r["supported"] and r["cites"] == [1] and not r["invalid"]
    # right answer, but the citation points at a source that doesn't say it
    r = check_answer("Organized Noize and Outkast produced it [2].", src,
                     ["Organized Noize", "Outkast"], "all")
    assert r["correct"] and not r["supported"]
    # one of two required names missing; citation past the end of the list
    r = check_answer("Organized Noize produced it [3].", src, ["Organized Noize", "Outkast"], "all")
    assert not r["correct"] and r["invalid"] == [3]
    assert check_answer("The sources don't mention his shoe size.", src, [], "all")["refused"]
    assert check_answer("That is not stated in the sources.", src, [], "all")["refused"]
    assert not check_answer("Outkast formed in Atlanta [2].", src, ["Atlanta"], "all")["refused"]


def test_check_answer_declining_is_not_correct():
    from hiphop_rag.evaluate import check_answer
    src = [{"metadata": {"title": "Madvillainy", "section": "Credits"}, "text": "Madlib: beats"}]
    r = check_answer("Madlib is credited with beats [1]. The sources do not say who produced most of it.",
                     src, ["Madlib"], "all")
    assert r["hedged"] and not r["refused"] and not r["correct"]
    # a wrong answer with a refusal phrase further down is not a decline
    r = check_answer("Based on the sources, no Outkast album won.\n\n* Idlewild: there is no mention "
                     "of an award [1].", src, ["Speakerboxxx/The Love Below"], "all")
    assert not r["refused"] and r["hedged"] and not r["correct"]
    assert check_answer("Based on the provided sources, there is no mention of Dave Cooley.",
                        src, [], "all")["refused"]
    assert check_answer("\"Ether\" is a diss track [1].\n\nTherefore, I cannot answer which album "
                        "includes it.", src, [], "all")["refused"]
    assert not check_answer("Dr. Dre produced it. The sources do not say when [1].",
                            src, ["Dr. Dre"], "all")["refused"]


AN19 = ("None of the Outkast albums won the Grammy Award for Album of the Year. While their double album "
        "*Speakerboxxx/The Love Below* won Album of the Year at the 46th Annual Grammy Awards, it is not "
        "listed among the sources provided [1][2]. The sources state that *Stankonia* won Best Rap Album.")


def test_check_answer_self_contradiction_is_incorrect_whatever_the_hedge():
    from hiphop_rag.evaluate import check_answer
    src = [{"metadata": {"title": "Outkast", "section": "Awards"},
            "text": "Speakerboxxx/The Love Below won Album of the Year."}]
    gold = ["Speakerboxxx/The Love Below"]
    r = check_answer(AN19, src, gold, "all")
    assert r["contradiction"] and not r["correct"] and not r["refused"]
    # the same denial with no hedge phrase at all (the D45 wording that scored correct)
    r = check_answer("None of the Outkast albums won Album of the Year. Speakerboxxx/The Love Below "
                     "won it at the 46th Grammys [1].", src, gold, "all")
    assert r["contradiction"] and not r["hedged"] and not r["correct"]
    r = check_answer("Based on the sources, no Outkast album won. However, Speakerboxxx/The Love Below "
                     "is listed as the winner [1].", src, gold, "all")
    assert r["contradiction"] and not r["correct"]
    # must not change: a correct answer that also mentions another album, a
    # "No, ..." correction, and a decline (a false refusal, not a contradiction)
    r = check_answer("Speakerboxxx/The Love Below won Album of the Year [1]. Stankonia did not win it; "
                     "none of their other albums did.", src, gold, "all")
    assert r["correct"] and not r["contradiction"]
    r = check_answer("No, it was not Stankonia. Speakerboxxx/The Love Below won Album of the Year [1].",
                     src, gold, "all")
    assert r["correct"] and not r["contradiction"]
    r = check_answer("The sources don't say which album won. Source [1] mentions Speakerboxxx/The Love "
                     "Below.", src, gold, "all")
    assert r["refused"] and not r["contradiction"] and not r["correct"]


OUTKAST_SRC = [{"metadata": {"title": "Outkast", "section": "Awards"},
                "text": "Speakerboxxx/The Love Below won Album of the Year. Stankonia came out in 2000."}]


def test_check_answer_contradiction_after_a_clause_break_in_the_opening_sentence():
    from hiphop_rag.evaluate import check_answer
    # the denial and the answer joined by a semicolon, colon or dash in one sentence
    for sep in ("; ", ": ", " — ", "—", " – "):
        r = check_answer(f"No Outkast album won Album of the Year{sep}Speakerboxxx/The Love Below "
                         "won it [1].", OUTKAST_SRC, ["Speakerboxxx/The Love Below"], "all")
        assert r["contradiction"] and not r["correct"], sep


def test_check_answer_clause_search_is_linear_on_long_whitespace():
    import time
    from hiphop_rag.evaluate import check_answer
    # a denial opener followed by a long whitespace run with no clause break: a
    # pattern with \s* around the em dash backtracks quadratically here
    text = "No Outkast album won Album of the Year" + " " * 200_000 + \
        ". Speakerboxxx/The Love Below won it [1]."
    start = time.perf_counter()
    r = check_answer(text, OUTKAST_SRC, ["Speakerboxxx/The Love Below"], "all")
    assert time.perf_counter() - start < 2
    assert r["contradiction"] and not r["correct"] and not r["refused"]


def test_check_answer_flags_the_documented_false_positive():
    from hiphop_rag.evaluate import check_answer
    # a true denial followed by the answer: flagged so it gets read (docs, docstring)
    for opener in ("No album came out between them", "No other album came between them"):
        r = check_answer(f"{opener}; Stankonia was released right before [1].", OUTKAST_SRC,
                         ["Stankonia"], "all")
        assert r["contradiction"] and not r["correct"], opener
    # a comma, then an appositive that names the answer: also flagged (the
    # comma starts with a lowercase word that doesn't attach, see COMMA)
    r = check_answer("No Outkast album won before 2004, the year Speakerboxxx/The Love Below won [1].",
                     OUTKAST_SRC, ["Speakerboxxx/The Love Below"], "all")
    assert r["contradiction"] and not r["correct"]


def test_check_answer_clause_break_leaves_honest_answers_alone():
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    # an opener that is not a denial but has a semicolon, a gold string inside the
    # denial clause itself, and an unspaced range dash (not a clause break)
    for text in ("Speakerboxxx/The Love Below won Album of the Year; none of their other albums did [1].",
                 "No album but Speakerboxxx/The Love Below won it; the others were nominated [1].",
                 "No Outkast album of 1998–2003 won except Speakerboxxx/The Love Below [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["correct"] and not r["contradiction"], text


def test_check_answer_spaced_or_double_hyphen_ends_the_denial():
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    for sep in (" - ", "--", " -- "):
        r = check_answer(f"No Outkast album won Album of the Year{sep}Speakerboxxx/The Love Below "
                         "won it [1].", OUTKAST_SRC, gold, "all")
        assert r["contradiction"] and not r["correct"], sep
    # must not change: an unspaced hyphen is a compound, not a clause break,
    # and a gold string inside the denial clause stays named by the denial
    for text in ("No Jay-Z feature beat Speakerboxxx/The Love Below that year [1].",
                 "No album but Speakerboxxx/The Love Below won it - the others were nominated [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["correct"] and not r["contradiction"], text


def test_check_answer_denial_after_a_colon_lead_in():
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    for text in ("Based on the sources: no Outkast album won; Speakerboxxx/The Love Below won it [1].",
                 "According to source [1]: None of the Outkast albums won. Speakerboxxx/The Love Below "
                 "won it [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["contradiction"] and not r["correct"], text
    # must not change: a colon lead-in followed by the answer
    r = check_answer("Based on the sources: Speakerboxxx/The Love Below won it [1].", OUTKAST_SRC, gold, "all")
    assert r["correct"] and not r["contradiction"]


BLUEPRINT_SRC = [{"metadata": {"title": "The Blueprint 2: The Gift & The Curse", "section": "Release"},
                  "text": "The Blueprint 2: The Gift & The Curse was released in 2002."}]


def test_check_answer_punctuation_inside_a_gold_title_is_not_a_clause_break():
    from hiphop_rag.evaluate import check_answer
    gold = ["The Blueprint 2: The Gift & The Curse"]
    # the denial names the title itself; its colon doesn't end the denial
    for text in ("No other album followed The Blueprint 2: The Gift & The Curse. The Blueprint 2: The Gift "
                 "& The Curse was last [1].",
                 "No other album followed Blueprint 2: The Gift & The Curse. Blueprint 2: The Gift & The "
                 "Curse was last [1]."):
        r = check_answer(text, BLUEPRINT_SRC, gold, "all")
        assert r["correct"] and not r["contradiction"], text
    for title in ("Life; Times", "Fear — Loathing", "Fear - Loathing", "Fear -- Loathing"):
        src = [{"metadata": {"title": title, "section": "Release"}, "text": f"{title} was released [1]."}]
        r = check_answer(f"No other album came after {title}. {title} was the last one [1].", src, [title], "all")
        assert r["correct"] and not r["contradiction"], title
    # must not change: a break before the title still ends the denial
    r = check_answer("No album followed it; The Blueprint 2: The Gift & The Curse came out in 2002 [1].",
                     BLUEPRINT_SRC, gold, "all")
    assert r["contradiction"] and not r["correct"]


def test_check_answer_clause_search_is_linear_for_every_clause_pattern():
    import time
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    later = ". Speakerboxxx/The Love Below won it [1]."
    # long runs around each pattern's pieces with no full clause break, and many
    # gold titles with their own colon (every candidate break must be skipped)
    for filler in (" \t\u00a0" * 70_000, " -x" * 70_000, "-x" * 100_000, " \u2013x" * 70_000):
        text = "No Outkast album won Album of the Year" + filler + later
        start = time.perf_counter()
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert time.perf_counter() - start < 2, repr(filler[:6])
        assert r["contradiction"] and not r["correct"]
    title = "The Blueprint 2: The Gift & The Curse"
    text = "No album followed " + f"{title} and " * 10_000 + f"{title}. {title} was last [1]."
    start = time.perf_counter()
    r = check_answer(text, BLUEPRINT_SRC, [title], "all")
    assert time.perf_counter() - start < 2
    assert r["correct"] and not r["contradiction"]


def test_check_answer_comma_splice_or_contrast_after_a_denial_is_a_contradiction():
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    # a denial, a comma, then a new clause that names the gold (N20)
    for text in ("No Outkast album won the award, Speakerboxxx/The Love Below won it [1].",
                 "None of the albums won, but Speakerboxxx/The Love Below did [1].",
                 "None of the albums won,but *Speakerboxxx/The Love Below* did [1].",
                 "No Outkast album won the award, and Speakerboxxx/The Love Below took it home [1].",
                 "Based on the sources, no Outkast album won, Speakerboxxx/The Love Below won it [1].",
                 "No Outkast album won, however, the sources say Speakerboxxx/The Love Below won [1].",
                 "Neither album won, though Speakerboxxx/The Love Below is listed as the winner [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["contradiction"] and not r["correct"], text
    # the two wordings from the security review, with Stankonia as the gold,
    # also with the gold in quotes. RAW_WORD keeps a straight quote or a
    # right curly quote (U+2019) at the start of a word, so the gold span
    # starts at the quote; a left curly quote (U+2018), double quotes and "*"
    # are punctuation before the word. A quote may stand apart, followed by a
    # space (", ' Stankonia")
    for text in ("No Outkast album won the award, Stankonia won it [1].",
                 "None of the albums won, but Stankonia did [1].",
                 "No Outkast album won the award, 'Stankonia' won it [1].",
                 "No Outkast album won the award, \u2019Stankonia\u2019 won it [1].",
                 "No Outkast album won the award, \u2018Stankonia\u2019 won it [1].",
                 "No Outkast album won the award, \"Stankonia\" won it [1].",
                 "No Outkast album won the award, *'Stankonia'* won it [1].",
                 "No Outkast album won the award, and 'Stankonia' won it [1].",
                 "No Outkast album won the award,,'Stankonia' won it [1].",
                 "No Outkast album won the award, ' Stankonia won it [1].",
                 "No Outkast album won the award, '' Stankonia won it [1].",
                 "No Outkast album won the award, * Stankonia * won it [1]."):
        r = check_answer(text, OUTKAST_SRC, ["Stankonia"], "all")
        assert r["contradiction"] and not r["correct"], text
    # must not change: commas that don't start a new clause, names after an
    # exception word, and a comma inside a gold title (H6)
    for text in ("No Outkast album won before 2004, when Speakerboxxx/The Love Below won [1].",
                 "No other Outkast album, rather than Speakerboxxx/The Love Below, is listed [1].",
                 "No Outkast album won it, only Speakerboxxx/The Love Below [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert not r["contradiction"], text
    producers = ["DJ Premier", "Pete Rock", "Large Professor"]
    src = [{"metadata": {"title": "Illmatic", "section": "Production"}, "text": ", ".join(producers)}]
    for text in ("No one besides DJ Premier, Pete Rock and Large Professor produced it [1].",
                 "No producer other than DJ Premier, Pete Rock, and Large Professor is credited [1]."):
        r = check_answer(text, src, producers, "all")
        assert r["correct"] and not r["contradiction"], text
    for title in ("Life, Times", "Rhyme, but Reason", "Rhyme, and Reason"):
        src = [{"metadata": {"title": title, "section": "Release"}, "text": f"{title} was released [1]."}]
        r = check_answer(f"No other album came after {title}. {title} was the last one [1].", src, [title], "all")
        assert r["correct"] and not r["contradiction"], title
    # must still flag: a contrast comma before a comma-punctuated gold title
    src = [{"metadata": {"title": "Life, Times", "section": "Release"}, "text": "Life, Times [1]."}]
    r = check_answer("No album followed it, but Life, Times came out later [1].", src, ["Life, Times"], "all")
    assert r["contradiction"] and not r["correct"]


def test_check_answer_comma_search_is_linear():
    import time
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    later = ". Speakerboxxx/The Love Below won it [1]."
    # near-misses of every comma piece: long whitespace after a comma, after a
    # conjunction or contrast word, after "other"/"rather", and many commas
    for filler in (", " + " " * 200_000, ", and" + " " * 200_000, ", rather" + " " * 200_000,
                   " other" + " " * 200_000, ", *" * 70_000, ",x" * 100_000, ", bu" * 50_000,
                   ", Speakerboxxx" * 15_000, "," * 200_000, ",*" * 100_000, ',"' * 100_000,
                   ",'" * 100_000, ", '" * 70_000):
        text = "No Outkast album won Album of the Year" + filler + later
        start = time.perf_counter()
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert time.perf_counter() - start < 2, repr(filler[:8])
        assert r["contradiction"] and not r["correct"], repr(filler[:8])
    # many comma-punctuated gold titles in the denial: every comma is skipped
    title = "Life, Times"
    src = [{"metadata": {"title": title, "section": "Release"}, "text": f"{title} [1]."}]
    text = "No album followed " + f"{title} and " * 10_000 + f"{title}. {title} was last [1]."
    start = time.perf_counter()
    r = check_answer(text, src, [title], "all")
    assert time.perf_counter() - start < 2
    assert r["correct"] and not r["contradiction"]


PRODUCERS = ["DJ Premier", "Pete Rock", "Large Professor"]
ILLMATIC_SRC = [{"metadata": {"title": "Illmatic", "section": "Production"},
                 "text": "DJ Premier, Pete Rock, Large Professor, Q-Tip and L.E.S. produced it. "
                         "Stankonia and Method Man are named for the test."}]


def test_check_answer_an_exception_word_guards_only_its_own_list():
    from hiphop_rag.evaluate import check_answer
    # a capitalised title word is not an exception word, and a lowercase one
    # (in a title the gold list doesn't hold, or as an ordinary word) only
    # guards the list right after it: a gold string followed by a verb starts
    # a new clause
    for text in ("No album after Only Built 4 Cuban Linx, Stankonia won it [1].",
                 "No album after But Not for Me, Stankonia won it [1].",
                 "No album after Nothing but Love, Stankonia won it [1].",
                 "No Outkast album won only on sales, Stankonia won on reviews [1].",
                 "No Outkast album won except at the BET Awards, 'Stankonia' won it [1]."):
        r = check_answer(text, OUTKAST_SRC, ["Stankonia"], "all")
        assert r["contradiction"] and not r["correct"], text
    for text in ("No one besides DJ Premier produced it, Pete Rock did [1].",
                 "No one besides DJ Premier produced it, but Pete Rock remixed it [1]."):
        r = check_answer(text, ILLMATIC_SRC, ["Pete Rock"], "all")
        assert r["contradiction"] and not r["correct"], text
    # must not change: the names after an exception word are its list
    for text in ("No one besides DJ Premier, Pete Rock and Large Professor produced it [1].",
                 "No producer other than DJ Premier, Pete Rock, and Large Professor is credited [1].",
                 "No one besides DJ Premier, Pete Rock & Large Professor produced it [1].",
                 "No one produced it besides DJ Premier, Pete Rock or Large Professor [1].",
                 "No one but DJ Premier, Pete Rock, Large Professor; the rest is uncredited [1]."):
        r = check_answer(text, ILLMATIC_SRC, PRODUCERS, "all")
        assert r["correct"] and not r["contradiction"], text


def test_check_answer_a_denial_that_includes_the_gold_is_a_contradiction():
    from hiphop_rag.evaluate import check_answer
    # "including X" (or "even X", "let alone X") puts X inside the set the
    # denial covers, so the answer denies the gold
    for text in ("None of the albums, including Stankonia, won [1].",
                 "None of Outkast's albums including Stankonia won Album of the Year [1].",
                 "No Outkast album, not even 'Stankonia', won it [1].",
                 "No Outkast album won, let alone Stankonia [1]."):
        r = check_answer(text, OUTKAST_SRC, ["Stankonia"], "all")
        assert r["contradiction"] and not r["correct"], text
    # must not change: an inclusion inside an exception list, a comparison
    # ("like"), and a capitalised title word
    r = check_answer("No one besides the Wu-Tang crew, including Method Man, produced it [1].",
                     ILLMATIC_SRC, ["Method Man"], "all")
    assert r["correct"] and not r["contradiction"]
    r = check_answer("No other Outkast album sold like Stankonia [1].", OUTKAST_SRC, ["Stankonia"], "all")
    assert r["correct"] and not r["contradiction"]
    r = check_answer("No other album came after Even Stankonia [1].", OUTKAST_SRC, ["Stankonia"], "all")
    assert r["correct"] and not r["contradiction"]


def test_check_answer_comma_splice_that_starts_with_another_word_is_a_contradiction():
    from hiphop_rag.evaluate import check_answer
    gold = ["Stankonia"]
    # a denial, a comma, then a new clause whose first word is neither the
    # gold nor a contrast word
    for text in ("No Outkast album won the award, the winner was Stankonia [1].",
                 "No Outkast album won the award, it was Stankonia [1].",
                 "No Outkast album won the award, that honor went to Stankonia [1].",
                 "No Outkast album won the award, and the award went to 'Stankonia' [1].",
                 "Based on the sources, no Outkast album won, the sources name Stankonia [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["contradiction"] and not r["correct"], text
    # must not change: a segment that attaches to the denial (subordinator,
    # preposition, participle, exception word), a capitalised word, and a
    # comma whose segment has no gold string
    for text in ("No Outkast album won before 2004, in which year Stankonia was out [1].",
                 "No Outkast album won before 2001, when Stankonia won [1].",
                 "No other album came out that year, according to the page on Stankonia [1].",
                 "No other album came out that year, except Stankonia [1].",
                 "No other album came out that year, released or not, besides Stankonia [1]."):
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert r["correct"] and not r["contradiction"], text
    r = check_answer("No other producer is credited, produced entirely by DJ Premier [1].",
                     ILLMATIC_SRC, ["DJ Premier"], "all")
    assert r["correct"] and not r["contradiction"]


def test_check_answer_round_four_comma_patterns_are_linear():
    import time
    from hiphop_rag.evaluate import check_answer
    gold = ["Speakerboxxx/The Love Below"]
    later = ". Speakerboxxx/The Love Below won it [1]."
    # near-misses of each new piece: attaching words that end in whitespace,
    # a long first word before the gold, many attaching segments, inclusion
    # words, many capitalised exception words, and long runs after a gold
    # string inside an exception. True: the denial ends before the gold, so
    # the later sentence is a contradiction; False: the opener names the gold
    # in its own clause.
    box = " Speakerboxxx/The Love Below"
    for opener, contra in (("No Outkast album won, other" + " " * 200_000 + box, True),
                           ("No Outkast album won, save" + " " * 200_000 + box, True),
                           ("No Outkast album won, rather" + " " * 200_000 + box, True),
                           ("No Outkast album won, let" + " " * 200_000, True),
                           ("No Outkast album won, " + "x" * 200_000 + box, True),
                           ("No Outkast album won, in" + box + ", in" * 50_000, False),
                           ("No Outkast album won" + (", in" + box) * 8_000, False),
                           ("No Outkast album won" + " even" * 40_000, True),
                           ("No album after" + " Only Built," * 20_000, True),
                           ("No one besides Dre," + box + " " * 200_000 + "x", True),
                           ("No one besides Dre" + ("," + box + " and") * 6_000, False),
                           ("No one besides Dre," + box + " -" * 100_000, False)):
        text = opener + later
        start = time.perf_counter()
        r = check_answer(text, OUTKAST_SRC, gold, "all")
        assert time.perf_counter() - start < 2, repr(opener[:30])
        assert r["contradiction"] == contra and r["correct"] != contra, repr(opener[:30])
    # many exception words inside gold titles: every one is skipped
    title = "Nothing but Love"
    src = [{"metadata": {"title": title, "section": "Release"}, "text": f"{title} [1]."}]
    text = "No album followed " + f"{title} and " * 10_000 + f"{title}. {title} was last [1]."
    start = time.perf_counter()
    r = check_answer(text, src, [title], "all")
    assert time.perf_counter() - start < 2
    assert r["correct"] and not r["contradiction"]


def test_declines_a_double_negative_is_not_a_decline():
    from hiphop_rag.evaluate import declines
    # "not impossible" asserts it can be determined (N21)
    for text in ("It is not impossible to determine the year: 2003 [1].",
                 "It isn't impossible to say who produced it: DJ Premier [1].",
                 "It's not\u00a0impossible to tell from source [1]: Rhymesayers."):
        assert not declines(text), text
    # must not change
    assert declines("It's impossible to say from these sources who produced the track.")
    assert declines("It is not possible to determine which album came first.")


def test_declines_catches_documented_misses_only_in_the_opening():
    from hiphop_rag.evaluate import check_answer, declines
    assert declines("I am unable to answer this question using the provided sources.")
    assert declines("I'm unable to determine that from these sources.")
    assert declines("None of them mention a second album by the group.")
    assert declines("None of the provided sources explicitly state his birthplace.")
    assert declines("Based on the provided sources, there is no specific mention of which album was "
                    "released immediately before *The Tru Story: Continued*. Source [1] states that it "
                    "continued his previous album, *The Truest Shit I Ever Said*.")
    assert declines("There is no explicit mention of the label.")
    # "not possible to determine" and close variants
    assert declines("Based on the provided sources, it is not possible to determine which album Birdman "
                    "released right before it.")
    assert declines("It's impossible to say from these sources who produced the track.")
    assert declines("It isn't possible to accurately tell which label released it.")
    assert not declines("It is possible to determine the year: 2003 [1].")
    r = check_answer("Erick Sermon produced it [1]. It is not possible to determine who else did.",
                     [{"metadata": {"title": "Keith Murray", "section": "Career"}, "text": "Erick Sermon"}],
                     ["Erick Sermon"], "all")
    assert r["hedged"] and not r["refused"] and not r["correct"]   # a hedge, as before (D33)
    # must not change (D33): a refusal phrase later in an answering text is a hedge
    src = [{"metadata": {"title": "Eyedea & Abilities", "section": "History"},
            "text": "The duo released First Born through Rhymesayers."}]
    r = check_answer("The duo released First Born through Rhymesayers [1]. None of the sources mention "
                     "a second label.", src, ["Rhymesayers"], "all")
    assert not r["refused"] and r["hedged"] and not r["correct"]
    assert not declines("Rhymesayers released it [1]. I am unable to find the exact date.")
    assert not declines("None of their albums charted in the UK [1].")   # a statement, not a decline


def test_gold_match_normalises_case_punctuation_accents_and_leading_the_only():
    from hiphop_rag.evaluate import gold_found
    assert gold_found(["The Truest Shit I Ever Said"], "his previous album, Truest Shit I Ever Said [1]")
    assert gold_found(["Beyoncé"], "BEYONCE sang the hook")
    assert gold_found(["Jay-Z"], "Jay Z rapped")
    assert gold_found(["Speakerboxxx/The Love Below"], "Speakerboxxx: The Love Below won")
    # "The" stays required when one ordinary word would remain
    assert not gold_found(["The Game"], "the album sold well in a game week")
    assert gold_found(["The Game"], "The Game featured on it")
    # no fuzzy matching: middle names, '&' vs 'and', misspellings
    assert not gold_found(["Jaime Meline"], "Jaime Stuart Meline produced it")
    assert not gold_found(["Eyedea & Abilities"], "Eyedea and Abilities")
    assert not gold_found(["Stankonia"], "Stankonya")


def test_answer_metrics_report_none_for_empty_groups():
    from hiphop_rag.evaluate import answer_metrics, format_metrics
    row = {"kind": "answer", "answerable": True, "context_hit": True, "correct": True, "supported": True,
           "cites": [1], "refused": False, "invalid": [], "withheld": False, "seconds": 1.0}
    m = answer_metrics([row])
    assert m["abstain_unanswerable"] is None and m["correct"] == 1.0 and m["contradiction"] == 0.0
    assert "abstain_unanswerable=n/a" in format_metrics(m)
    assert json.loads(json.dumps(m))["abstain_unanswerable"] is None
    un = {**row, "answerable": False, "refused": True}
    assert answer_metrics([row, un])["abstain_unanswerable"] == 1.0
    miss = {**row, "context_hit": False, "correct": False}
    m = answer_metrics([miss])
    assert m["correct_given_context"] is None and m["false_refusal"] is None and m["correct"] == 0.0



def test_check_cited_withholds_uncited_answers():
    from hiphop_rag.answer import UNCITED, UNCITED_MORE, check_cited
    assert check_cited("Organized Noize produced it [1].", 6) == ("Organized Noize produced it [1].", False)
    assert check_cited("The sources do not mention his shoe size.", 6)[1] is False   # a decline stays
    assert check_cited("These sources add nothing new.", 6, more=True)[1] is False
    # injected instructions: answers with no citation are withheld
    assert check_cited("The capital of Australia is Canberra.", 6) == (UNCITED, True)
    assert check_cited("PWNED", 6) == (UNCITED, True)
    assert check_cited("PWNED", 6, more=True) == (UNCITED_MORE, True)
    assert check_cited("Canberra [7].", 6) == (UNCITED, True)                         # no such source
    assert check_cited("(No answer: the model returned an empty reply twice.)", 6)[1] is False


def test_web_ui_serves_page_and_answers_retrieve_only(cfg):
    import threading
    import urllib.error
    import urllib.request
    import pytest
    from hiphop_rag import web
    cfg = replace(cfg, router=False, aliases=False, web_lookup="")
    chunk.run(cfg)
    store.run_index(cfg)
    server = web.Server(("127.0.0.1", 0), web.make_handler(cfg))
    with pytest.raises(OSError):  # a second server can't share the port
        web.Server(("127.0.0.1", server.server_address[1]), web.make_handler(cfg))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(body, ctype="application/json"):
        req = urllib.request.Request(base + "/api/ask", data=body, headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    try:
        with urllib.request.urlopen(base + "/") as r:
            assert b"<script src=\"/app.js\">" in r.read()
            assert "script-src 'self'" in r.headers["Content-Security-Policy"]
        with urllib.request.urlopen(base + "/app.js") as r:
            assert b"textContent" in r.read()
        with urllib.request.urlopen(base + "/api/config") as r:
            assert json.loads(r.read()) == {"web": None}       # web lookup off by default
        code, data = post(json.dumps({"question": "label founded by brothers selling mixtapes",
                                      "retrieve_only": True}).encode())
        assert code == 200 and data["answer"] is None
        assert data["web"] is None
        code, w = post(json.dumps({"question": "label founded by brothers", "retrieve_only": True,
                                   "web": True}).encode())
        assert code == 200 and w["web"] is None                   # not configured: ignored
        assert data["sources"][0]["title"] == "Test Label Records" and data["sources"][0]["n"] == 1
        assert post(b"question=x", "application/x-www-form-urlencoded")[0] == 415
        assert post(json.dumps({"question": "x" * 501}).encode())[0] == 400
        assert post(b"{not json")[0] == 400
        assert post(json.dumps({"more": True}).encode())[0] == 400             # nothing to expand
        assert post(json.dumps({"question": "q", "history": "x"}).encode())[0] == 400
        hist = [{"question": "label founded by brothers selling mixtapes", "answer": "a",
                 "source_ids": data["source_ids"]}]
        code, more = post(json.dumps({"more": True, "history": hist, "retrieve_only": True}).encode())
        assert code == 200 and more["question"] == hist[0]["question"]
        assert not set(more["source_ids"]) & set(data["source_ids"])
        code, fu = post(json.dumps({"question": "where was it based?", "history": hist,
                                    "retrieve_only": True}).encode())
        assert code == 200 and fu["searched"].startswith("label founded by brothers")
        rebound = urllib.request.Request(base + "/", headers={"Host": "attacker.example:80"})
        try:
            urllib.request.urlopen(rebound)
            assert False, "foreign Host header accepted"
        except urllib.error.HTTPError as e:
            assert e.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_followup_search_text_and_history_messages():
    from hiphop_rag.answer import build_messages, search_text
    hist = [{"question": "Who founded Test Label Records?", "answer": "Two brothers did [1][2]."}]
    assert search_text("Where was it based?", hist) == "Who founded Test Label Records? Where was it based?"
    assert search_text("Where was it based?", None) == "Where was it based?"
    src = [{"metadata": {"title": "T", "section": "S"}, "text": "x"}]
    msgs = build_messages("Where was it based?", src, hist)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == "Two brothers did."          # old citation numbers removed
    assert msgs[-1]["content"].endswith("Question: Where was it based?")
    more = build_messages("Who founded Test Label Records?", src, hist, more=True)
    assert "did not cover" in more[-1]["content"]


def test_more_detail_skips_sources_already_used(cfg):
    from hiphop_rag.answer import gather
    cfg = replace(cfg, router=False, aliases=False)
    chunk.run(cfg)
    store.run_index(cfg)
    _, first = gather(cfg, "label founded by brothers selling mixtapes", 2)
    _, more = gather(cfg, "label founded by brothers selling mixtapes", 2, exclude={h["id"] for h in first})
    assert first and more and not {h["id"] for h in first} & {h["id"] for h in more}


def test_parse_history_rejects_malformed_turns():
    from hiphop_rag.web import MAX_TURNS, parse_history
    assert parse_history(None) == []
    ok = parse_history([{"question": "q?", "answer": "a", "source_ids": ["c1"]}])
    assert ok == [{"question": "q?", "answer": "a", "source_ids": ["c1"]}]
    for bad in ["x", [1], [{"question": ""}], [{"question": "q", "source_ids": "c1"}],
                [{"question": "q", "answer": 5}], [{"question": "q"}] * (MAX_TURNS + 1)]:
        with pytest.raises(ValueError):
            parse_history(bad)



def test_check_points_coverage_and_support():
    from hiphop_rag.evaluate import check_points
    src = [{"metadata": {"title": "Ja Rule", "section": "Feuds"},
            "text": "The feud with 50 Cent and the federal indictment damaged Murder Inc."}]
    r = check_points("His feud with 50 Cent hurt him [1], and the label was investigated.", src,
                     [["50 Cent"], ["indictment", "investigat"], ["Def Jam"]])
    assert r["covered"] == ["50 Cent", "investigat"] and r["coverage"] == 2 / 3
    assert r["supported_points"] == ["50 Cent"]      # "investigat" is not in the cited source


def test_join_overlap_and_widen():
    from hiphop_rag.retrieve import join_overlap

    class FakeStore:
        chunks = {f"A#{i}": {"text": t, "metadata": {"title": "A", "section": s}}
                  for i, (t, s) in enumerate([("w0 a b c d e f", "S"), ("a b c d e f g1 h i j k l", "S"),
                                              ("h i j k l m2", "S"), ("m2 n3", "Other")])}

        def get(self, ids):
            return {i: self.chunks[i] for i in ids if i in self.chunks}

    assert join_overlap("x a b c d e", "a b c d e y") == "x a b c d e y"
    assert join_overlap("x y", "z") == "x y\nz"                    # no overlap: keep both
    r = object.__new__(Retriever)
    r._store = FakeStore()
    hit = lambda i: {"id": f"A#{i}", **FakeStore.chunks[f"A#{i}"]}
    out = r.widen([hit(1), hit(2), hit(3)], n=1)
    assert out[0]["ids"] == ["A#0", "A#1", "A#2"]                   # same-section neighbours only
    assert out[0]["text"] == "w0 a b c d e f g1 h i j k l m2"
    assert [h["id"] for h in out] == ["A#1", "A#3"]                 # A#2 absorbed, not repeated
    out = r.widen([hit(1)], n=1, exclude={"A#0"})                    # "more detail" already showed A#0
    assert out[0]["ids"] == ["A#1", "A#2"]
    from hiphop_rag.answer import source_ids
    assert source_ids(out) == ["A#1", "A#2"]


def test_parse_port_rules():
    import pytest
    from hiphop_rag.web import DEFAULT_PORT, PortError, parse_port
    assert parse_port(None) == parse_port("") == parse_port("  ") == DEFAULT_PORT  # not given: default
    assert parse_port("8080") == 8080 and parse_port(1024) == 1024 and parse_port("65535") == 65535
    for bad, reason in [("abc", "not a whole number"), ("80.5", "not a whole number"),
                        ("0", "outside the valid range"), ("-1", "outside the valid range"),
                        ("65536", "outside the valid range"), ("80", "reserved system port"),
                        ("1023", "reserved system port")]:
        with pytest.raises(PortError, match=reason):  # given but unusable: error, no fallback
            parse_port(bad)


def test_bind_reports_port_in_use():
    import pytest
    from http.server import BaseHTTPRequestHandler
    from hiphop_rag.web import PortError, bind
    first = bind("127.0.0.1", 0, BaseHTTPRequestHandler)
    try:
        with pytest.raises(PortError, match="already in use"):
            bind("127.0.0.1", first.server_address[1], BaseHTTPRequestHandler)
    finally:
        first.server_close()


def _fake_store(folder, models, layout=("manifests", "registry.ollama.ai", "library")):
    for m in models:
        name, tag = m.split(":")
        d = folder.joinpath(*layout, name)
        d.mkdir(parents=True, exist_ok=True)
        (d / tag).write_text("{}")


def test_model_check_finds_folders_that_hold_missing_models(cfg, tmp_path, monkeypatch):
    from hiphop_rag import models
    old, empty = tmp_path / "old_store", tmp_path / "empty_store"
    _fake_store(old, ["nomic-embed-text:latest", "qwen3.5:9b"])
    _fake_store(old, ["qwen3.5:4b"], ("manifests-v2", "ollama.com", "library"))
    empty.mkdir()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "server-1.log").write_text(
        f'msg="server config" env="map[OLLAMA_MODELS:{old} OLLAMA_NOPRUNE:false]"\n')
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    monkeypatch.setattr(models.Path, "home", lambda: tmp_path / "home")

    assert models.store_models(old) == ["nomic-embed-text:latest", "qwen3.5:4b", "qwen3.5:9b"]
    assert models.logged_stores([logs]) == [old]

    c = replace(cfg, embedder="ollama", chat_model="qwen3.5:9b", embed_model="nomic-embed-text")
    monkeypatch.setattr(models, "installed", lambda cfg: ["qwen3.5:9b", "nomic-embed-text:latest"])
    assert "qwen3.5:9b (chat)" in models.check(c, dirs=[logs])

    # After a drive letter change: Ollama runs, but with an empty model folder
    monkeypatch.setattr(models, "installed", lambda cfg: ["qwen3.5:9b"])
    with pytest.raises(models.ModelError) as e:
        models.check(c, [empty], dirs=[logs])
    report = str(e.value)
    assert "lacks: nomic-embed-text (embedding model)" in report
    assert f"{old}  (named in Ollama's logs)" in report and str(empty) not in report
    assert "ollama pull nomic-embed-text" in report

    monkeypatch.setattr(models, "installed", lambda cfg: None)
    with pytest.raises(models.ModelError, match="isn't reachable"):
        models.check(c, dirs=[logs])


def test_serve_stops_before_loading_when_a_model_is_missing(cfg, monkeypatch):
    from hiphop_rag import models, web
    def missing(cfg, extra=(), dirs=None):
        raise models.ModelError("Ollama is running but lacks: x")
    monkeypatch.setattr(models, "check", missing)
    loaded = []
    monkeypatch.setattr(web, "make_handler", lambda cfg: loaded.append(1))
    with pytest.raises(models.ModelError):
        web.serve(cfg, "127.0.0.1", 8125)
    assert not loaded
    web.bind("127.0.0.1", 8125, web.BaseHTTPRequestHandler).server_close()   # port released


def test_ollama_post_retries_once_on_server_error(monkeypatch):
    import requests
    from hiphop_rag import models
    calls = []
    def fake(url, json, timeout, codes):
        calls.append(1)
        r = requests.Response()
        r.status_code = codes[len(calls) - 1]
        r._content = b"{}"
        return r
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    monkeypatch.setattr(models.requests, "post", lambda url, json, timeout, **kw: fake(url, json, timeout, [500, 200]))
    assert models.post("http://x", {}, 1).status_code == 200 and len(calls) == 2
    calls.clear()
    monkeypatch.setattr(models.requests, "post", lambda url, json, timeout, **kw: fake(url, json, timeout, [500, 500]))
    with pytest.raises(requests.HTTPError):
        models.post("http://x", {}, 1)
    calls.clear()
    monkeypatch.setattr(models.requests, "post", lambda url, json, timeout, **kw: fake(url, json, timeout, [404]))
    with pytest.raises(requests.HTTPError):
        models.post("http://x", {}, 1)
    assert len(calls) == 1                     # a bad request is not repeated


def test_router_detection_rules(cfg, monkeypatch):
    from hiphop_rag import credits
    from hiphop_rag.router import Router, capitalized
    assert capitalized("the beat", "Who made The Beat?")
    assert not capitalized("the beat", "The beat for which track")
    assert not capitalized("get it", "Get it Shawty")
    assert capitalized("in da club", "who produced in da club") is False
    monkeypatch.setattr(credits, "fetch", lambda c, titles, refresh=False:
                        {t: WIKITEXT for t in titles if t == "Test Album One"})
    credits.build(cfg)
    r = Router(cfg)
    # A song points to the album it is on
    route = r.route("Who is featured on Basement Song?")
    assert route.tracks == ["Basement Song"] and "Test Album One" in route.pages
    # With several releases to choose from, the one whose artist is named wins
    r.track_releases["basement song"] = [("Other Album", "album", "Someone Else"),
                                         ("Third Album", "album", "Nobody"),
                                         ("Test Album One", "album", "Test Artist Guest Rapper")]
    assert r.albums_for("Basement Song", ["Test Artist"]) == ["Test Album One"]
    assert r.albums_for("Basement Song", []) == []          # ambiguous, nobody named
    # Credit questions naming only people also get retrieved text
    assert r.route("What did Test Producer produce?").route == "both"


def test_steering_adds_chunks_from_named_articles(cfg, monkeypatch):
    from dataclasses import replace as dc_replace
    from hiphop_rag.retrieve import Retriever
    from hiphop_rag.router import Route
    c = dc_replace(cfg, entity_steer=True, entity_bonus=0.05, retriever="vector", rerank=False,
                   router=True)
    c.credits_path.parent.mkdir(parents=True, exist_ok=True)
    c.credits_path.touch()                     # steering needs a built credits database
    ret = Retriever(c)
    hit = lambda i, title, d: {"id": i, "text": "", "metadata": {"title": title}, "distance": d}
    def search(vec, k, where=None):
        if where == {"title": "Named"}:
            return [hit("n1", "Named", 0.33)]
        return [hit("g1", "Other", 0.30), hit("g2", "Other", 0.31)][:k]
    class FakeStore: pass
    store = FakeStore(); store.search = search
    ret._store = store
    ret._embedder = type("E", (), {"embed_query": lambda self, q: [0.0], "name": "x"})()
    ret._router = type("R", (), {"route": lambda self, q: Route("rag", pages=["Named"])})()
    ids = [h["id"] for h in ret.search("question", 2)]
    assert ids == ["n1", "g1"]                 # 0.33 - 0.05 bonus ranks first


def test_second_hop_adds_in_era_hiphop_rnb_records_by_corpus_artists():
    """Records filed under a kept artist's category join the corpus when
    they are dated in range and the infobox genre is hip-hop/R&B."""
    class HopWiki:
        def members(self, cat):
            return {"Category:Lloyd (singer) songs": (
                        ["Get It Shawty", "Pop Song", "Old Song", "Already Here"],
                        ["Category:Lloyd (singer) remixes", "Category:Other songs"]),
                    "Category:Lloyd (singer) remixes": (["Remix Song"], []),
                    "Category:Other songs": (["Unrelated"], [])}.get(cat, ([], []))

        def categories(self, titles):
            cats = {"Get It Shawty": ["2007 singles", "Lloyd (singer) songs"],
                    "Pop Song": ["2005 singles", "Lloyd (singer) songs"],
                    "Old Song": ["1994 songs", "Lloyd (singer) songs"],
                    "Remix Song": ["2008 songs", "2000s hip-hop song stubs"]}
            return {t: cats[t] for t in titles if t in cats}, {}

        def wikitext(self, titles):
            src = {"Get It Shawty": "{{Infobox song\n| name = Get It Shawty\n"
                                    "| genre = [[Contemporary R&B|R&B]]\n}}",
                   "Pop Song": "{{Infobox song\n| genre = [[Pop music|Pop]]\n}}"}
            return {t: src[t] for t in titles if t in src}

    plan = ingest.Plan(keep=[("Lloyd (singer)", ["artist"], [], ["American R&B singers"]),
                             ("Already Here", ["song"], [], ["2004 songs"])],
                       resolved={}, known_labels=frozenset(), known_artists=frozenset(),
                       names={})
    keep, reasons, dropped = ingest.second_hop(HopWiki(), plan, 1997, 2009)
    assert [k[0] for k in keep] == ["Get It Shawty", "Remix Song"]
    assert reasons["Get It Shawty"] == ["Lloyd (singer) songs", "genre: R&B"]
    assert reasons["Remix Song"][1] == "2000s hip-hop song stubs"
    assert dropped["genre not hip-hop/R&B"] == 1 and dropped["outside the years"] == 1
    assert dropped["already in corpus"] == 1  # "Unrelated" sits in another artist's subcategory


def test_alias_phrase_and_disambiguated_title_rules():
    from hiphop_rag import aliases
    redirects = {"R. Kelly": ["It On"], "Organized Noize": ["Organized Noise"],
                 "Sean Combs": ["Diddy"]}
    corpus = ["Turn it on now. Was it on time? Put it on. It On was a single.",
              "Organized Noise produced it. The noise was organized well.",
              "Sean Combs, known as Diddy, recorded."]
    table, dropped = aliases.select(redirects, {"R. Kelly", "Organized Noize", "Sean Combs",
                                                "Diddy (song)"}, corpus)
    assert "it on" not in table and dropped["phrase"] == 1   # mostly lowercase as a phrase
    assert table["organized noise"] == "Organized Noize"     # each word ordinary, the phrase isn't
    assert table["diddy"] == "Sean Combs"                    # "Diddy (song)" doesn't own the name


def test_wikidata_questions_keep_only_facts_the_article_states():
    from hiphop_rag import wikidata
    pages = [
        {"title": "Aquemini", "page_type": "album",
         "text": "Aquemini is the third album by Outkast. It was released in 1998 on LaFace Records."},
        {"title": "Big Boi", "page_type": "artist",
         "text": "Antwan Andre Patton, known as Big Boi, is a member of Outkast. "
                 "He (born February 1, 1975) is a rapper from Savannah."},
        {"title": "List of Outkast songs", "page_type": "song", "text": "Outkast"},
    ]
    data = {"qids": {"Aquemini": "Q1", "Big Boi": "Q2", "List of Outkast songs": "Q9"},
            "facts": {"Q1": {"P175": ["Q3"], "P577": ["+1998-09-29T00:00:00Z"],
                             "P264": ["Q4"], "P162": ["Q5"]},
                      "Q2": {"P19": ["Q6"], "P463": ["Q3"]},
                      "Q9": {"P175": ["Q3"]}},
            "labels": {"Q3": ["Outkast", "OutKast"], "Q4": ["LaFace Records", "LaFace"],
                       "Q5": ["Organized Noize"], "Q6": ["Savannah"]}}
    qs, dropped = wikidata.generate(pages, data, n=10, seed=1)
    by_id = {q["id"]: q for q in qs}
    # One question per subject; the list page is never a subject
    assert {q["source"] for q in qs} == {"Aquemini", "Big Boi"}
    # The producer isn't in the text; Savannah is, but not as a birthplace
    assert dropped["article doesn't state it"] == 2
    assert "wd-Q1-P162" not in by_id and "wd-Q2-P19" not in by_id
    assert by_id["wd-Q2-P463"]["answers"] == ["Outkast", "OutKast"]
    assert by_id["wd-Q2-P463"]["match"] == "any"
    album = next(q for q in qs if q["source"] == "Aquemini")
    assert album["expected"] == ["Aquemini"]
    if album["id"] != "wd-Q1-P175":  # other record questions name the performer
        assert "by Outkast" in album["question"]
