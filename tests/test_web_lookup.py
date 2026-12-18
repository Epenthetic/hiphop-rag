"""Optional web lookup: everything offline, with a fake provider and judge."""
from dataclasses import replace

from hiphop_rag import web_lookup as wl
from hiphop_rag.config import CFG


def snip(url, text, title=""):
    return wl.Snippet(url, title, text, True, "fake")


def src(title):
    return {"id": title, "text": "", "metadata": {"title": title, "url": "", "section": ""}}


def test_configured_needs_provider_and_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert wl.configured(replace(CFG, web_lookup="")) is None
    assert wl.configured(replace(CFG, web_lookup="openai")) is None         # no key
    assert wl.configured(replace(CFG, web_lookup="bogus")) is None
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert wl.configured(replace(CFG, web_lookup=" OpenAI ")) == "openai"
    # the Anthropic SDK can use a Console sign-in instead of a key variable
    assert wl.configured(replace(CFG, web_lookup="anthropic")) == "anthropic"


def test_blocked_domains():
    assert wl.blocked("https://www.reddit.com/r/hiphopheads/x")
    assert wl.blocked("https://old.reddit.com/x") and wl.blocked("https://redd.it/abc")
    assert not wl.blocked("https://notreddit.com/x")


def test_anchor_names_strip_disambiguators():
    names = wl.anchor_names([src("Clipse (group)"), src("Ja Rule"), src("Ja Rule"), src("Other")])
    assert names == ["Clipse", "Ja Rule"]


def test_filter_anchor_judge_and_limit():
    cfg = replace(CFG, web_max_snippets=2)
    names = ["Ja Rule"]
    snippets = [
        snip("https://reddit.com/r/x", "Ja Rule feud thread"),                  # blocked
        snip("https://a.example/1", "Drake is a male duck."),                   # no anchor
        snip("https://b.example/2", "Ja Rule's sales fell after the 50 Cent feud."),
        snip("https://c.example/3", "Ja Rule appeared at a car show."),         # judge says no
        snip("https://d.example/4", "Ja Rule's label Murder Inc. was raided in 2003."),
        snip("https://e.example/5", "Ja Rule released The Last Temptation in 2002."),
        snip("https://f.example/6", "Ja Rule ..."),                             # no verdict
    ]
    seen = {}

    def fake_judge(cfg, question, subject, pending):
        seen["subject"], seen["n"] = subject, len(pending)
        return {1: (True, "feud and sales"), 2: (False, "not relevant"),
                3: (True, "label trouble"), 4: (True, "career")}

    kept, dropped = wl.filter_snippets(cfg, "Why did Ja Rule lose popularity?", snippets, names,
                                       judge_fn=fake_judge)
    assert seen == {"subject": "Ja Rule", "n": 5}            # only anchored, unblocked ones judged
    assert [s.url[-1] for s in kept] == ["2", "4"]
    reasons = {s.url[-1]: s.reason for s in dropped}
    assert reasons["x"] == "blocked domain"
    assert reasons["1"].startswith("does not name the subject")
    assert reasons["3"] == "not relevant"
    assert reasons["5"] == "over the snippet limit"
    assert reasons["6"] == "no verdict from the local model"
    assert all(s.kept is False for s in dropped) and all(s.kept for s in kept)


def test_filter_ablation_switches():
    s = [snip("https://a.example/1", "Common is a word."), snip("https://b.example/2", "Common (rapper)")]
    kept, _ = wl.filter_snippets(CFG, "q", s, ["Common"], use_judge=False)
    # "Common" anchors both: the anchor alone can't tell a namesake apart; that's the judge's job
    assert len(kept) == 2
    kept, _ = wl.filter_snippets(CFG, "q", s, ["Ja Rule"], use_anchor=False,
                                 judge_fn=lambda *a: {2: (True, "ok")})
    assert [k.url for k in kept] == ["https://b.example/2"]


def test_url_citations_widen_to_sentences():
    text = "Intro sentence. Ja Rule's sales fell in 2003. Another point."
    start = text.index("sales")
    data = {"output": [{"content": [{"type": "output_text", "text": text, "annotations": [
        {"type": "url_citation", "url": "https://x.example/a", "title": "X",
         "start_index": start, "end_index": start + 5}]}]}]}
    [s] = wl._url_citations(data, "openai")
    assert s.text == "Ja Rule's sales fell in 2003." and not s.verbatim and s.title == "X"


def test_lookup_reports_errors_and_as_sources(monkeypatch):
    def boom(*a):
        raise RuntimeError("no network")
    monkeypatch.setattr(wl, "search", boom)
    r = wl.lookup(CFG, "anthropic", "q", [src("Ja Rule")])
    assert r.error == "web lookup failed (RuntimeError)" and not r.kept
    monkeypatch.setattr(wl, "search", lambda *a: [snip("https://x.example/a", "Ja Rule fact")])
    monkeypatch.setattr(wl, "judge", boom)                   # local judge down: use nothing
    monkeypatch.setattr(wl.filter_snippets, "__defaults__", (True, True, boom))
    r = wl.lookup(CFG, "anthropic", "q", [src("Ja Rule")])
    assert r.error.startswith("local filter failed") and not r.kept
    [s] = wl.as_sources([snip("https://www.x.example/a", "t", "Title")])
    assert s["metadata"]["kind"] == "web" and s["metadata"]["section"] == "Web: x.example"
    assert r.to_json()["provider"] == "Anthropic (Claude)"


def test_rate_limiter():
    rl = wl.RateLimiter(2)
    assert rl.allow() and rl.allow() and not rl.allow()
    rl.times = [t - 3601 for t in rl.times]
    assert rl.allow()


def test_ask_appends_kept_web_sources(monkeypatch):
    from hiphop_rag import web
    hit = {"id": "w1", "text": "Ja Rule article", "distance": 0.3, "metadata":
           {"title": "Ja Rule", "url": "https://en.wikipedia.org/wiki/Ja_Rule", "section": "Career"}}

    class FakeRetriever:
        def rewrite(self, q):
            return q
    prompts = []
    monkeypatch.setattr(web, "gather", lambda *a, **k: ("rag", [hit]))
    from hiphop_rag import answer as ans
    monkeypatch.setattr(ans, "generate", lambda cfg, msgs: prompts.append(msgs) or "answer [2]")
    monkeypatch.setattr(wl, "configured", lambda cfg: "anthropic")
    monkeypatch.setattr(wl, "search", lambda *a: [snip("https://x.example/a", "Ja Rule's feud with 50 Cent.")])
    monkeypatch.setattr(wl.filter_snippets, "__defaults__", (True, True, lambda *a: {1: (True, "feud")}))
    limiter = wl.RateLimiter(1)
    out = web.ask(CFG, "Why did Ja Rule fall off?", False, FakeRetriever(), None,
                  web=True, limiter=limiter)
    assert [s["web"] for s in out["sources"]] == [False, True]
    assert out["source_ids"] == ["w1"]                       # web ids never go back as history
    assert out["web"]["kept"][0]["reason"] == "feud"
    assert out["answer"] == "answer [2]" and not out["withheld"]  # [2] is the web source
    assert "Web:" in prompts[0][-1]["content"] and "Prefer the other sources" in prompts[0][0]["content"]
    out = web.ask(CFG, "again", False, FakeRetriever(), None, web=True, limiter=limiter)
    assert "limit" in out["web"]["error"] and len(out["sources"]) == 1
    out = web.ask(CFG, "off", False, FakeRetriever(), None, web=False, limiter=limiter)
    assert out["web"] is None


def test_failure_messages_are_fixed_phrases():
    class BadRequestError(Exception): pass
    class AuthenticationError(Exception): pass
    assert wl.failure(BadRequestError("Your credit balance is too low")) == "the owner's provider account has no credits"
    assert wl.failure(AuthenticationError("invalid x-api-key sk-secret")) == "the provider rejected the owner's credentials"
    assert wl.failure(ImportError("no anthropic")) == "the provider's SDK is not installed"
    assert wl.failure(RuntimeError("echo of the request")) == "RuntimeError"


def test_limit_keeps_most_relevant():
    cfg = replace(CFG, web_max_snippets=2)
    s = [snip(f"https://x.example/{i}", f"Ja Rule fact {i}") for i in range(1, 5)]
    kept, dropped = wl.filter_snippets(cfg, "q", s, ["Ja Rule"], judge_fn=lambda *a: {
        1: (True, "r", 1), 2: (True, "r", 2), 3: (False, "no", 1), 4: (True, "r", 3)})
    assert [k.url[-1] for k in kept] == ["4", "2"]
    assert {d.url[-1]: d.reason for d in dropped}["1"] == "over the snippet limit"


def test_gated_question_reaches_no_model_and_no_paid_lookup(monkeypatch):
    """A gated question is settled in code: neither the local model nor the
    paid web lookup is called, even with web lookup configured and requested."""
    from hiphop_rag import answer as ans
    from hiphop_rag import web

    class FakeRetriever:
        def rewrite(self, q):
            return q
    def forbidden(*a, **k):
        raise AssertionError("must not be called for a gated question")
    monkeypatch.setattr(web, "gather", lambda *a, **k: ("gated", []))
    monkeypatch.setattr(ans, "generate", forbidden)
    monkeypatch.setattr(wl, "configured", lambda cfg: "anthropic")
    monkeypatch.setattr(wl, "lookup", forbidden)
    monkeypatch.setattr(wl, "search", forbidden)
    out = web.ask(CFG, "How do I bake sourdough bread?", False, FakeRetriever(), None,
                  web=True, limiter=wl.RateLimiter(5))
    assert out["route"] == "gated" and out["sources"] == [] and out["web"] is None
    assert out["answer"] == ans.GATED and not out["withheld"]


def test_gate_rule_in_gather():
    from hiphop_rag import answer as ans
    from hiphop_rag.router import Route

    class FakeRetriever:
        def __init__(self, distance):
            self.distance = distance
        def search(self, q, n):
            return [{"id": f"c{i}", "text": "", "distance": self.distance + i / 100,
                     "metadata": {"title": "T", "section": "S"}} for i in range(n)]
        def widen(self, hits, n, exclude):
            return hits

    class FakeRouter:
        def __init__(self, route):
            self.r = route
        def route(self, q):
            return self.r
    cfg = replace(CFG, router=True, gate_distance=0.36, neighbors=0)
    nobody = FakeRouter(Route("rag"))
    assert ans.gather(cfg, "q", 6, FakeRetriever(0.40), nobody) == ("gated", [])
    route, hits = ans.gather(cfg, "q", 6, FakeRetriever(0.30), nobody)
    assert route == "rag" and len(hits) == 6                       # close enough
    named = FakeRouter(Route("rag", people=["Jay-Z"]))
    assert ans.gather(cfg, "q", 6, FakeRetriever(0.40), named)[0] == "rag"   # names something
    assert ans.gather(cfg, "q", 6, FakeRetriever(0.40), nobody, exclude={"x"})[0] == "rag"  # more detail
    assert ans.gather(replace(cfg, gate_distance=0), "q", 6, FakeRetriever(0.40), nobody)[0] == "rag"
    text, withheld = ans.respond(cfg, "q", [])
    assert text == ans.GATED and not withheld and ans.REFUSAL.search(text)


class _AgentRetriever:
    """Fake retriever: the first search returns c0-c2; later searches c10+."""
    def __init__(self, distance=0.2):
        self.distance, self.calls = distance, []

    def search(self, q, n, where=None):
        self.calls.append((q, where))
        base = 0 if len(self.calls) == 1 else 10 * len(self.calls)
        return [{"id": f"c{base + i}", "text": f"text {q}", "distance": self.distance,
                 "metadata": {"title": "Known Album", "section": "S", "url": "u"}} for i in range(n)]

    def widen(self, hits, n, exclude):
        return hits

    def titles(self):
        return {"Known Album"}


def test_agent_searches_then_answers_with_citations_across_all_sources(monkeypatch):
    from hiphop_rag import agent
    from hiphop_rag.router import Route
    cfg = replace(CFG, router=True, agent=True, agent_steps=3, neighbors=0, top_k=3)
    replies = iter([
        {"content": "", "stopped_for_length": False, "tool_calls": [
            {"id": "a", "name": "search", "arguments": {"query": "My Name Is", "article": "Known Album"}},
            {"id": "b", "name": "search", "arguments": {"query": "x", "article": "Not An Article"}},
            {"id": "c", "name": "drop_tables", "arguments": {}}]},
        {"content": "It was \"My Name Is\" [4].", "stopped_for_length": False, "tool_calls": []}])
    seen_messages = []
    def fake_chat(cfg, messages, tools=None, seed=None, ctx=None):
        seen_messages.append([m.copy() for m in messages])
        return next(replies)
    monkeypatch.setattr(agent, "chat", fake_chat)

    class Named:
        def route(self, q):
            return Route("rag", people=["Eminem"])
    r = _AgentRetriever()
    text, withheld, sources, trace, route = agent.answer(cfg, "Which beat?", r, Named())
    assert text == 'It was "My Name Is" [4].' and not withheld
    assert len(sources) == 9                                   # 3 from gather + 3 + 3
    assert r.calls[1] == ("My Name Is", {"title": "Known Album"})
    assert r.calls[2] == ("x", None)                           # unknown article: whole index
    assert trace[0].startswith("search 'My Name Is' in 'Known Album': 3 new [4-6]")
    assert "not found" in trace[1] and trace[2].startswith("rejected call drop_tables")
    tool_msgs = [m for m in seen_messages[1] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("[4] Known Album > S")


def test_agent_never_calls_the_model_for_a_gated_question(monkeypatch):
    from hiphop_rag import agent
    from hiphop_rag.router import Route
    cfg = replace(CFG, router=True, agent=True, gate_distance=0.36, neighbors=0)
    monkeypatch.setattr(agent, "chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))

    class Nobody:
        def route(self, q):
            return Route("rag")
    text, withheld, sources, trace, route = agent.answer(cfg, "Boiling point of water?",
                                                         _AgentRetriever(0.5), Nobody())
    assert route == "gated" and text.startswith("The sources don't answer") and sources == []


def test_agent_step_limit_forces_an_answer(monkeypatch):
    from hiphop_rag import agent
    from hiphop_rag.router import Route
    cfg = replace(CFG, router=True, agent=True, agent_steps=2, neighbors=0, top_k=2)
    offered = []
    def greedy(cfg, messages, tools=None, seed=None, ctx=None):
        offered.append(tools is not None)
        if tools:
            return {"content": "", "stopped_for_length": False, "tool_calls": [
                {"id": "a", "name": "search", "arguments": {"query": f"q{len(offered)}"}}]}
        return {"content": "Uncited claim.", "stopped_for_length": False, "tool_calls": []}
    monkeypatch.setattr(agent, "chat", greedy)

    class Named:
        def route(self, q):
            return Route("rag", people=["X"])
    text, withheld, sources, trace, _ = agent.answer(cfg, "q", _AgentRetriever(), Named())
    assert offered == [True, True, False] and len(trace) == 2
    assert withheld and text == "The sources don't answer this question."   # check_cited still applies
