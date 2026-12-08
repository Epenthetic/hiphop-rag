"""Optional web lookup through a cloud model, filtered by the local model.

Off by default. The app owner turns it on by setting WEB_LOOKUP to
"anthropic", "openai" or "gemini" and that provider's API key variable
(ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY; for Anthropic a Console
sign-in with `ant auth login` also works). Visitors never see or
supply a key; they see a checkbox and a notice that their question goes to
the provider.

What enters the pipeline is a list of Snippets (URL, title, text), never the
cloud model's answer as a whole:
- Claude's web search cites pages with `cited_text`, a quote from the page,
  so its snippets are verbatim (verbatim=True).
- OpenAI and Gemini attach URLs to spans of their own answer; the span is
  the provider's wording, not a quote (verbatim=False), and is labelled so.

Then two local filters, both required (filter_snippets):
1. anchor: the snippet must name the question's subject (an artist, album or
   label found by local retrieval) and must not come from a blocked domain.
   Cheap and deterministic; catches off-topic pages outright.
2. judge: the local chat model reads each remaining snippet with the
   question and keeps it only if it is about the same subject (not a
   namesake: Drake the bird, "the game" the sport) and helps answer the
   question, and rates its relevance 1-3; the snippet limit keeps the most
   relevant. The model's one-line reason is shown for every discard.
Kept snippets become extra sources labelled as web results; the answer
prompt tells the model to prefer the Wikipedia sources.

The SDKs are optional dependencies, imported only when a provider is used
(requirements-web.txt)."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

import requests

from .aliases import norm
from .config import Config

PROVIDERS = {
    # name: (key variable, default model, label shown to visitors)
    # Haiku for Anthropic: the job is finding and quoting pages, and every search
    # result enters the context (60k input tokens on one test question).
    "anthropic": ("ANTHROPIC_API_KEY", "claude-haiku-5-5", "Anthropic (Claude)"),
    "openai": ("OPENAI_API_KEY", "gpt-6.2-astra", "OpenAI (ChatGPT)"),
    "gemini": ("GEMINI_API_KEY", "gemini-4-hydrogen", "Google (Gemini)"),
}
# Reddit's terms forbid scraping and redistribution without written consent.
# Wikipedia is already the local corpus: web results from it only repeat it.
BLOCKED_DOMAINS = ["reddit.com", "redd.it", "wikipedia.org"]
MAX_SNIPPET_CHARS = 1200

PROMPT = """Search the web for reliable sources on this question about hip-hop (1997-2009):

{question}

{subject_line}Cite the sources for every fact. Prefer interviews, reputable music press and
official sources. Keep the answer short: it is used only to collect cited sources."""


@dataclass
class Snippet:
    url: str
    title: str
    text: str
    verbatim: bool               # True: quoted from the page; False: the provider's wording
    provider: str
    kept: bool | None = None     # set by filter_snippets
    reason: str = ""             # why it was kept or discarded

    @property
    def domain(self) -> str:
        return (urlparse(self.url).hostname or "").removeprefix("www.")


@dataclass
class Lookup:
    """Result of one web lookup, for the UI and the eval."""
    provider: str
    kept: list[Snippet] = field(default_factory=list)
    discarded: list[Snippet] = field(default_factory=list)
    error: str = ""

    def to_json(self) -> dict:
        return {"provider": PROVIDERS[self.provider][2] if self.provider in PROVIDERS else self.provider,
                "kept": [asdict(s) | {"domain": s.domain} for s in self.kept],
                "discarded": [asdict(s) | {"domain": s.domain} for s in self.discarded],
                "error": self.error}


def configured(cfg: Config) -> str | None:
    """The provider name if the owner turned web lookup on and set its key.
    Anthropic's SDK also finds a Console sign-in (`ant auth login`) without
    a key variable, so WEB_LOOKUP=anthropic alone is enough; if no credential
    exists, each lookup reports an error and the answer uses Wikipedia only."""
    name = cfg.web_lookup.strip().lower()
    if name == "anthropic" or (name in PROVIDERS and os.environ.get(PROVIDERS[name][0])):
        return name
    return None


def blocked(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


class RateLimiter:
    """At most `limit` lookups per rolling hour, across all visitors: the
    owner pays for each one."""

    def __init__(self, limit: int):
        self.limit, self.times, self.lock = limit, [], threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            now = time.time()
            self.times = [t for t in self.times if now - t < 3600]
            if len(self.times) >= self.limit:
                return False
            self.times.append(now)
            return True


# ---------------------------------------------------------------- providers

def search(cfg: Config, provider: str, question: str, subject: str | None) -> list[Snippet]:
    """Ask the provider's web search for cited sources; return the snippets."""
    model = cfg.web_model or PROVIDERS[provider][1]
    prompt = PROMPT.format(question=question,
                           subject_line=f"The question is about {subject}.\n\n" if subject else "")
    fn = {"anthropic": _anthropic, "openai": _openai, "gemini": _gemini}[provider]
    snippets = fn(cfg, model, prompt)
    out, seen = [], set()
    for s in snippets:
        s.text = " ".join(s.text.split())[:MAX_SNIPPET_CHARS]
        key = (s.url, s.text)
        if s.url.startswith("https://") and s.text and key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _anthropic(cfg: Config, model: str, prompt: str) -> list[Snippet]:
    import anthropic
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY from the environment
    messages = [{"role": "user", "content": prompt}]
    # The basic search tool, not web_search_20260318: that one filters results
    # by running code and, tested here, often ended with an answer citing
    # nothing. The local filter does the filtering anyway.
    tools = [{"type": "web_search_20250305", "name": "web_search",
              "max_uses": cfg.web_max_searches, "blocked_domains": BLOCKED_DOMAINS}]
    request = dict(model=model, max_tokens=16000, tools=tools, output_config={"effort": "medium"},
                   betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    response = client.beta.messages.create(messages=messages, **request)
    for _ in range(5):  # server tools can pause a long turn; resume it
        if response.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": response.content})
        response = client.beta.messages.create(messages=messages, **request)
    if response.stop_reason == "refusal":
        return []
    out = []
    for block in response.content:
        if block.type != "text":
            continue
        for c in getattr(block, "citations", None) or []:
            if c.type == "web_search_result_location":
                out.append(Snippet(c.url, c.title or "", c.cited_text or "", True, "anthropic"))
    return out


def _openai(cfg: Config, model: str, prompt: str) -> list[Snippet]:
    from openai import OpenAI
    client = OpenAI()  # OPENAI_API_KEY from the environment
    response = client.responses.create(
        model=model, input=prompt,
        tools=[{"type": "web_search", "filters": {"blocked_domains": BLOCKED_DOMAINS}}])
    return _url_citations(response.model_dump(), "openai")


def _gemini(cfg: Config, model: str, prompt: str) -> list[Snippet]:
    from google import genai
    client = genai.Client()  # GEMINI_API_KEY from the environment
    interaction = client.interactions.create(model=model, input=prompt,
                                             tools=[{"type": "google_search"}])
    # Gemini's search can't exclude domains; blocked ones are dropped in filter_snippets.
    return _url_citations(interaction.model_dump(), "gemini")


def _url_citations(data, provider: str) -> list[Snippet]:
    """OpenAI and Gemini both return text parts carrying `url_citation`
    annotations (start_index, end_index, url, title). Walk the response and
    turn each annotation into a snippet of the text span it covers."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            text, notes = x.get("text"), x.get("annotations")
            if isinstance(text, str) and isinstance(notes, list):
                for a in notes:
                    if isinstance(a, dict) and a.get("type") == "url_citation" and a.get("url"):
                        start, end = a.get("start_index") or 0, a.get("end_index") or len(text)
                        out.append(Snippet(a["url"], a.get("title") or "", _sentence(text, start, end),
                                           False, provider))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(data)
    return out


def _sentence(text: str, start: int, end: int) -> str:
    """The cited span, widened to whole sentences so it reads on its own."""
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start))
    right = min([i for i in (text.find(". ", end), text.find("\n", end)) if i != -1] or [len(text)])
    return text[left + 1:right + 1].strip()


# ---------------------------------------------------------------- filtering

def anchor_names(sources: list[dict], route=None) -> list[str]:
    """Names that pin down the question's subject: entities the router found
    plus the article titles of the top local sources, without disambiguators
    ("Clipse", not "Clipse (group)")."""
    from .aliases import display_name
    names = []
    if route is not None:
        names += list(route.people) + list(route.releases) + list(route.tracks)
    names += [s["metadata"]["title"] for s in sources[:3]]
    out = []
    for n in names:
        d = display_name(n)
        if len(norm(d)) >= 3 and d not in out:
            out.append(d)
    return out


def anchor_ok(snippet: Snippet, names: list[str]) -> bool:
    if not names:
        return True  # nothing to anchor on: the judge decides alone
    text = " " + norm(f"{snippet.title} {snippet.text}") + " "
    return any(f" {norm(n)} " in text for n in names)


JUDGE_SYSTEM = """You check web snippets before they are used to answer a question about hip-hop (1997-2009).
Keep a snippet only if BOTH hold:
1. It is about the same subject as the question (the same artist, album, label or song in hip-hop),
   not a different person or thing with a similar name.
2. It states something that helps answer the question.
Rate every snippet's relevance: 3 = directly answers the question, 2 = supports an answer with a
relevant fact, 1 = related to the subject but not to the question.
Judge only from the snippet's text. Give a short reason for every decision."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "keep": {"type": "boolean"},
                       "relevance": {"type": "integer", "enum": [1, 2, 3]},
                       "reason": {"type": "string"}},
        "required": ["id", "keep", "relevance", "reason"]}}},
    "required": ["verdicts"],
}


def judge(cfg: Config, question: str, subject: str | None,
          snippets: list[Snippet]) -> dict[int, tuple[bool, str, int]]:
    """Ask the local chat model for keep/discard per snippet (structured JSON).
    Snippets the model doesn't return a verdict for are discarded."""
    if not snippets:
        return {}
    listing = "\n\n".join(f"[{i}] {s.title} ({s.domain})\n{s.text}" for i, s in enumerate(snippets, 1))
    user = (f"Question: {question}\n" + (f"Subject: {subject}\n" if subject else "")
            + f"\nSnippets:\n\n{listing}\n\nReturn a verdict for every snippet id.")
    r = requests.post(cfg.ollama_url.rstrip("/") + "/api/chat", timeout=600, json={
        "model": cfg.chat_model, "stream": False, "think": False, "format": JUDGE_SCHEMA,
        "options": {"temperature": 0, "num_ctx": cfg.chat_ctx, "seed": cfg.chat_seed},
        "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]})
    r.raise_for_status()
    try:
        verdicts = json.loads(r.json()["message"]["content"])["verdicts"]
    except (ValueError, KeyError, TypeError):
        return {}
    out = {}
    for v in verdicts:
        if isinstance(v, dict) and isinstance(v.get("id"), int) and 1 <= v["id"] <= len(snippets):
            rel = v.get("relevance") if v.get("relevance") in (1, 2, 3) else 2
            out[v["id"]] = (bool(v.get("keep")), str(v.get("reason", ""))[:300], rel)
    return out


def filter_snippets(cfg: Config, question: str, snippets: list[Snippet], names: list[str],
                    use_anchor: bool = True, use_judge: bool = True,
                    judge_fn=judge) -> tuple[list[Snippet], list[Snippet]]:
    """(kept, discarded). Every snippet gets a reason. use_anchor/use_judge
    exist for the eval's ablation; the app uses both."""
    subject = names[0] if names else None
    kept, discarded, pending = [], [], []
    for s in snippets:
        if blocked(s.url):
            s.kept, s.reason = False, "blocked domain"
            discarded.append(s)
        elif use_anchor and not anchor_ok(s, names):
            s.kept, s.reason = False, f"does not name the subject ({', '.join(names[:3])})"
            discarded.append(s)
        else:
            pending.append(s)
    if use_judge and pending:
        verdicts = judge_fn(cfg, question, subject, pending)
        rel = {}
        for i, s in enumerate(pending, 1):
            v = verdicts.get(i, (False, "no verdict from the local model"))
            s.kept, s.reason = v[0], v[1]
            rel[id(s)] = v[2] if len(v) > 2 else 2
            (kept if s.kept else discarded).append(s)
        # the limit keeps the most relevant, not the first the provider returned
        kept.sort(key=lambda s: -rel[id(s)])
    else:
        for s in pending:
            s.kept, s.reason = True, "names the subject"
            kept.append(s)
    for s in kept[cfg.web_max_snippets:]:
        s.kept, s.reason = False, "over the snippet limit"
        discarded.append(s)
    return kept[:cfg.web_max_snippets], discarded


def failure(e: Exception) -> str:
    """A short cause for visitors. Fixed phrases only: provider error text
    can echo request details, so it is never shown as is."""
    name, text = type(e).__name__, str(e).lower()
    if isinstance(e, ImportError):
        return "the provider's SDK is not installed"
    if "credit balance" in text or "quota" in text or "billing" in text:
        return "the owner's provider account has no credits"
    if "authentication" in name.lower() or "permission" in name.lower() or "api key" in text:
        return "the provider rejected the owner's credentials"
    if "ratelimit" in name.lower():
        return "the provider's rate limit was reached"
    return name


def lookup(cfg: Config, provider: str, question: str, sources: list[dict], route=None) -> Lookup:
    """Search, then filter. Errors are reported, never raised: the local
    answer must still come back if the provider fails."""
    result = Lookup(provider)
    names = anchor_names(sources, route)
    try:
        found = search(cfg, provider, question, names[0] if names else None)
    except Exception as e:  # SDK missing, bad key, network, provider error
        result.error = f"web lookup failed ({failure(e)})"
        return result
    try:
        result.kept, result.discarded = filter_snippets(cfg, question, found, names)
    except Exception as e:  # local judge unreachable: use nothing unchecked
        result.error = f"local filter failed ({type(e).__name__}); web results not used"
        result.kept, result.discarded = [], []
    return result


def as_sources(snippets: list[Snippet]) -> list[dict]:
    """Kept snippets in the same shape as retrieved chunks, so the prompt,
    citations and UI treat them like any other source, labelled as web."""
    return [{"id": f"web:{s.url}#{n}", "text": s.text,
             "metadata": {"title": s.title or s.domain, "url": s.url, "kind": "web",
                          "section": f"Web: {s.domain}" + ("" if s.verbatim else f" (summary by {s.provider})")}}
            for n, s in enumerate(snippets, 1)]
