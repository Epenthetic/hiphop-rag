"""Agent mode: the model may look things up before it answers.

The pipeline (answer.gather) decides every step in code and calls the model
once. Here the model starts from the same sources and may call two tools,
up to cfg.agent_steps times, before answering:
  search(query, article)  the vector search, optionally inside one article
  credits(question)       the credits database through the router's fixed
                          queries (the model never writes SQL)
Every result is appended to one numbered source list, so the final answer
cites [n] across everything it saw, and check_cited applies as before.

What stays in code, whatever the model asks for: the relevance gate runs
first (a gated question never reaches the model); the step limit; argument
types and lengths; an article name not in the corpus is ignored; no web
tool. Retrieved text can now influence what the model looks up next, which
the pipeline didn't allow: the adversarial suite covers that case."""
from .answer import GATED, SYSTEM_PROMPT, check_cited, gather
from .config import Config
from .llm import assistant_message, chat, tool_message
from .retrieve import Retriever

AGENT_RULES = """
You can look things up before answering:
- search(query, article): search the articles again. Use it when the sources don't answer the question
  or only answer part of it, for example with a song, album or person named in the sources. Give
  "article" (an exact article title) to search inside one article.
- credits(question): production, writing, guest and instrument credits from the albums' track listings
  and personnel sections, e.g. "Who produced Ms. Jackson?" or "What albums did Dave Cooley mix?".
New sources are numbered after the ones you have. When you have enough, or after a few lookups, write the
answer: short, with [n] citations, using only the numbered sources."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the hip-hop articles (1997-2009). Returns new numbered sources.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "article": {"type": "string", "description": "Optional: an exact article title to search inside"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "credits",
        "description": "Look up credits (producer, writer, featured artist, instruments, engineers) "
                       "for an album, song or person. Returns new numbered sources.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "A credits question naming the album, song or person"}},
            "required": ["question"]}}},
]
MAX_ARG = 200        # characters; longer arguments are cut
PER_SEARCH = 3       # chunks per search call: the prompt must still fit the context
AGENT_CTX = 16384    # Ollama context for agent runs (more sources than the pipeline's 8192)


def _blocks(hits: list[dict], start: int) -> str:
    return "\n\n".join(f"[{n}] {h['metadata']['title']} > {h['metadata']['section']}\n{h['text']}"
                       for n, h in enumerate(hits, start))


class Tools:
    def __init__(self, cfg: Config, retriever: Retriever, router):
        self.cfg, self.retriever, self.router = cfg, retriever, router
        self._titles: set[str] | None = None

    def titles(self) -> set[str]:
        if self._titles is None:
            self._titles = self.retriever.titles()
        return self._titles

    def run(self, name: str, args: dict) -> tuple[list[dict], str]:
        """(new hits, note for the trace). Unknown tools and bad arguments
        give no hits and a note the model sees."""
        text = lambda k: str(args.get(k) or "").strip()[:MAX_ARG]
        if name == "search" and (query := text("query")):
            article = text("article")
            if article and article in self.titles():
                return self.retriever.search(query, PER_SEARCH, {"title": article}), f"search {query!r} in {article!r}"
            note = f"search {query!r}" + (f" (article {article!r} not found; searched all)" if article else "")
            return self.retriever.search(query, PER_SEARCH), note
        if name == "credits" and (question := text("question")) and self.router:
            from . import credits
            r = self.router.route(question)
            return credits.facts(credits.connect(self.cfg), r), f"credits {question!r}"
        return [], f"rejected call {name}({args!r:.80})"


def answer(cfg: Config, question: str, retriever: Retriever | None = None,
           router=None) -> tuple[str, bool, list[dict], list[str], str]:
    """(answer, withheld, every source the model saw, trace of tool calls, route)."""
    retriever = retriever or Retriever(cfg)
    if router is None and cfg.router:
        from .router import get_router
        router = get_router(cfg)
    route, hits = gather(cfg, question, cfg.top_k, retriever, router)
    if not hits:
        return GATED, False, [], [], route
    sources = list(hits)
    seen = {i for h in hits for i in h.get("ids", [h["id"]])}
    tools = Tools(cfg, retriever, router)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + AGENT_RULES},
                {"role": "user", "content": "Sources:\n\n" + _blocks(sources, 1) + f"\n\nQuestion: {question}"}]
    trace: list[str] = []
    for step in range(cfg.agent_steps + 1):
        offer = TOOLS if step < cfg.agent_steps else None   # last turn: answer only
        if offer is None and step:   # AGENT_STEPS=0: the agent prompt alone, no tools offered
            messages.append({"role": "user", "content": "No more lookups. Answer now from the numbered sources."})
        reply = chat(cfg, messages, tools=offer, ctx=AGENT_CTX)
        if not reply["tool_calls"]:
            text = reply["content"] or "(No answer: the model returned an empty reply.)"
            if reply["stopped_for_length"]:
                text = "(No answer: the model ran out of context.)"
            text, withheld = check_cited(text, len(sources))
            return text, withheld, sources, trace, route
        messages.append(assistant_message(cfg, reply))
        for call in reply["tool_calls"]:
            new, note = tools.run(call["name"], call["arguments"])
            new = [h for h in new if not ({*h.get("ids", [h["id"]])} & seen)]
            for h in new:
                seen.update(h.get("ids", [h["id"]]))
            start = len(sources) + 1
            sources.extend(new)
            trace.append(f"{note}: {len(new)} new" + (f" [{start}-{len(sources)}]" if new else ""))
            body = _blocks(new, start) if new else "No new sources."
            messages.append(tool_message(cfg, call, body))
    return "(No answer: the step limit was reached.)", False, sources, trace, route
