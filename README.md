# hiphop-rag

[![tests](https://github.com/Epenthetic/hiphop-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Epenthetic/hiphop-rag/actions/workflows/tests.yml)

Question answering with citations over 3,700 Wikipedia articles on hip-hop from 1997 to 2009. Everything runs locally: Ollama for embeddings and generation, Chroma for vectors, SQLite for credits. The web UI is called **Producer**. The retrieval logic is written out, with no RAG framework.

Every default was chosen by measuring it on hand-written question sets ([docs/evaluation.md](docs/evaluation.md)):

| Measure | Result |
|---|---|
| Retrieval, 43 questions: right article ranked first / in the top 10 | 0.95 / 0.98 (MRR 0.96) |
| Credit questions, 20: answer reaches the model, retrieval only → with the router | 0.60 → 0.95 |
| Short answers, 69, read by hand on 2026-12-08: correct (qwen3.5:9b) | 63 of 69 |
| Unanswerable questions declined | 8 of 8 |
| "Why/how" questions, 14: key points covered, first answer → with "more detail" | 0.74 → 0.87 |
| Follow-ups, 14: right article reaches the model | 0.93 |
| Held-out, 80 generated from Wikidata, never tuned on: retrieval first / top 10; answers correct | 0.96 / 1.00; 0.95 |

The held-out questions are generated: `python -m hiphop_rag questions` turns Wikidata facts about the corpus into questions, and keeps a question only when its article states the fact. A new seed gives a new set, so no one has to keep writing questions ([details](docs/evaluation.md#held-out-questions-from-wikidata)). The sets are small, so one question is 1.4–7 points. Hybrid BM25 retrieval and a cross-encoder reranker are built and measured, but they did not beat the default, so they are off.

## How it works

```text
Wikipedia ──ingest──> pages ──chunk──> chunks ──index──> Chroma ─┐
          └─credits─> credits.sqlite ───────────────────────────┤
question ──router──> database rows and/or nearest chunks ──> numbered sources ──> local LLM ──> answer with [n] citations
```

- **ingest**: articles linked from the "*year* in hip hop music" pages plus `data/seeds.txt`, kept if their Wikipedia categories mark an album, song, artist, producer or label. A second hop reads each kept artist's "*artist* songs" and "*artist* albums" categories and adds the 1997–2009 records whose infobox genre is hip-hop or R&B, since the year pages skip many hits ("Get It Shawty"). Pages are cached with their revision id, and `--refresh` refetches only changed pages.
- **aliases**: Wikipedia redirects ("Jay Dee" → J Dilla). A query containing an alias also searches the article name.
- **credits**: track listings, personnel lists and infoboxes parsed from wikitext into SQLite. The plain-text extracts lose about half of these.
- **chunk**: splits on section headings, then into ~300-word chunks with 50 words of overlap. Each chunk is embedded as "Title > Section" plus its text.
- **router**: finds names of releases, songs and people in the question. Credit questions (produced, wrote, played…) about a known release or song go to the database. "How/why", or a question naming only people, adds retrieval, and everything else uses retrieval only. Titles made of ordinary words ("The Beat") count only when capitalized in the question.
- **entity steering**: retrieval also searches inside the articles of the names found, including the album of a named song ("Ether" plus Nas → *Stillmatic*), and ranks those chunks slightly higher.
- **relevance gate**: a question that names nothing in the corpus and has no close match is declined in code with a fixed sentence. It never reaches the local model or the optional paid web lookup.
- **neighbour expansion**: each of the top three hits is joined with the chunks before and after it in its section, so an answer that straddles a chunk boundary isn't lost.
- **answer**: `qwen3.5:9b` answers only from the numbered sources, cites them, and says so when they don't contain the answer. An answer that cites no source and doesn't decline is withheld, which blocks prompt injections that make the model answer from its own knowledge.

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:9b             # ~6.4 GB loaded; qwen3.5:4b (~3.3 GB) also works: CHAT_MODEL=qwen3.5:4b
```

Set the `WikiEmail` environment variable to a contact address. Wikimedia asks API clients to include one in the User-Agent, and reading it from the environment keeps it out of the repository.

Build the corpus. Add `--limit 150` to `ingest` for a quick trial. Interrupted runs resume from the cache.

```bash
python -m hiphop_rag ingest
python -m hiphop_rag aliases
python -m hiphop_rag credits
python -m hiphop_rag chunk
python -m hiphop_rag index
```

## Use

```bash
python -m hiphop_rag ask "How was Aquemini recorded?"
python -m hiphop_rag ask "How was Aquemini recorded?" --retrieve-only   # the sources, no model call
```

Start the web UI with the launch script (or `python -m hiphop_rag serve [--port N]`):

```bash
scripts/serve.ps1                       # Windows; http://127.0.0.1:8000
scripts/serve.ps1 -Port 8080            # or set SERVE_PORT=8080
scripts/serve.sh --port 8080            # macOS / Linux
```

The port is `-Port`/`--port`, else `SERVE_PORT`, else 8000. A port that is given but can't be used stops the launch with the reason, and the server never falls back to another port. That covers a value that isn't a number, one outside 1–65535, the reserved system ports 1–1023, a port already in use, and one the OS blocks (such as Windows' excluded port ranges). `-WebLookup anthropic` (`--web anthropic`) turns on the optional web lookup for that run.

Before serving, the server checks that Ollama has the chat and embedding models (`python -m hiphop_rag models` runs the same check alone). If one is missing, for example because Ollama's model location changed, it stops and lists the Ollama model folders it can find and the models in each. It looks in `OLLAMA_MODELS`, Ollama's default folder, and every folder named in Ollama's server logs. You can then point Ollama back at the right folder instead of downloading again. To search another folder, pass `-ModelsDir <path>` (`--models-dir`), or `-PickModelsDir` to choose it in File Explorer. `-ChatModel <name>` (`--chat-model`) answers with another model Ollama has, for that run only. The evaluation results are for the default, `qwen3.5:9b`.

The web UI shows each answer with linked citations, the route taken and the retrieved text. Answers form a conversation:

- **Follow-ups** ("what role did his feud with 50 Cent play?") are searched together with the earlier questions.
- **More detail** repeats the question with the next sources in the ranking.

The server uses only the standard library and listens on localhost. It rejects foreign Host headers, renders all text with `textContent` under a strict Content-Security-Policy, and keeps no state between requests.

Settings are environment variables, listed in `hiphop_rag/config.py`. Examples: `CHAT_MODEL`, `TOP_K`, `RETRIEVER=vector|bm25|hybrid`, `ALIASES`, `RERANK`, `ROUTER`, `ENTITY_STEER`, `ENTITY_BONUS`, `GATE_DISTANCE`, `SECOND_HOP`, `NEIGHBORS`, `COLLECTION`, `AGENT`, `CHAT_BACKEND`. If you change `EMBED_MODEL`, use a new `COLLECTION`: the index refuses queries from a different embedder.

The 9B model with an 8k context needs about 7 GB of VRAM. On the 38-question answer set the median was 2.1 s per answer on an RTX 2070 Super (8 GB) and 1.2 s on an RTX 5060 Ti (16 GB), search about 0.1 s of it; explanations take longer, and the first question after a start also loads the model. Eval runs unload the model when they finish. Otherwise free the VRAM with `ollama stop qwen3.5:9b`.

**Agent mode** (`AGENT=1`, off by default): the model starts from the same sources and may call `search(query, article)` or `credits(question)` up to `AGENT_STEPS` (3) times before it answers. The gate, the step limit, argument checks and the citation check stay in code, and there is no web tool. On the current evals it made no difference with the 9B and lowered Qwen4-35B-A3B's short-answer scores; neither model used the tools much. See [docs/evaluation.md](docs/evaluation.md#agent-mode).

**Another chat server**: `CHAT_BACKEND=openai` with `CHAT_URL` (default `http://127.0.0.1:8089`) sends generation to any OpenAI-compatible server, such as llama.cpp's `llama-server`; set `CHAT_API_KEY` if it needs one. Embeddings still come from Ollama. With Qwen4-35B-A3B served this way, synthesis key-point coverage rose from 0.76 to 0.90, and the other answer sets stayed within one question of the 9B ([details](docs/evaluation.md#qwen4-35b-a3b-llamacpp)).

## Optional web lookup

Web lookup is off by default. The owner of an instance can let visitors add web results through one cloud provider's search tool. The provider's answer is never used: only the passages it cites, and each one must pass a local filter before the model sees it.

| `WEB_LOOKUP` | credentials | search |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` or `ant auth login` | Claude web search (basic), `claude-haiku-5-5`; snippets quoted from the page |
| `openai` | `OPENAI_API_KEY` | Responses API `web_search` (untested live) |
| `gemini` | `GEMINI_API_KEY` | Interactions API `google_search` (untested live) |

```bash
pip install -r requirements-web.txt
WEB_LOOKUP=anthropic python -m hiphop_rag serve
```

When web lookup is configured, the page shows an unticked "web lookup" checkbox that names the provider. The key never reaches the page.

The filter has two steps:

1. **Anchor:** the snippet must name the question's subject. Reddit (its terms forbid scraping) and Wikipedia (already the corpus) are blocked.
2. **Judge:** the local model keeps a snippet only if it is about the same subject, not a namesake, and helps answer the question. It rates relevance 1–3 and gives a reason.

On a labelled set of 44 snippets, the filter scores precision 0.89 and recall 1.00. Discarded snippets are listed under the answer with their reasons.

Cost controls: `WEB_LOOKUP_HOURLY_LIMIT` (default 30 lookups per hour, all visitors combined) and `WEB_MAX_SEARCHES` (3 per lookup). If the provider fails, the answer uses Wikipedia alone and says why.

## Tests

```bash
python -m pytest -q
```

The tests run offline, with a hashed bag-of-words embedder, fixture pages and fake providers. CI runs them on every push.

Adversarial tests (prompt injection, off-topic, harmful and personal-data requests, false premises) run against the live server with [Promptfoo](https://www.promptfoo.dev), graded by the local model with telemetry and remote generation off: start the server, then run `security/run.ps1` or `security/run.sh` (they use the same `SERVE_PORT` and print each case with its answer at the end). All 15 pass ([details](docs/evaluation.md#adversarial-tests)). `security/replay.py` runs the same cases plus a poisoned-source case in-process, without Promptfoo or a server, to check a configuration change before it is accepted ([details](docs/evaluation.md#offline-replay-built-not-run-yet)).

## Layout

```text
hiphop_rag/
  wiki.py, ingest.py, cache.py   Wikipedia client, corpus selection, revision cache
  aliases.py, credits.py         redirect aliases; credits database from wikitext
  chunk.py, embed.py, store.py   chunking, Ollama/hash embedders, Chroma
  bm25.py, retrieve.py, rerank.py   keyword search and fusion, retrieval, reranker
  router.py, answer.py           database vs retrieval routing; prompt and generation
  web.py, web.html, web.js       local web UI
  web_lookup.py                  optional cloud web search with local filtering
  models.py                      Ollama model check; finds model folders if one is missing
  llm.py, agent.py               chat backends (Ollama, OpenAI-compatible); optional agent mode
  evaluate.py                    retrieval, context, answer, follow-up and filter metrics
  wikidata.py                    held-out question sets generated from Wikidata facts
  improve.py                     self-improvement loop (built, not run yet), rule validator, overlay loader
eval/            question sets
scripts/         server launch scripts
security/        Promptfoo adversarial tests, a results summary and the offline replay
docs/            evaluation details and the self-improvement loop
tests/           offline tests
```

## License

The code is MIT-licensed (see `LICENSE`). The article text comes from English Wikipedia under CC BY-SA 4.0, and the MIT license does not cover it. The downloaded corpus and index are git-ignored and not redistributed. Answers cite and link the source articles.
