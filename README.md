# hiphop-rag

The web UI calls it **Producer**. Question answering over Wikipedia articles on hip-hop from 1997 to 2009, using retrieval-augmented generation (RAG). Everything runs locally: Ollama for embeddings and generation, Chroma for vector search.

Retrieval is vector search with alias expansion from Wikipedia redirects; BM25, hybrid fusion and a cross-encoder reranker are implemented and measured but off by default (see Retrieval modes). Credit questions (who produced, wrote, played, mixed) are routed to a SQLite database parsed from the articles' track listings, personnel sections and infoboxes (see Credits database).

## How it works

```
Wikipedia ──ingest──> pages.jsonl ──chunk──> chunks.jsonl ──index──> Chroma
                                                                       │
question ──embed──> nearest chunks ──> prompt with numbered sources ──> local LLM ──> answer with [n] citations
```

- **ingest**: pulls every article linked from the "<year> in hip hop music" overview pages, keeps the albums, songs, artists, producers and labels (decided by Wikipedia categories), and adds anything in `data/seeds.txt`. Each page gets a primary type and a `roles` list: someone who performs on their own records is an `artist` with `producer` as a secondary role; someone who only makes tracks for others is a `producer`. Album and song year, artists, producers (and song writers) and label come from category names. Everything fetched is cached in `data/cache.sqlite` with its Wikipedia revision id, so a re-run downloads only what is new.
- **aliases**: fetches the Wikipedia redirects to every artist, producer and label page ("Jay Dee" → J Dilla, "Puff Daddy" → Sean Combs) and keeps the ones safe to match in a query. Searches then append the article's name to any query containing an alias. On by default (`ALIASES=0` turns it off).
- **credits**: downloads each album and song article's wikitext (cached) and parses track listings, personnel lists and infobox credits into `data/credits.sqlite`.
- **chunk**: splits each article on its section headings, then into ~300-word chunks with 50 words of overlap. Reference, chart and link sections are dropped. Track listing and personnel sections are tagged `kind=structured`.
- **index**: embeds `"Title > Section\n<text>"` for each chunk and stores the vector with its metadata.
- **ask**: retrieves the top k chunks and has the model answer from those only, with citations. `--retriever vector|bm25|hybrid` picks the search method.
- **serve**: a local web page for asking questions (see Web UI).
- **eval**: measures whether the right article comes back for each question in your question set (hit@1/3/5/10 and MRR, by chunk rank and by article rank). Each run is saved to `eval/results/` with the settings used. `--context` checks whether answer strings reach the model; `--answers` generates answers and scores them (see Answer quality).

## Setup

Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull qwen3.5:9b             # default chat model, ~6.4 GB loaded; qwen3.5:4b (~3.3 GB) also works (CHAT_MODEL)
```

Then set the `WikiEmail` environment variable to your email. Wikimedia asks API clients for contact information in the User-Agent; reading it from the environment keeps it out of the repository.

## Run

Try a small run first to check that everything works:

```bash
python -m hiphop_rag ingest --limit 150
python -m hiphop_rag aliases
python -m hiphop_rag credits
python -m hiphop_rag chunk
python -m hiphop_rag index
python -m hiphop_rag ask "How was Aquemini recorded?" --retrieve-only
python -m hiphop_rag ask "How was Aquemini recorded?"
```

Then the full corpus. `ingest` keeps everything it downloads in the cache, so an interrupted run loses nothing, and `index` skips chunks that are already stored:

```bash
python -m hiphop_rag ingest
python -m hiphop_rag aliases
python -m hiphop_rag credits
python -m hiphop_rag chunk
python -m hiphop_rag index
```

`ingest` rewrites `pages.jsonl` from the cache on every run, so changes to the classification rules apply without downloading again. `--limit N` writes a sample of N kept pages spread evenly over `seeds.txt` and every year, evenly spaced within each year's list (the same sample every time). `--refresh` checks every cached page's revision id against Wikipedia (one request per 50 pages) and refetches only the pages that changed.

`--retrieve-only` shows what the model would see without calling it. Use it first whenever an answer looks wrong: most bad answers come from bad retrieval.

### Web UI

```bash
python -m hiphop_rag serve            # http://127.0.0.1:8000, --port to change
```

One page: type a question, get the answer with each `[n]` linked to its source, the route the router chose, and the sources with their article links and retrieved text. "sources only" skips the model.

Answers form a conversation. After each one:
- **More detail** repeats the question with the next sources in the ranking (the ones already used are skipped) and asks the model for what its earlier answer didn't cover.
- **Typing a follow-up** ("what role did his feud with 50 Cent play?") searches it together with the previous two questions, so a follow-up that says "he" or "that album" still finds the right article, and the model sees the earlier exchange.
- **New question** clears the conversation.

The server keeps no state: the page sends the earlier turns with each request. The server uses only the Python standard library, listens on 127.0.0.1 (not the network) unless `--host` says otherwise, refuses requests whose Host header names another site (DNS rebinding), answers one request at a time, and unloads the chat model when stopped. The page builds everything with `textContent`, so article or model text is never parsed as HTML, and a Content-Security-Policy header allows only its own script.

## Evaluation

Write your own questions in `eval/questions.jsonl`, one JSON object per line. `eval/questions.example.jsonl` shows the format:

```json
{"id": "q01", "question": "How was Aquemini recorded?", "expected": ["Aquemini"]}
```

`expected` holds exact Wikipedia article titles: the articles whose text actually contains the answer. If a title isn't in the index, eval prints a warning, so a typo doesn't look like a retrieval miss. An optional `answer` field holds the reference answer.

Questions the corpus can't answer yet (the article isn't in it, or no article states the fact) go in `eval/questions.gaps.jsonl` with a `gap` note, so they measure coverage rather than counting as retrieval misses. Score them separately with `--questions eval/questions.gaps.jsonl`.

```bash
python -m hiphop_rag eval --label baseline
```

Aim for 40–50 questions, and deliberately include the cases you expect to be hard:

- aliases (Puff Daddy / P. Diddy / Diddy, Jay Dee / J Dilla, Mos Def / Yasiin Bey)
- titles that are ordinary phrases ("The Blueprint", "Things Fall Apart"), compared with distinctive ones ("Aquemini")
- questions that need two articles ("Which producers worked on both X and Y?")
- questions whose answer is only in a Personnel section (check the section has text first: the extracts API returns about half of them as empty headings)

Change one setting at a time and give each run a label, so you can compare results:

```bash
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag chunk
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag index
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag eval --label chunk200
```

(`chunk` overwrites `data/chunks.jsonl`, so re-run it before switching back.)

## Retrieval modes

`--retriever` on `ask` and `eval` (or `RETRIEVER=`) selects:

- `vector` (default): nomic-embed-text embeddings in Chroma, cosine distance.
- `bm25`: keyword search, written out in `hiphop_rag/bm25.py` (k1 1.5, b 0.75). It indexes each chunk's "Title > Section" prefix plus text. The index is built from `data/chunks.jsonl` on first use (about 3 s) and cached in `data/bm25.pkl` until the chunks change.
- `hybrid`: the top `FUSION_DEPTH` (default 50) from each, merged with Reciprocal Rank Fusion: each chunk scores the sum of 1/(60 + rank) over the lists it appears in. RRF uses ranks only, so BM25 scores and cosine distances never have to be put on one scale. `FUSION=article` fuses each list's distinct-article ranks instead of chunk ranks, then returns each article's best chunk first.

Each eval run reports two views: chunk rank (position of the first right chunk among the top 10 chunks, which is what the model sees) and article rank (position among distinct articles). Results on the 43-question set, article view, after an audit that added every article stating each answer to `expected` (2026-12-07):

| Retriever | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| vector | 0.86 | 0.93 | 0.95 | 0.95 | 0.90 |
| bm25 | 0.65 | 0.93 | 0.95 | 0.98 | 0.79 |
| hybrid, chunk fusion | 0.86 | 0.95 | 0.95 | 0.98 | 0.91 |
| hybrid, article fusion | 0.86 | 0.95 | 0.95 | 0.98 | 0.91 |

Hybrid is no worse than vector search on any metric and ahead by one question at hit@3 and hit@10 (one question = 2.3 points), which is too small to call an improvement, so vector stays the default.

Alias expansion, same questions: vector search with aliases scores hit@1 0.88, hit@10 0.95, MRR 0.91. That is one question better than vector alone ("What was Jay Dee's debut solo album?" moved from rank 4 to 1), with none worse.

Reranking (`RERANK=1`): a cross-encoder, bge-reranker-base as an int8 ONNX model run on the CPU through onnxruntime, reorders the top 30 candidates. With aliases on, it lowered hit@1 for both vector (0.88 to 0.81) and hybrid (0.86 to 0.81); hybrid plus reranking reached hit@3 0.98. Most of its rank-1 losses put the artist's article above the album article for "describe the album" questions. It is off by default.

## Settings

All in `hiphop_rag/config.py`, overridable by environment variable: `EMBED_MODEL`, `CHAT_MODEL`, `CHUNK_WORDS`, `OVERLAP_WORDS`, `TOP_K`, `RETRIEVER`, `FUSION_DEPTH`, `FUSION`, `ALIASES`, `RERANK`, `RERANK_DEPTH`, `ROUTER`, `CHAT_CTX`, `CHAT_THINK`, `CHAT_SEED`, `NEIGHBORS`, `COLLECTION`, `FIRST_YEAR`, `LAST_YEAR`, `OLLAMA_URL`. Web lookup (off by default): `WEB_LOOKUP`, `WEB_MODEL`, `WEB_MAX_SEARCHES`, `WEB_MAX_SNIPPETS`, `WEB_LOOKUP_HOURLY_LIMIT`.

If you change `EMBED_MODEL`, use a new `COLLECTION` or run `index --reset`. The index records which embedder built it and refuses queries from a different one, because vectors from different models aren't comparable.

## GPU and gaming

Ollama unloads a model after about 5 minutes idle. `eval --answers` unloads the chat model as soon as it finishes. To free VRAM right away otherwise: `ollama stop qwen3.5:9b`, or quit Ollama. On an 8 GB card the 9B model with an 8k context runs 87% on the GPU and the rest on the CPU (about 5–8 s per answer); close games or other GPU work while using it.

## Tests

```bash
python -m pytest -q
```

The tests use synthetic fixture pages and a hashed bag-of-words embedder, so they need no network and no Ollama.

## Credits database

The plain-text extracts drop about half of the albums' Personnel lists (they sit inside templates and column layouts), so answers like "who played bass on Aquemini" are often missing from the indexed text. `credits` parses the article source instead:

- track listing templates: per-track writers, featured artists, and producers when the template has a producer column
- the Personnel/Credits list: "Name – roles (tracks)", "Role: names" and "Role – Name" lines
- the infobox producer and writer fields (most song pages only have these)

Wikilinks give canonical names, following Wikipedia redirects ("[[Big Boi|Antwan Patton]]" is stored as Big Boi). 2,460 of 2,523 releases have credits: 141,122 rows.

A rule-based router (`router.py`) decides per question. A credit keyword (produced, wrote, played, mixed, featured, credits) plus a known release, track or person sends it to the database; adding "how", "why" or "background" sends it to both; anything else goes to retrieval. Database answers are passed to the model as numbered sources that cite the article, like text chunks. `ROUTER=0` turns it off.

Measured with `eval --context --questions eval/credits.jsonl`: whether the answer strings reach the model's context, on 20 credit questions.

| Run | context hit |
|---|---|
| retrieval only (top 6 chunks) | 0.60 |
| with the router | 0.95 |

These questions were written after the database was built, so they show the gap it fills rather than general coverage. On the 43 retrieval questions, the router sends 8 to the database; one of those (a question about the beat Dr. Dre played for Eminem) is a false positive.

## Answer quality

`eval --answers [--model M]` runs the full pipeline (router, retrieval, generation) and scores each answer against gold strings, without an LLM judge:

- **correct**: every gold string appears in the answer, and the answer doesn't hedge with "the sources don't say …" anywhere. Strings are compared after lowercasing and accent folding.
- **declined**: the answer opens with a refusal phrase, or its last paragraph does. A refusal phrase elsewhere (a wrong answer whose bullet adds "there is no mention of X") counts as a hedge, not a decline.
- **supported**: every gold string the answer states is in a source it cites.
- **abstain**: on questions the corpus can't answer, the model says so.
- **invalid citation**: a citation number past the end of the source list.

Question sets: `eval/answers.jsonl` (30 short-answer questions plus 8 the corpus can't answer), `eval/answers_hard.jsonl` (19 questions on exact figures, dates, album order and two-step lookups) and `eval/credits.jsonl` (20 credit questions). Every gold string was checked against the article text. Generation uses a fixed seed (`CHAT_SEED`), so a repeated run gives the same answers.

The automatic score can't read meaning: an answer that says "no Outkast album won Album of the Year" contains the album name and passes. So every answer was also read by hand. Results (2026-12-08, vector retrieval with aliases and the router, k=6):

| | basic (30) | hard (19) | credits (20) | declined unanswerable (8) | mean seconds per answer |
|---|---|---|---|---|---|
| qwen3.5:4b, automatic | 0.93 | 0.95 | 0.90 | 8/8 | 3.1–5.4 |
| qwen3.5:4b, reviewed | 0.90 | 0.89 | 0.90 | 8/8 | |
| qwen3.5:9b, automatic | 0.97 | 0.89 | 0.90 | 8/8 | 3.7–5.3 |
| qwen3.5:9b, reviewed | 0.93 | 0.89 | 0.90 | 8/8 | |

Mean seconds include loading the model for the first question. Reviewed totals: 4B 62 of 69, 9B 63 of 69. On this set the 9B model is not measurably better. No answer cited a source that doesn't exist, and neither model answered an unanswerable question.

The failures, by cause:
- **Retrieval** (both models): the source saying *Stankonia* preceded *Speakerboxxx/The Love Below* was not in the top 6; "Dave Cooley" was routed to Coolio pages.
- **The sources don't say** (both models declined, which is faithful): who produced *most* of *Madvillainy*; which album "Ether" is on. 4B then guessed the album.
- **Generation**: both models said no Outkast album won Album of the Year while their source said *Speakerboxxx/The Love Below* did, and both missed Organized Noize as producers of *Aquemini*. 4B also claimed a second Lil Wayne album sold a million in its first week, citing a Plies album that sold 214,902.

## Follow-up questions

`eval --followups --questions eval/followups.jsonl` scores 14 follow-ups that lean on the previous question ("What year did that album come out?" after "Who produced Aquemini?"): does a source from the right article reach the model?

| | right article in the sources |
|---|---|
| follow-up alone (no conversation) | 0.00 |
| searched with the earlier questions | 0.71 |
| same, after two fixes below | 0.93 |
| plus the next 6 sources ("more detail") | 0.93 |

The fixes: a follow-up never goes to the credits database alone (merged questions make the router's entity matches less certain, so database facts are joined by retrieved text), and "what role did X play" no longer reads as an instrument credit. The remaining miss is a three-turn chain where the oldest question pulls in the band's general article. Using only the last earlier question instead of the last two made no difference.

## Explanatory questions and "more detail"

`eval/synthesis.jsonl` has 14 "why/how" questions ("Why was Clipse's Hell Hath No Fury delayed?"), each with 3–4 key points the articles state (Jive, Star Trak, a contract dispute, Arista). A point is covered if the answer mentions it (any listed phrasing) and supported if a source the answer cites contains it. Points never repeat words from the question. `eval --answers --more` adds one "more detail" turn per question, as the web UI does, and scores both answers together.

| | key points covered | with one "more detail" turn | "more detail" found nothing new | seconds per answer |
|---|---|---|---|---|
| qwen3.5:4b | 0.67 | 0.84 | 5 of 14 | 5.8 |
| qwen3.5:9b | 0.65 | 0.86 | 3 of 14 | 7.5 |
| qwen3.5:9b, neighbour expansion (default) | 0.72 | 0.86 | 4 of 14 | 7.5 |

Without neighbour expansion (the first two rows), the first six sources hold 93% of the points, so most misses on a first answer are the model leaving points out, not retrieval. "More detail" adds about 0.2 for both models. Every point in a first answer was in a cited source; in "more detail" answers 94–96% were (the rest restated the earlier answer without a citation). The models tie on coverage; 9B gives up less often when the extra sources only imply an answer, and it is the default because the experience is better, not because a metric shows it.

### Neighbour expansion

Both models used to decline "What made Ja Rule lose popularity?". The model was right: none of the top six sources gave a cause. The top source was the last chunk of the article's "Feuds > 50 Cent" section (the 2018 flare-up); the sentence that answers the question ("took a toll on Ja Rule's prominence") is in the chunk just before it, which ranked 16th. Loosening the prompt ("answer from facts that bear on the question") changed nothing, because the fact wasn't in the context, so it was reverted.

The fix is in retrieval. Chunks are ~300 words, so a hit can start just past the sentence that matters. `NEIGHBORS=3` (the default) merges each of the top three hits with the chunks before and after it in the same section, removes the repeated overlap, and drops later hits that the merge absorbed. The prompt is still six sources (2–3k tokens for most questions). Earlier answers sent back as history are trimmed to 2,000 characters, so even the worst case (three widened sources, five web snippets, two earlier answers) fits in the 8k context.

| qwen3.5:9b | without | with neighbour expansion |
|---|---|---|
| synthesis: key points covered, first answer | 0.65 | 0.72 |
| synthesis: key points present in the sources | 0.93 | 0.98 |
| synthesis: covered with one "more detail" turn | 0.86 | 0.86 |
| answers / hard / credits: correct | 0.93 / 0.89 / 0.90 | 0.93 / 0.89 / 0.90 |
| unanswerable questions declined | 8 of 8 | 8 of 8 |
| follow-ups: right article reached the model | 0.93 | 0.93 |

No factual question changed from right to wrong or back. The automatic refusal rate went up by one question on two sets, but neither is a new decline: one answer that declined in both runs had happened to name the album in the baseline, and one wrong answer in both runs ("no Outkast album won Album of the Year") was reworded so the refusal check matched it. "More detail" finds nothing new a little more often (4 of 14 vs 3 of 14), because the first answer already saw more of each section. The Ja Rule question now covers all three of its points: the 50 Cent feud, Murder Inc. and the federal investigation.

## Optional web lookup

Off by default; everything else runs locally. The owner of an instance can let visitors add web results to an answer through one cloud provider's search tool:

| `WEB_LOOKUP` | key variable | search | snippet text |
|---|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY`, or a Console sign-in (`ant auth login`) | Claude web search tool (basic version), `claude-haiku-5-5` | quoted from the page (`cited_text`) |
| `openai` | `OPENAI_API_KEY` | Responses API `web_search` | the provider's sentence citing the page |
| `gemini` | `GEMINI_API_KEY` | Interactions API `google_search` | the provider's sentence citing the page |

```bash
pip install -r requirements-web.txt     # or just the one SDK you use
export WEB_LOOKUP=anthropic ANTHROPIC_API_KEY=...
python -m hiphop_rag serve
```

The key is read only from the environment (or, for Anthropic, the SDK's stored sign-in) and never reaches the page. When a provider and its key are both set, the page shows a "web lookup" checkbox, unticked, with a note that the question is sent to the named provider. Each lookup is billed to the owner's account: `WEB_LOOKUP_HOURLY_LIMIT` (default 30) caps lookups per hour across all visitors, `WEB_MAX_SEARCHES` (default 3) caps searches per lookup, and `WEB_MODEL` overrides the provider's default model. Claude requests enable server-side fallbacks, so an overloaded model falls back instead of failing. If the provider fails or the limit is reached, the answer comes from Wikipedia alone and the page says why.

Only cited snippets enter the pipeline, never the provider's answer as a whole, and each one passes two local checks before the local model sees it as a source:
1. **Anchor:** the snippet names the question's subject (router entities and the top local article titles). Snippets from blocked domains are dropped here: Reddit, because its terms forbid scraping and redistribution without consent, and Wikipedia, which is already the local corpus. Claude and OpenAI also exclude them from the search itself.
2. **Judge:** the local chat model reads each remaining snippet with the question and keeps it only if it is about the same subject (not a namesake) and helps answer the question, with a one-line reason. JSON-schema output, temperature 0. If the judge can't be reached, no web snippet is used.

Kept snippets appear as numbered sources tagged "web"; the answer prompt tells the model to prefer the Wikipedia sources and to name the website when it uses a web one. Discarded snippets are listed under the answer with their reasons, unlinked.

`eval --web-filter` scores the filter offline on `eval/web_filter.jsonl`: 44 snippets I wrote for 12 questions, 17 of which should be kept. The rest are namesake traps (Common law, New Year's Eve, a TI calculator, "the game" in football) and true facts about the right artist that don't answer the question.

| filter | precision | recall | wrong snippets kept |
|---|---|---|---|
| anchor only | 0.44 | 1.00 | 22 of 27 |
| anchor + judge, qwen3.5:9b, first prompt | 0.94 | 0.88 | 1 |
| anchor + judge, qwen3.5:4b, first prompt | 1.00 | 0.88 | 0 |
| anchor + judge, qwen3.5:9b, with relevance rating (the app) | 0.89 | 1.00 | 2 |

The relevance rating (1–3) came from the first live test: the snippet limit kept the first five the provider returned, and cut the one that answered the question best ("the fight with 50 combined with the drama at Murder Inc. seemingly hindered Ja's career"). The limit now keeps the highest rated. Asking for the rating also changed the judge's decisions: on the 12 live snippets it kept 4 instead of 5 and dropped the off-question ones (a 2011 prison sentence); on the labelled set recall rose to 1.00 and one more wrong snippet got through. Both wrong ones were rated 2 and are related context (Clipse's later dispute with Jive, the song that started the Nas feud). Discarding snippets rated 1 would not have caught them and would have dropped one correct snippet, so the rating only orders snippets.

The anchor rule alone barely filters: names like "Common", "Be" or "The Game" are ordinary words, so namesakes pass it. Its use is to drop clearly unrelated pages before the judge runs. With the first prompt, both judges rejected the same two snippets I labelled as keep: Nas signing to Def Jam in 2006 (for "how did the feud end?") and Lauryn Hill's Unplugged album (for "why no second studio album?"). Both are related context rather than direct answers, so those two labels are debatable. The set is small and synthetic: it tests the filter's logic, not live search results.

First live test (Claude, "What made Ja Rule lose popularity?"): the newer search tool (`web_search_20260318`) filters results by running code, used up its three searches doing so and ended with an answer that cited nothing, so the app uses the basic tool. With it, Opus cited 12 passages but took about 60k input tokens (every search result enters the context); Haiku cited 16 relevant passages in 14 s, so Haiku is the default for this job.

Not covered by the tests: the three provider calls need keys and network access. The Claude call has been run live (above); the OpenAI and Gemini calls follow their documented APIs and are untested against the live services. The tests cover everything after the call (citation parsing, filtering, rate limiting, the UI path) with a fake provider and judge.

## Layout

```
hiphop_rag/
  config.py     settings
  wiki.py       MediaWiki API client
  ingest.py     corpus selection and download
  chunk.py      section-aware chunking
  embed.py      Ollama embedder, hash embedder for tests
  store.py      Chroma wrapper and the index command
  bm25.py       keyword search and rank fusion
  retrieve.py   vector / bm25 / hybrid retrieval, shared by ask and eval
  aliases.py    alias table from Wikipedia redirects, query expansion
  rerank.py     cross-encoder reranking (onnxruntime, CPU)
  credits.py    credits database from article wikitext, and its queries
  router.py     sends credit questions to the database, the rest to retrieval
  answer.py     prompt and generation
  web.py        local web UI server (web.html, web.js)
  web_lookup.py optional cloud web search, filtered by the local model
  evaluate.py   retrieval, context and answer metrics
data/seeds.txt  extra articles to always include
eval/           question sets and saved results
tests/          offline tests
```

## Data and license

Article text comes from English Wikipedia and is licensed CC BY-SA 4.0. The downloaded corpus and index are git-ignored and not redistributed; answers cite and link the source articles.

The code is MIT-licensed (see `LICENSE`). The license does not cover Wikipedia content.
