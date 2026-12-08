# hiphop-rag

Question answering over Wikipedia articles on hip-hop from 1997 to 2009, using retrieval-augmented generation (RAG). Everything runs locally: Ollama for embeddings and generation, Chroma for vector search.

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
ollama pull qwen3.5:4b             # or any chat model that fits your VRAM (set CHAT_MODEL)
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

All in `hiphop_rag/config.py`, overridable by environment variable: `EMBED_MODEL`, `CHAT_MODEL`, `CHUNK_WORDS`, `OVERLAP_WORDS`, `TOP_K`, `RETRIEVER`, `FUSION_DEPTH`, `FUSION`, `ALIASES`, `RERANK`, `RERANK_DEPTH`, `ROUTER`, `CHAT_CTX`, `CHAT_THINK`, `CHAT_SEED`, `COLLECTION`, `FIRST_YEAR`, `LAST_YEAR`, `OLLAMA_URL`.

If you change `EMBED_MODEL`, use a new `COLLECTION` or run `index --reset`. The index records which embedder built it and refuses queries from a different one, because vectors from different models aren't comparable.

## GPU and gaming

Ollama unloads a model after about 5 minutes idle. `eval --answers` unloads the chat model as soon as it finishes. To free VRAM right away otherwise: `ollama stop qwen3.5:4b`, or quit Ollama.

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

- **correct**: every gold string appears in the answer, and the answer doesn't decline. Strings are compared after lowercasing and accent folding.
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

Mean seconds include loading the model for the first question. Reviewed totals: 4B 62 of 69, 9B 63 of 69. On this set the 9B model is not measurably better, so the 4B stays the default (it also leaves VRAM free). No answer cited a source that doesn't exist, and neither model answered an unanswerable question.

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

One observation, not yet a measured result: on "why" questions with several causes (what made Ja Rule lose popularity), qwen3.5:9b listed the causes the sources give, each cited, while qwen3.5:4b said no source states a loss of popularity. The answer eval above uses short factual answers, where the two models tie.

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
  evaluate.py   retrieval, context and answer metrics
data/seeds.txt  extra articles to always include
eval/           question sets and saved results
tests/          offline tests
```

## Data and license

Article text comes from English Wikipedia and is licensed CC BY-SA 4.0. The downloaded corpus and index are git-ignored and not redistributed; answers cite and link the source articles.
