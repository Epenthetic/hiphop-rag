# hiphop-rag

Question answering over Wikipedia articles on hip-hop from 1997 to 2009, using retrieval-augmented generation (RAG). Everything runs locally: Ollama for embeddings and generation, Chroma for vector search.

Phase 1 is plain vector retrieval with a retrieval evaluation harness. Later phases add hybrid search (BM25), alias handling, reranking, and a structured credits database with query routing.

## How it works

```
Wikipedia ──ingest──> pages.jsonl ──chunk──> chunks.jsonl ──index──> Chroma
                                                                       │
question ──embed──> nearest chunks ──> prompt with numbered sources ──> local LLM ──> answer with [n] citations
```

- **ingest**: pulls every article linked from the "<year> in hip hop music" overview pages, keeps the albums, songs, artists, producers and labels (decided by Wikipedia categories), and adds anything in `data/seeds.txt`. Each page gets a primary type and a `roles` list: someone who performs on their own records is an `artist` with `producer` as a secondary role; someone who only makes tracks for others is a `producer`. Album and song year, artists, producers (and song writers) and label come from category names. Everything fetched is cached in `data/cache.sqlite` with its Wikipedia revision id, so a re-run downloads only what is new. See [decisions.md](decisions.md) for why the rules are the way they are.
- **chunk**: splits each article on its section headings, then into ~300-word chunks with 50 words of overlap. Reference, chart and link sections are dropped. Track listing and personnel sections are tagged `kind=structured`.
- **index**: embeds `"Title > Section\n<text>"` for each chunk and stores the vector with its metadata.
- **ask**: retrieves the top k chunks and has the model answer from those only, with citations.
- **eval**: measures whether the right article comes back for each question in your question set (hit@1/3/5/10 and MRR). Each run is saved to `eval/results/` with the settings used.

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
python -m hiphop_rag chunk
python -m hiphop_rag index
python -m hiphop_rag ask "How was Aquemini recorded?" --retrieve-only
python -m hiphop_rag ask "How was Aquemini recorded?"
```

Then the full corpus. `ingest` keeps everything it downloads in the cache, so an interrupted run loses nothing, and `index` skips chunks that are already stored:

```bash
python -m hiphop_rag ingest
python -m hiphop_rag chunk
python -m hiphop_rag index
```

`ingest` rewrites `pages.jsonl` from the cache on every run, so changes to the classification rules apply without downloading again. `--limit N` writes a sample of N kept pages spread evenly over `seeds.txt` and every year, evenly spaced within each year's list (the same sample every time). `--refresh` checks every cached page's revision id against Wikipedia (one request per 50 pages) and refetches only the pages that changed.

`--retrieve-only` shows what the model would see without calling it. Use it first whenever an answer looks wrong: most bad answers come from bad retrieval.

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
- questions whose answer is only in a Personnel section

Change one setting at a time and give each run a label, so you can compare results:

```bash
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag chunk
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag index
CHUNK_WORDS=200 OVERLAP_WORDS=40 COLLECTION=c200 python -m hiphop_rag eval --label chunk200
```

(`chunk` overwrites `data/chunks.jsonl`, so re-run it before switching back.)

## Settings

All in `hiphop_rag/config.py`, overridable by environment variable: `EMBED_MODEL`, `CHAT_MODEL`, `CHUNK_WORDS`, `OVERLAP_WORDS`, `TOP_K`, `COLLECTION`, `FIRST_YEAR`, `LAST_YEAR`, `OLLAMA_URL`.

If you change `EMBED_MODEL`, use a new `COLLECTION` or run `index --reset`. The index records which embedder built it and refuses queries from a different one, because vectors from different models aren't comparable.

## GPU and gaming

Ollama unloads a model after about 5 minutes idle. To free VRAM right away: `ollama stop llama3.1:8b`, or quit Ollama.

## Tests

```bash
python -m pytest -q
```

The tests use synthetic fixture pages and a hashed bag-of-words embedder, so they need no network and no Ollama.

## Layout

```
hiphop_rag/
  config.py     settings
  wiki.py       MediaWiki API client
  ingest.py     corpus selection and download
  chunk.py      section-aware chunking
  embed.py      Ollama embedder, hash embedder for tests
  store.py      Chroma wrapper and the index command
  answer.py     retrieval, prompt, generation
  evaluate.py   retrieval metrics
data/seeds.txt  extra articles to always include
eval/           question sets and saved results
tests/          offline tests
```

## Data and license

Article text comes from English Wikipedia and is licensed CC BY-SA 4.0. The downloaded corpus and index are git-ignored and not redistributed; answers cite and link the source articles.
