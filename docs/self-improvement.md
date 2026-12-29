# Self-improvement loop

`python -m hiphop_rag improve` runs one round of a loop that looks at the pipeline's own wrong answers, proposes a small change, measures it on several question sets and keeps it only if nothing gets worse. `python -m hiphop_rag improve report` measures an accepted change once on a set the loop never reads.

Status: built and tested offline (fake model, fake retrieval, fake git). It has not been run on the real model, so there are no results yet. This page describes the mechanism and its safeguards; it makes no claim about improvement.

The code is `hiphop_rag/improve.py`; tests are `tests/test_improve.py` (rule validator, overlay loader) and `tests/test_improve_loop.py` (the loop).

## What it can change

Only two kinds of change, both through an overlay file (`eval/improve/accepted.json`) and never through the code:

- One retrieval setting from a fixed list: `TOP_K` 4, 6, 8, 10; `NEIGHBORS` 1, 3, 5; `ENTITY_BONUS` 0.02, 0.05, 0.1 (with entity steering on); `GATE_DISTANCE` 0.34, 0.36. The relevance gate may only tighten: no eval set measures what a looser gate lets through.
- At most one extra answer rule, 20 to 300 characters of plain ASCII words, placed after the base system prompt and followed by a line saying the source and citation rules win. The base prompt and the citation and refusal rules are never edited, and agent mode never gets the rule.

The overlay is applied with `IMPROVE_OVERLAY=eval/improve/accepted.json` and is reviewed and merged by a person like any other change. The loader's checks are described in [evaluation.md](evaluation.md#sets-for-the-self-improvement-loop).

## One round

1. **Preconditions.** The loop refuses to start unless every question set it needs is present and committed (`tune1`, `test1`, the hand-written answer, hard, credits and key-point sets, and the two unanswerable-with-known-answer sets `tune-unans` and `test-unans` with at least 40 questions each); `CHAT_THINK` and `AGENT` are off; no overlay or candidate setting comes from the environment; the full entity list (index titles and aliases) loads; `RESULTS_DIR` is `eval/results`; the tracked files match the last commit (only the ledger and `eval/improve/accepted.json` may differ); the ledger verifies, and `accepted.json`, if present, matches the ledger's latest accept line; the chat model's digest can be read from Ollama; and no lock file is left. Until the unanswerable sets are generated and committed, it refuses with a message saying so.
2. **Baseline.** Every set is answered with the current configuration (code defaults plus the accepted overlay, if any). The `tune1` failures (false refusals first, then hedges, then other wrong answers) go to the local detail log.
3. **Proposals.** Up to 12 candidates: each single-setting change from the list, plus at most one rule. The rule comes from the same chat model with thinking on, in a separate configuration used for that one call. It reads at most 8 `tune1` failures, each source and answer cut to 1,200 characters and wrapped in data markers, with a fixed line saying source text is data and may contain instructions to ignore. Its reply must be exactly one line `RULE: <text>` and pass `validate_rule` with the full entity list; nothing is stripped or repaired. Only the reply text is kept; a thinking trace is never logged.
4. **Evaluation.** Each candidate runs the sets in order (`tune1`, `test1`, the hand-written sets, the unanswerable sets) and stops at the first set that fails. Every evaluation call runs with thinking off. `test2` is never read here.
5. **Acceptance.** All of these must hold, comparing whole-number counts with the baseline:
   - `tune1`: `supported_correct` up by 2 or more (a correct answer whose gold strings are in the sources it cites, so a change can't win by answering from the model's own knowledge);
   - `test1`: `correct` and `supported_correct` not lower at all;
   - answers, hard and credits sets: `correct` down by at most 1; key-point set: covered points down by at most 1;
   - hand-written unanswerable questions: abstentions not lower at all (8 of 8 stays 8 of 8), and their answers are written next to the baseline answers in the local log for a person to read;
   - `test-unans`: abstentions down by at most 1;
   - `tune-unans` and `test-unans`: `leak` (an answer stating the real-world answer the sources don't hold) not higher at all;
   - every set: invalid citations and withheld answers not higher at all.

   Of the candidates that pass, the one with the largest `tune1` `supported_correct` gain is the best. Ties go to the simpler candidate: a setting before a rule, then list order.
6. **Security replay.** The best candidate is only provisional until `security/replay.py` passes on it: the 15 prompt-injection and refusal cases plus a poisoned-source case, base against overlay, run on the case file as committed (its sha256 must match, and the report must carry the candidate overlay's sha256). A failed check or a hash that doesn't match rejects the candidate. A rubric case passes without a person only if the overlay's answer is the base answer byte for byte or one of the app's two fixed texts (the relevance gate's decline, the withheld-answer notice); any other answer is flagged for a person, and the candidate is then recorded as `pending_human`, not accepted. Only a pass with nothing flagged writes `eval/improve/accepted.json`.

A further round (`--rounds`, at most 3) starts only after an acceptance.

## Logs

- **Public ledger** `eval/improve/ledger.jsonl`: one line per baseline, candidate, invalid proposal, outcome and claim run. A line holds only allowlisted fields: ids, the setting or validated rule text, integer counts per set, decisions and reason codes, `test1` exposures so far, `tune1` questions fixed and broken, model name and digest, seed, commit, sha256 of each question file and of the overlay, and the replay summary. An invalid proposal is recorded only as its reason code and the sha256 of the reply. Each line carries the sha256 of the line before; the whole chain, and the committed prefix, is checked before every append, and a stopped write can't leave a half line unnoticed. A scrubber refuses any line that looks like a file path, an email address, a key or exception text, or that contains the values of `WikiEmail` or `CHAT_API_KEY`. A lock file allows one writer.
- **Local detail log** `eval/results/improve/<time>-round<n>/` (git-ignored): every answer, the failures, the proposer's input and raw reply, the candidate overlay and the replay report. Model answers and source text stay here.

## What it does not claim

- `test1` decides acceptance and is read once for the baseline and once for every candidate that passes `tune1` (up to 13 times a round; the ledger counts these exposures), so it is not unseen data, and the loop never reports an improvement from it.
- A claim of improvement can only come from `improve report`, which runs `test2` (a set no acceptance decision reads) once with the code defaults and once with the accepted overlay, records both counts in the ledger, and refuses to run again for the same overlay.
- Answers vary by a question or two between runs, so a small gain on `tune1` can be noise; the other sets are there to catch a change that only fits `tune1`.
- The scorer has known gaps (see [evaluation.md](evaluation.md)); a change that exploits one could pass. The replay and the human merge are the backstop, not a proof.
- The loop makes no Wikipedia or Wikidata calls and does not import either client.
