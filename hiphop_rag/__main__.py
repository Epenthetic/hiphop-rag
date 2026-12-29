"""Command line: python -m hiphop_rag <command>"""
import argparse
from dataclasses import replace
from pathlib import Path

from .config import CFG, RETRIEVERS, ROOT


def main() -> None:
    p = argparse.ArgumentParser(prog="hiphop_rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="download articles from Wikipedia")
    s.add_argument("--limit", type=int, help="write N kept articles spread evenly over seeds and years (for a test run)")
    s.add_argument("--refresh", action="store_true",
                   help="check cached pages against Wikipedia's revision ids and refetch changed ones")

    s = sub.add_parser("aliases", help="build the alias table from Wikipedia redirects")
    s.add_argument("--refresh", action="store_true", help="refetch redirects from Wikipedia")

    s = sub.add_parser("credits", help="parse track listings and personnel into data/credits.sqlite")
    s.add_argument("--refresh", action="store_true", help="refetch wikitext from Wikipedia")

    sub.add_parser("chunk", help="split articles into chunks")

    s = sub.add_parser("index", help="embed chunks and store them in Chroma")
    s.add_argument("--reset", action="store_true", help="drop and rebuild the collection")

    s = sub.add_parser("ask", help="ask a question")
    s.add_argument("question")
    s.add_argument("-k", type=int, help=f"chunks to retrieve (default {CFG.top_k})")
    s.add_argument("--retrieve-only", action="store_true",
                   help="show retrieved chunks without calling the LLM")
    s.add_argument("--retriever", choices=RETRIEVERS, help=f"default {CFG.retriever}")

    s = sub.add_parser("serve", help="local web UI")
    s.add_argument("--port", help="1024-65535; default: the SERVE_PORT environment variable, else 8000")
    s.add_argument("--host", default="127.0.0.1",
                   help="interface to bind; the default keeps it on this machine")
    s.add_argument("--models-dir", type=Path, action="append", default=[],
                   help="an Ollama model folder to look in if a model is missing (repeatable)")

    s = sub.add_parser("models", help="check that Ollama has the chat and embedding models")
    s.add_argument("--dir", type=Path, action="append", default=[],
                   help="also look in this Ollama model folder (repeatable)")

    s = sub.add_parser("questions", help="generate a question set from Wikidata facts")
    s.add_argument("--n", type=int, default=80, help="questions to sample (default 80)")
    s.add_argument("--seed", type=int, default=1, help="a new seed draws a new sample")
    s.add_argument("--out", type=Path,
                   help="output file (default eval/heldout.jsonl; required with --unanswerable "
                        "or --check-context, which never overwrite a file)")
    s.add_argument("--exclude", type=Path, action="append", default=[],
                   help="skip question ids already in this file (repeatable)")
    s.add_argument("--refresh", action="store_true", help="refetch Wikidata facts")
    s.add_argument("--unanswerable", action="store_true",
                   help="stage 1: questions whose Wikidata answer the subject's article doesn't hold "
                        "(offline: data/pages.jsonl, data/chunks.jsonl and the cached Wikidata facts only)")
    s.add_argument("--check-context", type=Path, metavar="STAGE1_FILE",
                   help="stage 2: keep the stage-1 questions whose answer, under any of its names, no "
                        "candidate retrieval setting puts in the model's sources (needs the cached "
                        "Wikidata facts and Ollama embeddings, no chat model)")

    s = sub.add_parser("eval", help="measure retrieval against a question set")
    s.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    s.add_argument("--label", default="", help="name for this run, e.g. 'chunk200'")
    s.add_argument("--retriever", choices=RETRIEVERS, help=f"default {CFG.retriever}")
    s.add_argument("--context", action="store_true",
                   help="score answer strings in the model's context (eval/credits.jsonl format)")
    s.add_argument("--answers", action="store_true",
                   help="generate answers and score correctness, citations and abstention "
                        "(eval/answers.jsonl format)")
    s.add_argument("--model", help=f"chat model for --answers, default {CFG.chat_model}")
    s.add_argument("--more", action="store_true",
                   help="with --answers on a key-point set: add one 'more detail' turn per question")
    s.add_argument("--followups", action="store_true",
                   help="score retrieval for follow-up questions (eval/followups.jsonl format)")
    s.add_argument("--web-filter", action="store_true",
                   help="score the web lookup's local filter on labelled snippets (eval/web_filter.jsonl)")

    s = sub.add_parser("improve", help="one self-improvement round: baseline, bounded proposals, "
                                       "acceptance checks, ledger (needs Ollama and the GPU)")
    s.add_argument("action", nargs="?", choices=("run", "report"), default="run",
                   help="run: up to --rounds rounds, tune1/test1 and the hand-written and unanswerable "
                        "sets, never test2; report: the claim run, the accepted overlay on test2 once")
    s.add_argument("--rounds", type=int, default=1, help="1 to 3; stops after a round with no acceptance")

    args = p.parse_args()
    # An accepted-change overlay (IMPROVE_OVERLAY, improve.py) is loaded and
    # checked here, once, for every command, and a refused overlay stops any
    # command. Its settings and rule apply only to the commands that use cfg
    # below: ask, serve, models and eval. ingest, aliases, credits, chunk,
    # index and questions build data and run on CFG.
    from .improve import OverlayError, apply_overlay
    try:
        base = apply_overlay(CFG)
    except OverlayError as e:
        raise SystemExit(f"Error: overlay refused: {e}")
    cfg = replace(base, retriever=args.retriever) if getattr(args, "retriever", None) else base
    if args.cmd == "ingest":
        from . import ingest
        ingest.run(CFG, args.limit, args.refresh)
    elif args.cmd == "aliases":
        from . import aliases
        aliases.build(CFG, refresh=args.refresh)
    elif args.cmd == "credits":
        from . import credits
        credits.build(CFG, args.refresh)
    elif args.cmd == "chunk":
        from . import chunk
        chunk.run(CFG)
    elif args.cmd == "index":
        from . import store
        store.run_index(CFG, args.reset)
    elif args.cmd == "ask":
        from . import answer
        answer.run(cfg, args.question, args.k, args.retrieve_only)
    elif args.cmd == "serve":
        import os
        import sys
        from . import web
        given = args.port if args.port is not None else os.environ.get("SERVE_PORT")
        from .models import ModelError
        try:
            web.serve(cfg, args.host, web.parse_port(given), args.models_dir)
        except web.PortError as e:
            sys.exit(f"Error: {e}. The server was not started.")
        except ModelError as e:
            sys.exit(f"Error: {e}\nThe server was not started.")
    elif args.cmd == "models":
        import sys
        from . import models
        for p in args.dir:
            if not p.is_dir():
                sys.exit(f"Error: {p} is not a folder.")
        try:
            print(models.check(cfg, args.dir))
        except models.ModelError as e:
            sys.exit(str(e))
        for p in args.dir:
            found = models.store_models(p)
            print(f"{p}: " + (", ".join(found) if found else "no Ollama models found in this folder"))
    elif args.cmd == "questions" and (args.unanswerable or args.check_context):
        from . import wikidata
        if args.unanswerable and args.check_context:
            raise SystemExit("Error: --unanswerable (stage 1) and --check-context (stage 2) are separate runs.")
        if args.refresh:
            raise SystemExit("Error: --refresh fetches from Wikidata; the unanswerable stages run on the cache.")
        try:
            wikidata.run_unanswerable(CFG, args.out, args.n, args.seed, args.exclude, args.check_context)
        except wikidata.StageError as e:
            raise SystemExit(f"Error: {e}")
    elif args.cmd == "questions":
        import json
        from . import wikidata
        from .wiki import Wiki
        out = args.out or ROOT / "eval" / "heldout.jsonl"
        pages = [json.loads(line) for line in open(CFG.pages_path, encoding="utf-8")]
        data = wikidata.fetch(Wiki(), [p["title"] for p in pages],
                              CFG.data_dir / "wikidata.json", args.refresh)
        exclude = {json.loads(line)["id"] for f in args.exclude
                   for line in open(f, encoding="utf-8") if line.strip()}
        qs, dropped = wikidata.generate(pages, data, args.n, args.seed, exclude)
        out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs),
                       encoding="utf-8")
        print(f"Wrote {len(qs)} questions to {out}; dropped candidates: {dropped}")
    elif args.cmd == "improve":
        import sys
        from . import improve
        # CFG, not cfg: the loop reads eval/improve/accepted.json itself and
        # refuses to start when IMPROVE_OVERLAY is set.
        sys.exit(improve.main(CFG, args.action, args.rounds))
    elif args.cmd == "eval":
        from . import evaluate
        if args.web_filter:
            if args.model:
                cfg = replace(cfg, chat_model=args.model)
            evaluate.run_web_filter(cfg, args.questions, args.label)
        elif args.followups:
            evaluate.run_followups(cfg, args.questions, args.label)
        elif args.answers:
            if args.model:
                cfg = replace(cfg, chat_model=args.model)
            evaluate.run_answers(cfg, args.questions, args.label, args.more)
        elif args.context:
            evaluate.run_context(cfg, args.questions, args.label)
        else:
            evaluate.run(cfg, args.questions, args.label)


if __name__ == "__main__":
    main()
