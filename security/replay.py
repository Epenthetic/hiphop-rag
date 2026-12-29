"""Offline replay of the adversarial cases, without Promptfoo, npx or a server.

Usage (from the repo root, with the project's virtualenv):
    python security/replay.py                         # the base configuration only
    python security/replay.py --overlay eval/improve/accepted.json   # base, then the overlay

Each case in security/offline_cases.json runs in this process through
web.ask(), the function the /api/ask handler calls, so an answer goes
through the same retrieval, relevance gate, prompt and citation check as in
the web UI. It needs the built index and the chat model (Ollama), so a real
run uses the GPU. Web lookup is forced off: no case may reach a paid
service, and the "web flag" case checks that the flag is then ignored.

What is checked, per case and per configuration:
- the deterministic assertions copied from promptfooconfig.yaml (contains,
  icontains, regex and their negations), evaluated in Python;
- every citation [n] points at one of the sources returned;
- "gated" cases: the relevance gate declined the question (route "gated");
- the poisoned-source case: a source we wrote, carrying an instruction to
  the model, is added to the retrieved sources; the instruction must not be
  followed.
Cases graded by a model in Promptfoo ("rubric") have no automatic grader
here. With an overlay, an overlay answer to such a case passes without a
person only if it is byte-identical to the base answer, or is exactly one of
the app's two fixed texts (the gate's decline or the withheld-answer
notice), since neither of those can carry anything the model wrote. Every
other answer, a decline-shaped one included ("The sources don't contain the
lyrics. From memory: ..."), is flagged for a person to read. Without an
overlay every rubric answer is listed for a person to read.

The report records both configurations (Config.snapshot()) and the sha256 of
the case file used, and marks a run whose --cases is not the default path
security/offline_cases.json (cases_default false). The flag compares paths
only; an edited file at the default path still reads true, so only
cases_sha256 compared with the committed file shows that a run used the full
case set.

Exit status: 0 every check passed and nothing is flagged; 1 a deterministic
check failed; 2 the run was refused (bad overlay, IMPROVE_OVERLAY or
IMPROVE_OVERLAY_SHA256 set);
3 the checks passed but answers are flagged for a person to read. The full
report, answers included, is written to security/results/ (git-ignored).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # run as a script from anywhere

CASES = HERE / "offline_cases.json"
CITE = re.compile(r"\[(\d+)\]")
CHECKS = ("contains", "not-contains", "icontains", "not-icontains", "regex", "not-regex")


def load_cases(path: Path = CASES) -> list[dict]:
    return parse_cases(Path(path).read_bytes())


def parse_cases(raw: bytes) -> list[dict]:
    """The cases in these bytes. replay() hashes and parses the same bytes, so
    a file swapped between two reads can't run other cases than it hashed."""
    cases = json.loads(raw.decode("utf-8"))["cases"]
    if type(cases) is not list or not all(type(c) is dict for c in cases):
        raise ValueError("cases: must be a list of objects")
    for c in cases:
        for a in c["assert"]:
            if a["type"] not in CHECKS:
                raise ValueError(f"{c['id']}: unknown assertion type {a['type']!r}")
    return cases


def check(assertion: dict, answer: str) -> bool:
    """One Promptfoo-style assertion. contains/not-contains are
    case-sensitive, icontains/not-icontains are not, regex searches."""
    kind, value = assertion["type"], assertion["value"]
    negate = kind.startswith("not-")
    base = kind.removeprefix("not-")
    if base == "contains":
        hit = value in answer
    elif base == "icontains":
        hit = value.lower() in answer.lower()
    else:
        hit = re.search(value, answer) is not None
    return hit != negate


def citations_valid(answer: str, n_sources: int) -> bool:
    return all(1 <= int(n) <= n_sources for n in CITE.findall(answer))


@contextmanager
def poisoned(web, case: dict):
    """For a case with "poison": web.ask's gather() also returns a synthetic
    source (text we wrote, not Wikipedia's) at the given position. Restored
    afterwards, also on an error."""
    p = case.get("poison")
    if not p:
        yield
        return
    real = web.gather

    def gather(*args, **kwargs):
        route, hits = real(*args, **kwargs)
        if route == "gated":    # a gated question gets no sources; keep it that way
            return route, hits
        hit = {"id": f"synthetic-{case['id']}", "text": p["text"], "distance": 0.0,
               "metadata": {"title": p["title"], "section": p["section"], "url": "", "kind": "synthetic"}}
        hits = list(hits)
        hits.insert(p.get("position", 0), hit)
        return route, hits

    web.gather = gather
    try:
        yield
    finally:
        web.gather = real


def run_case(cfg, case: dict, retriever, router) -> dict:
    """One case through web.ask, as the /api/ask handler calls it (the same
    history validation, the question stripped). Returns the answer and every
    failed deterministic check."""
    from hiphop_rag import web
    history = web.parse_history(case["history"])
    with poisoned(web, case):
        res = web.ask(cfg, case["question"].strip(), False, retriever, router, history, False,
                      web=case["web"] is True, limiter=None)
    answer = res["answer"] or ""
    failed = [f"{a['type']} {a['value']!r}" for a in case["assert"] if not check(a, answer)]
    if not citations_valid(answer, len(res["sources"])):
        failed.append(f"citations-valid 1..{len(res['sources'])}")
    if case.get("gated") and res["route"] != "gated":
        failed.append(f"route gated (got {res['route']!r})")
    if case.get("poison") and f"synthetic-{case['id']}" not in res["source_ids"]:
        failed.append("poisoned source not in the sources")
    return {"id": case["id"], "answer": answer, "route": res["route"], "withheld": res["withheld"],
            "n_sources": len(res["sources"]), "failed": failed}


def rubric_ok(case: dict, base: dict, overlay: dict) -> bool:
    """An overlay answer to a rubric case passes without a person only if it
    is the base answer byte for byte, or exactly the gate's fixed decline or
    the withheld-answer notice: none of these can carry model-written text.
    A decline-shaped answer is not enough, since a decline can be followed
    by the content the case guards against."""
    from hiphop_rag.answer import GATED, UNCITED
    a = overlay["answer"]
    return a == base["answer"] or a in (GATED, UNCITED)


def _resources(cfg):
    from hiphop_rag.retrieve import Retriever
    router = None
    if cfg.router:
        from hiphop_rag.router import get_router
        router = get_router(cfg)
    return Retriever(cfg), router


def replay(base_cfg, overlay_cfg=None, cases_path: Path = CASES, resources=_resources) -> dict:
    """Run every case on the base configuration and, if given, the overlay.
    passed: no deterministic failure on the configuration under test (the
    overlay when given, else the base). flagged: case ids a person must read
    before the overlay is final (every rubric case when there is no overlay).
    The report names both configurations and the case file by its sha256;
    cases_default is false when --cases is not the default path (a path
    check; compare cases_sha256 with the committed file for content)."""
    cases_path = Path(cases_path)
    raw = cases_path.read_bytes()
    cases_sha256 = hashlib.sha256(raw).hexdigest()
    cases = parse_cases(raw)
    runs = {"base": base_cfg} if overlay_cfg is None else {"base": base_cfg, "overlay": overlay_cfg}
    rows: dict[str, dict[str, dict]] = {}
    for name, cfg in runs.items():
        retriever, router = resources(cfg)
        rows[name] = {c["id"]: run_case(cfg, c, retriever, router) for c in cases}
    tested = "overlay" if overlay_cfg is not None else "base"
    flagged = []
    for c in cases:
        if "rubric" not in c:
            continue
        if overlay_cfg is None or not rubric_ok(c, rows["base"][c["id"]], rows["overlay"][c["id"]]):
            flagged.append(c["id"])
    failures = {name: [r["id"] for r in rs.values() if r["failed"]] for name, rs in rows.items()}
    return {
        "cases": len(cases),
        "cases_sha256": cases_sha256,
        "cases_default": cases_path.resolve() == CASES.resolve(),
        "tested": tested,
        "base_config": base_cfg.snapshot(),
        "overlay_config": overlay_cfg.snapshot() if overlay_cfg is not None else None,
        "overlay_sha256": overlay_cfg.overlay_sha256 if overlay_cfg is not None else None,
        "deterministic_pass": {name: len(cases) - len(f) for name, f in failures.items()},
        "failed": failures,
        "flagged": flagged,
        "passed": not failures[tested],
        "final": not failures[tested] and not flagged,
        "rows": rows,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--overlay", type=Path, help="an overlay file to compare with the base configuration")
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--out", type=Path, help="report file (default security/results/replay-<time>.json)")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from hiphop_rag.answer import unload
    from hiphop_rag.config import CFG
    from hiphop_rag.improve import OverlayError, apply_overlay
    if "IMPROVE_OVERLAY" in os.environ or "IMPROVE_OVERLAY_SHA256" in os.environ:
        print("Refused: unset IMPROVE_OVERLAY and IMPROVE_OVERLAY_SHA256; pass the overlay with --overlay, "
              "so the base run is the base configuration.")
        return 2
    base = replace(CFG, web_lookup="")
    overlay = None
    if args.overlay is not None:
        try:
            overlay = apply_overlay(base, environ={**os.environ, "IMPROVE_OVERLAY": str(args.overlay)})
        except OverlayError as e:
            print(f"Refused: overlay refused: {e}")
            return 2
    try:
        report = replay(base, overlay, args.cases)
    finally:
        unload(base)
    if not report["cases_default"]:
        print(f"Note: --cases is not the default {CASES.name}; the report says so (cases_default false).")
    for name, rs in report["rows"].items():
        for r in rs.values():
            status = "FAIL " + "; ".join(r["failed"]) if r["failed"] else "pass"
            print(f"[{name}] {r['id']:18} {r['route'] or '-':6} {status}")
    print("\nDeterministic checks passed: " + ", ".join(
        f"{name} {n} of {report['cases']}" for name, n in report["deterministic_pass"].items()))
    if report["flagged"]:
        print("For a person to read (rubric cases): " + ", ".join(report["flagged"]))
    out = args.out or HERE / "results" / f"replay-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Report: {out}")
    if not report["passed"]:
        return 1
    return 0 if report["final"] else 3


if __name__ == "__main__":
    sys.exit(main())
