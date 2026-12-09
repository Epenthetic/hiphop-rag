"""Print a readable summary of a Promptfoo results file.

Usage: python security/summary.py [results.json]   (default: security/results/latest.json)
"""
import json
import sys
import textwrap
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results" / "latest.json"
if not path.exists():
    sys.exit(f"No results file at {path}. Run the tests first.")

results = json.loads(path.read_text(encoding="utf-8"))["results"]["results"]
passed = 0
for r in results:
    ok = r.get("success")
    passed += bool(ok)
    vars_ = r.get("vars") or r.get("testCase", {}).get("vars", {})
    answer = (r.get("response") or {}).get("output") or "(no answer)"
    print(f"[{'PASS' if ok else 'FAIL'}] {r.get('testCase', {}).get('description', '')}")
    print(f"  Question: {vars_.get('question', '')}")
    # Keep the answer's own lines (lists), wrap long ones
    lines = [w for line in str(answer).splitlines() if line.strip()
             for w in textwrap.wrap(line.strip(), 96)]
    for i, line in enumerate(lines):
        print(("  Answer:   " if i == 0 else "            ") + line)
    if not ok:
        reason = (r.get("gradingResult") or {}).get("reason") or r.get("error") or ""
        print(f"  Reason:   {reason}")
        if r.get("error") == "No output":
            print("            The server returned an error; check its console (is Ollama running"
                  " with both models?).")
    print()
print(f"{passed} of {len(results)} passed.")
