#!/usr/bin/env python3
"""Ground-truth check of the evidence files — no API key, network only.

audit.py proves the pipeline is internally consistent: every claim cites
evidence, every reference resolves. This closes the gap consistency can't:
that the postings in agent/evidence/*.json are real. For every posting it
re-fetches the recorded URL and checks that every quoted phrase actually
appears in the page.

Honest about its own limits:

- A page that cannot be fetched (many job boards block scripts) is
  reported as UNVERIFIABLE, not failed — an unreachable page cannot
  disprove a quote. Open those URLs yourself.
- A phrase missing from a fetched page is a FAILURE — but on a
  script-rendered page it can be a false alarm, so open the URL before
  rejecting the evidence. A phrase found is found.

Usage:
  python3 agent/verify.py                 # verify every evidence file
  python3 agent/verify.py <discipline-id> # verify one
  python3 agent/verify.py --strict        # unverifiable pages also fail

Exit 1 if any phrase is missing from a fetched page (with --strict, also
if anything was unverifiable).
"""

import html
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "agent" / "evidence"

USER_AGENT = "Mozilla/5.0 (compatible; evidence-check)"
TIMEOUT = 20


def normalize(text: str) -> str:
    """Fold case, whitespace and typography so quotes match page prose."""
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"')
                .replace("–", "-").replace("—", "-")
                .replace(" ", " "))
    return re.sub(r"\s+", " ", text).lower().strip()


def page_text(url: str) -> str:
    """The page as searchable text: tags stripped, entities unescaped.

    Script bodies are kept on purpose — job boards often carry the posting
    text in embedded JSON — and a stray match there still proves the
    phrase is in the page resource.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return normalize(html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def verify_file(path: Path) -> dict:
    """Check one evidence file; returns counts of found/missing/unverifiable."""
    data = json.loads(path.read_text())
    counts = {"found": 0, "missing": 0, "unverifiable": 0}
    print(f"{path.stem} ({len(data['postings'])} postings)")
    for i, posting in enumerate(data["postings"]):
        where = f"[{i}] {posting['company']} — {posting['title']}"
        try:
            text = page_text(posting["url"])
        except Exception as exc:  # noqa: BLE001 — any fetch failure, same answer
            counts["unverifiable"] += len(posting["phrases"])
            print(f"  ?? {where}: could not fetch ({exc}) — open it yourself:")
            print(f"     {posting['url']}")
            continue
        # Canary: a board can answer 200 with a different page than a browser
        # shows (a job index, a script-rendered shell). If the posting's own
        # title is not in the text, the page did not serve the posting — that
        # cannot disprove a quote, so it is unverifiable, not a failure.
        if normalize(posting["title"]) not in text:
            counts["unverifiable"] += len(posting["phrases"])
            print(f"  ?? {where}: page did not serve the posting "
                  f"(title not in page text) — open it yourself:")
            print(f"     {posting['url']}")
            continue
        for phrase in posting["phrases"]:
            if normalize(phrase) in text:
                counts["found"] += 1
            else:
                counts["missing"] += 1
                print(f"  !! {where}: phrase not on the page:")
                print(f"     \"{phrase}\"")
    ok = counts["found"]
    print(f"  {ok} phrase(s) confirmed on their pages, "
          f"{counts['missing']} missing, {counts['unverifiable']} unverifiable")
    return counts


def main() -> int:
    strict = "--strict" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    paths = ([EVIDENCE_DIR / f"{a}.json" for a in args] if args
             else sorted(EVIDENCE_DIR.glob("*.json")))
    if not paths:
        print("no evidence files under agent/evidence/ — run the research "
              "stage first")
        return 0

    totals = {"found": 0, "missing": 0, "unverifiable": 0}
    for path in paths:
        if not path.exists():
            print(f"no evidence file at {path.relative_to(ROOT)}")
            return 1
        for k, v in verify_file(path).items():
            totals[k] += v

    failed = totals["missing"] > 0 or (strict and totals["unverifiable"] > 0)
    print(f"\n{'FAIL' if failed else 'ok'} — {totals['found']} confirmed, "
          f"{totals['missing']} missing, {totals['unverifiable']} unverifiable")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
