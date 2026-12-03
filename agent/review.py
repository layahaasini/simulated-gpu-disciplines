#!/usr/bin/env python3
"""Review panel: automated review of staged lessons, calibrated, sampled.

The deterministic audit checks what rules can check. This stage reviews
what rules cannot — wrong answers, muddled teaching, dishonest labs —
with two independent mechanisms:

  solve    a second pass answers every quiz question blind: it sees the
           reading and the questions, never the marked answers. Any
           disagreement with the key is flagged. Independent re-derivation
           is the double-entry bookkeeping of quizzes.
  panel    two reviewers with different briefs — a principal systems
           engineer for correctness and lab contracts, and a principal
           GenAI education engineer for teaching quality — each returns
           structured findings with severities, never prose.

Verdicts land in agent/out/reviews/<course>/<ch>.<lesson>.json:
`promote` (no blockers, solver agrees with the key) or `flag` (a human
looks at exactly the flagged points, not the whole lesson).

This narrows the human gate; it does not delete it. Humans own the
promotion policy, spot-check a sample of promoted lessons, and audit the
reviewers themselves with seeded defects (a reviewer that misses a
planted wrong answer is not a reviewer).

Usage:
  python3 agent/review.py <course> <ch>.<lesson> [...]
  python3 agent/review.py --staged            # review every staged lesson

Needs:  pip install anthropic   and an API key in ANTHROPIC_API_KEY.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"

sys.path.insert(0, str(AGENT_DIR))
from run import call, prompt, text_of  # noqa: E402

SOLVE_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "q": {"type": "integer"},
                    "answer_index": {"type": "integer"},
                },
                "required": ["q", "answer_index"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answers"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["promote", "revise"]},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"type": "string",
                                 "enum": ["blocker", "minor"]},
                    "where": {"type": "string"},
                    "issue": {"type": "string"},
                    "fix": {"type": "string"},
                },
                "required": ["severity", "where", "issue", "fix"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdict", "findings"],
    "additionalProperties": False,
}

PANEL = ("review-correctness", "review-pedagogy")


def blind_solve(client, lesson: dict) -> list:
    """Answer the quiz without the key; return disagreements with it."""
    questions = json.dumps(
        [{"q": i, "question": q["question"], "options": q["options"]}
         for i, q in enumerate(lesson["quiz"])], indent=1)
    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "solve", reading=lesson["reading"], questions=questions)}],
        schema=SOLVE_SCHEMA,
        max_tokens=4000,
    )
    solved = {a["q"]: a["answer_index"]
              for a in json.loads(text_of(msg))["answers"]}
    return [
        {"q": i, "solver": solved.get(i), "key": q["answer_index"],
         "question": q["question"][:90]}
        for i, q in enumerate(lesson["quiz"])
        if solved.get(i) != q["answer_index"]
    ]


def panel_review(client, lesson: dict) -> list:
    """Two independent reviewers, different briefs, structured findings."""
    lesson_json = json.dumps(lesson, indent=1)
    reviews = []
    for brief in PANEL:
        msg = call(
            client,
            [{"role": "user", "content": prompt(brief, lesson=lesson_json)}],
            schema=REVIEW_SCHEMA,
            max_tokens=8000,
        )
        reviews.append({"brief": brief, **json.loads(text_of(msg))})
    return reviews


def review(client, course: str, ref: str) -> str:
    """Review one staged lesson; returns the overall verdict."""
    path = AGENT_DIR / "out" / "lessons" / course / f"{ref}.json"
    lesson = json.loads(path.read_text())

    mismatches = blind_solve(client, lesson)
    reviews = panel_review(client, lesson)

    blockers = [f for r in reviews for f in r["findings"]
                if f["severity"] == "blocker"]
    verdict = ("promote" if not mismatches and not blockers
               and all(r["verdict"] == "promote" for r in reviews)
               else "flag")

    out = AGENT_DIR / "out" / "reviews" / course / f"{ref}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "course": course, "lesson": ref, "verdict": verdict,
        "solver_disagreements": mismatches, "reviews": reviews,
    }, indent=2) + "\n")

    print(f"  {course} {ref}: {verdict.upper()}")
    for m in mismatches:
        print(f"    solver disagrees on q{m['q']}: solver {m['solver']} "
              f"vs key {m['key']} — \"{m['question']}…\"")
    for r in reviews:
        for f in r["findings"]:
            print(f"    [{f['severity']}] ({r['brief']}) {f['where']}: "
                  f"{f['issue']} → {f['fix']}")
    return verdict


def main() -> int:
    try:
        import anthropic
    except ImportError:
        print("pip install anthropic", file=sys.stderr)
        return 1

    if "--staged" in sys.argv:
        targets = sorted(
            (p.parent.name, p.stem)
            for p in (AGENT_DIR / "out" / "lessons").glob("*/*.json")
            if re.match(r"^\d+\.\d+$", p.stem)
        )
    else:
        if len(sys.argv) < 3:
            print(__doc__, file=sys.stderr)
            return 1
        targets = [(sys.argv[1], ref) for ref in sys.argv[2:]]

    client = anthropic.Anthropic()
    flagged = 0
    for course, ref in targets:
        if review(client, course, ref) != "promote":
            flagged += 1
    n = len(targets)
    print(f"\n{n - flagged}/{n} promote, {flagged} flagged for human eyes")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
