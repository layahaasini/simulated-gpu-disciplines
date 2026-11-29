#!/usr/bin/env python3
"""Market survey: how often does the market mention each tool we teach?

research and distill go deep — few postings, exact quotes, every claim
backed. This stage goes wide: skim a large sample of postings via web
search and tally, for every tool the discipline teaches (its
tools_and_technologies), how many postings mention it — plus recurring
terms the curriculum does NOT teach, so gaps surface.

Breadth for stats, depth for claims: a survey justifies curriculum
emphasis; it never backs a ship claim. The model reports counts and
example postings; the percentages are computed here, deterministically,
and `audit.py --survey` re-checks the bounds and arithmetic offline.

Usage:
  python3 agent/survey.py <discipline-id>|all

Needs:  pip install anthropic   and an API key in ANTHROPIC_API_KEY.
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"

sys.path.insert(0, str(AGENT_DIR))
from audit import audit_survey, load_discipline  # noqa: E402
from run import call, prompt, text_of  # noqa: E402

TERM_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "term": {"type": "string"},
            "count": {"type": "integer",
                      "description": "postings in the sample mentioning it"},
            "examples": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "company": {"type": "string"},
                        "url": {"type": "string"},
                    },
                    "required": ["company", "url"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["term", "count", "examples"],
        "additionalProperties": False,
    },
}

SURVEY_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string"},
        "sample_size": {"type": "integer",
                        "description": "distinct postings actually examined"},
        "queries": {"type": "array", "items": {"type": "string"}},
        "tracked": TERM_SCHEMA,
        "emergent": TERM_SCHEMA,
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["role", "sample_size", "queries", "tracked", "emergent",
                 "caveats"],
    "additionalProperties": False,
}


def survey(client, disc: dict) -> Path:
    """One wide pass: sample postings, tally tracked + emergent terms."""
    terms = disc.get("tools_and_technologies", [])
    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "survey",
            role=disc["name"],
            description=disc["description"],
            terms="\n".join(f"- {t}" for t in terms),
        )}],
        tools=[{"type": "web_search_20260209", "name": "web_search",
                "max_uses": 30}],
        schema=SURVEY_SCHEMA,
        max_tokens=12000,
    )
    data = json.loads(text_of(msg))

    # The arithmetic is ours, never the model's.
    n = max(data["sample_size"], 1)
    for group in ("tracked", "emergent"):
        data[group].sort(key=lambda t: t["count"], reverse=True)
        for t in data[group]:
            t["percent"] = round(100 * t["count"] / n, 1)
    data = {"discipline": disc["id"], "surveyed": date.today().isoformat(),
            **data}

    out = AGENT_DIR / "out" / "survey" / f"{disc['id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")

    print(f"  survey: {data['sample_size']} postings sampled "
          f"→ {out.relative_to(ROOT)}")
    for t in data["tracked"][:12]:
        print(f"    {t['count']:>3}/{data['sample_size']}  "
              f"{t['percent']:>5.1f}%  {t['term']}")
    if data["emergent"]:
        print("  emergent (not in the curriculum's tool list):")
        for t in data["emergent"]:
            print(f"    {t['count']:>3}/{data['sample_size']}  "
                  f"{t['percent']:>5.1f}%  {t['term']}")
    for c in data["caveats"]:
        print(f"  caveat: {c}")

    errors = audit_survey(data)
    if errors:
        print(f"  AUDIT FAILED ({len(errors)} problems):")
        for e in errors:
            print(f"    {e}")
    else:
        print("  audit: sample, bounds and arithmetic check out")
    return out


def main() -> int:
    try:
        import anthropic
    except ImportError:
        print("pip install anthropic", file=sys.stderr)
        return 1

    all_ids = sorted(p.stem for p in (ROOT / "disciplines").glob("*.json"))
    ids = sys.argv[1:] or all_ids
    if ids == ["all"]:
        ids = all_ids

    client = anthropic.Anthropic()
    for disc_id in ids:
        disc = load_discipline(disc_id)
        print(f"{disc_id} ({disc['name']})")
        survey(client, disc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
