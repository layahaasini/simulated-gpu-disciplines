#!/usr/bin/env python3
"""Agentic reverse-engineering: live job postings → responsibilities → ship bullets.

The derivation chain in docs/methodology.md, run by an agent instead of by
hand. Judgment stages call the Claude API; enforcement stays deterministic
(agent/audit.py) so the agent's claims are machine-checked, never trusted.

Stages, per discipline:

  research   Claude + web search finds live postings for the role and
             records exact quoted responsibility phrases with URLs
             → agent/evidence/<id>.json
  distill    Claude turns the evidence plus the route's lab catalog into
             responsibilities and ship bullets, every learn bullet backed
             by labs that exist on the route
             → agent/out/<id>.proposed.json  (then audited immediately)

With --no-catalog, distill runs before any curriculum exists: claims come
out unbound, and agent/design.py designs the route, the course outlines
and the labs from them — the from-scratch path.

The proposed analysis is a staging artifact: a human reviews it (and the
audit must pass) before anything is promoted into disciplines/*.json or the
discipline pages under docs/. The agent proposes; the validator disposes.

Usage:
  python3 agent/run.py <discipline-id>|all [--stage research|distill|all]

Needs:  pip install anthropic   and an API key in ANTHROPIC_API_KEY
        (or a profile from `ant auth login`).
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"

sys.path.insert(0, str(AGENT_DIR))
from audit import audit_proposed, build_lab_catalog, load_discipline  # noqa: E402

MODEL = "claude-opus-5-5"
# Server-side fallback: if a safety classifier declines a request, the API
# retries it on a fallback model inside the same call instead of failing.
BETAS = ["server-side-fallback-2026-07-01"]

EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string"},
        "postings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "company": {"type": "string"},
                    "url": {"type": "string"},
                    "phrases": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "company", "url", "phrases"],
                "additionalProperties": False,
            },
        },
        "caveats": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Honest notes: widened titles, thin evidence, etc.",
        },
    },
    "required": ["role", "postings", "caveats"],
    "additionalProperties": False,
}

ROLE_SCHEMA = {
    "type": "object",
    "properties": {
        "responsibilities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "posting": {"type": "integer"},
                                "phrase": {"type": "string"},
                            },
                            "required": ["posting", "phrase"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["text", "evidence"],
                "additionalProperties": False,
            },
        },
        "ship": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "context": {"type": "string"},
                    "learn": {"type": "array", "items": {"type": "string"}},
                    "backed_by": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "required": ["title", "context", "learn", "backed_by"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["responsibilities", "ship"],
    "additionalProperties": False,
}


def call(client, messages, *, tools=None, schema=None, max_tokens=16000):
    """One model call: streamed, resumes paused server-tool turns."""
    kwargs = dict(
        model=MODEL,
        max_tokens=max_tokens,
        betas=BETAS,
        fallbacks="default",
        messages=list(messages),
    )
    if tools:
        kwargs["tools"] = tools
    if schema:
        kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}

    while True:
        with client.beta.messages.stream(**kwargs) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "pause_turn":
            # Long-running web search paused mid-turn; send it back to resume.
            kwargs["messages"] = kwargs["messages"] + [
                {"role": "assistant", "content": msg.content}
            ]
            continue
        if msg.stop_reason == "refusal":
            detail = getattr(msg, "stop_details", None)
            raise RuntimeError(f"model declined the request: {detail}")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("response truncated at max_tokens; raise the limit")
        return msg


def text_of(msg) -> str:
    return "\n".join(b.text for b in msg.content if b.type == "text")


def prompt(name: str, **fields) -> str:
    return (AGENT_DIR / "prompts" / f"{name}.md").read_text().format(**fields)


def research(client, disc: dict) -> Path:
    """Stage 1: live postings → quoted evidence with URLs."""
    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "research", role=disc["name"], description=disc["description"]
        )}],
        tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 12}],
    )
    notes = text_of(msg)

    # Normalize the free-form research notes into the evidence schema.
    norm = call(
        client,
        [{"role": "user", "content":
            "Convert these job-posting research notes into the requested JSON. "
            "Keep quoted phrases exactly as quoted; invent nothing.\n\n" + notes}],
        schema=EVIDENCE_SCHEMA,
    )
    data = json.loads(text_of(norm))
    data = {"discipline": disc["id"], "retrieved": date.today().isoformat(), **data}

    out = AGENT_DIR / "evidence" / f"{disc['id']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"  evidence: {len(data['postings'])} postings → {out.relative_to(ROOT)}")
    for c in data["caveats"]:
        print(f"  caveat: {c}")
    return out


def distill(client, disc: dict, no_catalog: bool = False) -> Path:
    """Stage 2: evidence + lab catalog → responsibilities and ship bullets.

    With no_catalog, the claims are distilled before any labs exist (the
    from-scratch path): backed_by stays empty, and agent/design.py designs
    the curriculum from these claims and binds them afterwards.
    """
    ev_path = AGENT_DIR / "evidence" / f"{disc['id']}.json"
    evidence = json.loads(ev_path.read_text())

    if no_catalog:
        catalog_lines = ("(no labs exist yet — agent/design.py designs them "
                         "from these claims; leave every backed_by list empty)")
    else:
        # The catalog grounds the agent: it may only back claims with these labs.
        catalog = build_lab_catalog(disc)
        catalog_lines = "\n".join(
            f"- `{ref}` — {name[:160]}" for ref, name in catalog.items()
        )

    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "distill",
            role=disc["name"],
            evidence=json.dumps(evidence["postings"], indent=1),
            catalog=catalog_lines,
        )}],
        schema=ROLE_SCHEMA,
    )
    data = json.loads(text_of(msg))
    data = {"discipline": disc["id"], "derived_from": str(ev_path.name), **data}

    out = AGENT_DIR / "out" / f"{disc['id']}.proposed.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"  proposed: {len(data['responsibilities'])} responsibilities, "
          f"{len(data['ship'])} ship groups → {out.relative_to(ROOT)}")

    if no_catalog:
        print(f"  claims unbound — next: python3 agent/design.py {disc['id']}")
        return out

    # Machine-check the agent's claims right away.
    errors = audit_proposed(disc, data)
    if errors:
        print(f"  AUDIT FAILED ({len(errors)} problems) — fix before promoting:")
        for e in errors:
            print(f"    {e}")
    else:
        print("  audit: every proposed claim backed by a lab on the route")
    return out


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("disciplines", nargs="*", default=[],
                        help="discipline ids (default: all)")
    parser.add_argument("--stage", choices=["research", "distill", "all"],
                        default="all")
    parser.add_argument("--no-catalog", action="store_true",
                        help="distill claims before any labs exist; "
                             "agent/design.py designs the curriculum next")
    parser.add_argument("--name", help="role name for a discipline id with "
                                       "no disciplines/<id>.json yet")
    parser.add_argument("--description", help="role description for a new "
                                              "discipline id")
    opts = parser.parse_args()

    try:
        import anthropic
    except ImportError:
        print("pip install anthropic", file=sys.stderr)
        return 1

    all_ids = sorted(p.stem for p in (ROOT / "disciplines").glob("*.json"))
    ids = opts.disciplines or all_ids
    if ids == ["all"]:
        ids = all_ids

    client = anthropic.Anthropic()
    for disc_id in ids:
        if (ROOT / "disciplines" / f"{disc_id}.json").exists():
            disc = load_discipline(disc_id)
        elif opts.name and opts.description:
            disc = {"id": disc_id, "name": opts.name,
                    "description": opts.description}
        else:
            print(f"{disc_id}: no disciplines/{disc_id}.json — pass --name "
                  f"and --description for a new discipline", file=sys.stderr)
            return 1
        print(f"{disc_id} ({disc['name']})")
        if opts.stage in ("research", "all"):
            research(client, disc)
        if opts.stage in ("distill", "all"):
            distill(client, disc, no_catalog=opts.no_catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
