#!/usr/bin/env python3
"""Design stage: role analysis → discipline route and course outlines.

run.py reverse-engineers the role (research, distill); this stage designs
the curriculum itself from that analysis, so the whole chain — postings →
claims → skeleton → lessons — runs agent-side. Like every stage, output is
staged and machine-checked, never trusted:

  route     claims → an ordered course route with chapter scopes
            → agent/out/design/<id>/route.json
  outlines  one full course outline per designed course
            → agent/out/design/<id>/courses/<course-id>.json
  bind      fill every claim's backed_by with labs from the staged
            outlines → agent/out/design/<id>/designed.json
  audit     agent/audit.py --design enforces the structural rules and
            that every claim resolves to a designed lab

For a from-scratch design, run distill without a lab catalog first:

  python3 agent/run.py <id> --stage distill --no-catalog

Nothing is promoted into curricula/ or disciplines/ without passing the
audit and a human read.

Usage:
  python3 agent/design.py <discipline-id> [--stage route|outlines|bind|all]
  python3 agent/design.py <new-id> --name "..." --description "..."

Needs:  pip install anthropic   and an API key in ANTHROPIC_API_KEY.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"

sys.path.insert(0, str(AGENT_DIR))
from audit import DESIGN_DIR, audit_design, build_design_catalog  # noqa: E402
from run import ROLE_SCHEMA, call, prompt, text_of  # noqa: E402

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "prerequisites": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Reused foundation courses the route starts with",
        },
        "courses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "course_id": {"type": "string",
                                  "description": "kebab-case identifier"},
                    "course_name": {"type": "string"},
                    "description": {"type": "string"},
                    "chapters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chapter_id": {"type": "integer"},
                                "project_name": {"type": "string"},
                                "goal": {"type": "string"},
                                "topics": {"type": "array",
                                           "items": {"type": "string"}},
                            },
                            "required": ["chapter_id", "project_name",
                                         "goal", "topics"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["course_id", "course_name", "description",
                             "chapters"],
                "additionalProperties": False,
            },
        },
        "capstone": {
            "type": "object",
            "properties": {
                "course_id": {"type": "string"},
                "chapter": {"type": "integer"},
                "description": {"type": "string"},
            },
            "required": ["course_id", "chapter", "description"],
            "additionalProperties": False,
        },
    },
    "required": ["prerequisites", "courses", "capstone"],
    "additionalProperties": False,
}

OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "track_name": {"type": "string"},
        "description": {"type": "string"},
        "prerequisites": {"type": "array", "items": {"type": "string"}},
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chapter_id": {"type": "integer"},
                    "project_name": {"type": "string"},
                    "goal": {"type": "string"},
                    "builds_on": {
                        "type": "object",
                        "properties": {
                            "chapter_id": {
                                "type": "integer",
                                "description": "0 = builds on nothing",
                            },
                            "topic": {"type": "string"},
                        },
                        "required": ["chapter_id", "topic"],
                        "additionalProperties": False,
                    },
                    "learning_outcomes": {"type": "array",
                                          "items": {"type": "string"}},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "objectives": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "objective_id": {
                                    "type": "string",
                                    "description": "obj_CC_L, chapter "
                                                   "zero-padded",
                                },
                                "goal": {"type": "string"},
                                "user_description": {"type": "string"},
                                "labs": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "tools": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            },
                                        },
                                        "required": ["name", "tools"],
                                        "additionalProperties": False,
                                    },
                                },
                                "level": {"type": "string"},
                            },
                            "required": ["objective_id", "goal",
                                         "user_description", "labs", "level"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["chapter_id", "project_name", "goal",
                             "builds_on", "learning_outcomes", "topics",
                             "objectives"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["track_name", "description", "prerequisites", "chapters"],
    "additionalProperties": False,
}


def load_claims(disc_id: str) -> dict:
    path = AGENT_DIR / "out" / f"{disc_id}.proposed.json"
    if not path.exists():
        raise SystemExit(
            f"no proposed analysis at {path.relative_to(ROOT)} — run "
            f"`python3 agent/run.py {disc_id} --stage distill` first "
            f"(--no-catalog for a from-scratch design)"
        )
    return json.loads(path.read_text())


def claims_without_refs(claims: dict) -> str:
    """The role analysis as prompt input, backed_by stripped."""
    return json.dumps({
        "responsibilities": [r["text"] for r in claims["responsibilities"]],
        "ship": [{"title": g["title"], "context": g["context"],
                  "learn": g["learn"]} for g in claims["ship"]],
    }, indent=1)


def design_route(client, disc_id: str, name: str, description: str) -> dict:
    """Sub-stage 1: claims → ordered course route with chapter scopes."""
    claims = load_claims(disc_id)
    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "route",
            role=name,
            description=description,
            claims=claims_without_refs(claims),
            rules=(ROOT / "docs" / "curriculum-rules.md").read_text(),
        )}],
        schema=ROUTE_SCHEMA,
        max_tokens=24000,
    )
    data = json.loads(text_of(msg))

    out = DESIGN_DIR / disc_id / "route.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    n_ch = sum(len(c["chapters"]) for c in data["courses"])
    print(f"  route: {len(data['courses'])} courses, {n_ch} chapters "
          f"→ {out.relative_to(ROOT)}")
    return data


def design_outline(client, disc_id: str, route: dict, course: dict) -> Path:
    """Sub-stage 2: one route course → its full outline with lab stubs."""
    earlier = [c["course_name"] for c in route["courses"]
               if c["course_id"] != course["course_id"]]
    idx = next(i for i, c in enumerate(route["courses"])
               if c["course_id"] == course["course_id"])
    comes_after = (", ".join(earlier[:idx])
                   if idx else "the route's start (after the foundation "
                               "prerequisites)")

    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "outline",
            course_id=course["course_id"],
            course_name=course["course_name"],
            course_description=course["description"],
            comes_after=comes_after,
            chapters=json.dumps(course["chapters"], indent=1),
            rules=(ROOT / "docs" / "curriculum-rules.md").read_text(),
        )}],
        schema=OUTLINE_SCHEMA,
        max_tokens=32000,
    )
    data = json.loads(text_of(msg))
    for ch in data["chapters"]:
        if ch["builds_on"]["chapter_id"] == 0:
            ch["builds_on"] = None
    data["total_chapters"] = len(data["chapters"])

    out = DESIGN_DIR / disc_id / "courses" / f"{course['course_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")
    n_lessons = sum(len(ch["objectives"]) for ch in data["chapters"])
    print(f"  outline: {course['course_id']} — {n_lessons} lessons "
          f"→ {out.relative_to(ROOT)}")
    return out


def bind(client, disc_id: str) -> Path:
    """Sub-stage 3: fill backed_by from the staged design's lab catalog."""
    claims = load_claims(disc_id)
    catalog = build_design_catalog(DESIGN_DIR / disc_id)
    if not catalog:
        raise SystemExit("no staged outlines to bind against — run "
                         "--stage outlines first")
    catalog_lines = "\n".join(
        f"- `{ref}` — {name[:160]}" for ref, name in catalog.items()
    )

    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "bind",
            claims=json.dumps({"responsibilities": claims["responsibilities"],
                               "ship": [{"title": g["title"],
                                         "context": g["context"],
                                         "learn": g["learn"]}
                                        for g in claims["ship"]]}, indent=1),
            catalog=catalog_lines,
        )}],
        schema=ROLE_SCHEMA,
        max_tokens=24000,
    )
    data = json.loads(text_of(msg))
    data = {"discipline": disc_id, **data}

    out = DESIGN_DIR / disc_id / "designed.json"
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"  bound: {len(data['ship'])} ship groups → {out.relative_to(ROOT)}")

    errors = audit_design(disc_id)
    if errors:
        print(f"  AUDIT FAILED ({len(errors)} problems) — fix before promoting:")
        for e in errors:
            print(f"    {e}")
    else:
        print("  audit: staged route, outlines and bound claims pass the rules")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("discipline", help="discipline id to design")
    parser.add_argument("--stage", choices=["route", "outlines", "bind", "all"],
                        default="all")
    parser.add_argument("--name", help="role name (default: from "
                                       "disciplines/<id>.json)")
    parser.add_argument("--description", help="role description (default: "
                                              "from disciplines/<id>.json)")
    opts = parser.parse_args()

    name, description = opts.name, opts.description
    committed = ROOT / "disciplines" / f"{opts.discipline}.json"
    if committed.exists() and not (name and description):
        disc = json.loads(committed.read_text())
        name = name or disc["name"]
        description = description or disc["description"]
    if not (name and description):
        print(f"no disciplines/{opts.discipline}.json — pass --name and "
              f"--description for a new discipline", file=sys.stderr)
        return 1

    try:
        import anthropic
    except ImportError:
        print("pip install anthropic", file=sys.stderr)
        return 1

    client = anthropic.Anthropic()
    print(f"{opts.discipline} ({name})")

    route = None
    if opts.stage in ("route", "all"):
        route = design_route(client, opts.discipline, name, description)
    if opts.stage in ("outlines", "all"):
        if route is None:
            route_path = DESIGN_DIR / opts.discipline / "route.json"
            if not route_path.exists():
                print("no staged route — run --stage route first",
                      file=sys.stderr)
                return 1
            route = json.loads(route_path.read_text())
        for course in route["courses"]:
            design_outline(client, opts.discipline, route, course)
    if opts.stage in ("bind", "all"):
        bind(client, opts.discipline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
