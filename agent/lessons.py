#!/usr/bin/env python3
"""Lesson generation stage: outline lesson specs → full lesson content.

The outlines define what each lesson is (one goal, a learner-facing
description, 1–3 lab specs). This stage writes the lesson itself — the
reading, the quiz, and runnable lab scaffolds — and, like every agent
stage, its output is staged and machine-checked, never trusted:

  generate   Claude turns one outline objective into
             agent/out/lessons/<course>/<chapter>.<lesson>.json
  audit      agent/audit.py --lessons enforces the checkable curriculum
             rules (quiz bounds, one lab per spec with the spec's tools,
             one assertion per TODO, counted-work assertions only,
             every TODO signature present in the student file)

Nothing is promoted into the published curriculum without passing the
audit and a human read.

Usage:
  python3 agent/lessons.py <course> <ch>.<lesson> [<ch>.<lesson> ...]
  python3 agent/lessons.py first-gpu-kernel 1.1 1.2

Needs:  pip install anthropic   and an API key in ANTHROPIC_API_KEY.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"

sys.path.insert(0, str(AGENT_DIR))
from audit import audit_lesson  # noqa: E402
from run import call, prompt, text_of  # noqa: E402

LESSON_SCHEMA = {
    "type": "object",
    "properties": {
        "reading": {"type": "string", "description": "Markdown, 900-1500 words"},
        "quiz": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "answer_index": {"type": "integer"},
                    "explanation": {"type": "string"},
                },
                "required": ["question", "options", "answer_index", "explanation"],
                "additionalProperties": False,
            },
        },
        "labs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string"},
                    "hardware": {"type": "string"},
                    "tools": {"type": "array", "items": {"type": "string"}},
                    "student_file": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "signature": {"type": "string"},
                                "task": {"type": "string"},
                                "assertion": {"type": "string"},
                            },
                            "required": ["signature", "task", "assertion"],
                            "additionalProperties": False,
                        },
                    },
                    "supplied_files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "purpose": {"type": "string"},
                            },
                            "required": ["path", "purpose"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["name", "kind", "hardware", "tools",
                             "student_file", "todos", "supplied_files"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reading", "quiz", "labs"],
    "additionalProperties": False,
}


def generate(client, course: str, ch_no: int, lesson_no: int) -> Path:
    outline = json.loads((ROOT / "curricula" / course / "outline.json").read_text())
    chapter = next(c for c in outline["chapters"] if c["chapter_id"] == ch_no)
    obj = next(o for o in chapter["objectives"]
               if o["objective_id"] == f"obj_{ch_no:02d}_{lesson_no}")

    builds_on = chapter.get("builds_on") or {}
    msg = call(
        client,
        [{"role": "user", "content": prompt(
            "lesson",
            course_name=outline["track_name"],
            chapter_id=ch_no,
            chapter_goal=chapter["goal"],
            topics=", ".join(chapter.get("topics", [])),
            builds_on=builds_on.get("topic", "nothing earlier in this course"),
            objective_id=obj["objective_id"],
            goal=obj["goal"],
            user_description=obj["user_description"],
            stubs=json.dumps(obj["labs"], indent=1),
            rules=(ROOT / "docs" / "curriculum-rules.md").read_text(),
        )}],
        schema=LESSON_SCHEMA,
        max_tokens=32000,
    )
    data = json.loads(text_of(msg))
    data = {"course": course, "chapter": ch_no, "lesson": lesson_no,
            "objective_id": obj["objective_id"], "goal": obj["goal"], **data}

    out = AGENT_DIR / "out" / "lessons" / course / f"{ch_no}.{lesson_no}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n")

    errors = audit_lesson(course, ch_no, lesson_no, data)
    ref = f"{course} {ch_no}.{lesson_no}"
    print(f"  {ref} → {out.relative_to(ROOT)}")
    if errors:
        print(f"  AUDIT FAILED ({len(errors)} problems) — fix before promoting:")
        for e in errors:
            print(f"    {e}")
    else:
        print("  audit: reading, quiz and lab scaffolds pass the rules")
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 1
    course, refs = sys.argv[1], sys.argv[2:]
    if not (ROOT / "curricula" / course / "outline.json").exists():
        print(f"no such course: {course}", file=sys.stderr)
        return 1

    try:
        import anthropic
    except ImportError:
        print("pip install anthropic", file=sys.stderr)
        return 1

    client = anthropic.Anthropic()
    for ref in refs:
        m = re.match(r"^(\d+)\.(\d+)$", ref)
        if not m:
            print(f"bad lesson ref (want <chapter>.<lesson>): {ref}", file=sys.stderr)
            return 1
        generate(client, course, int(m.group(1)), int(m.group(2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
