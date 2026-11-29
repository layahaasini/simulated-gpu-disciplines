#!/usr/bin/env python3
"""Deterministic ship-bullet audit — no API calls, no network.

The rule it enforces is the backbone of the whole method: a discipline page
may not claim you'll learn something unless a named lab on the route makes
you actually do it. Concretely, every ship group's `backed_by[i]` must list
at least one lab reference for `learn[i]`, and every reference must resolve
to a real lab inside the discipline's route scope.

A lab reference looks like:  "<course-id> <chapter>.<lesson> lab <n>"

Usage:
  python3 agent/audit.py                 # audit all committed disciplines/*.json
  python3 agent/audit.py <discipline-id> # audit one
  python3 agent/audit.py --proposed      # audit agent/out/*.proposed.json instead

Exit code 1 if any claim is unbacked — same contract as a CI gate.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Reused foundation course referenced by the routes but defined outside this
# repository; ship bullets must be backed by discipline labs, never by it.
EXTERNAL_COURSES = {"python-essentials-for-agent-builders"}

REF_RE = re.compile(r"^([a-z0-9-]+) (\d+)\.(\d+) lab (\d+)$")
OBJ_RE = re.compile(r"^obj_(\d+)_(\d+)$")


def load_discipline(disc_id: str) -> dict:
    return json.loads((ROOT / "disciplines" / f"{disc_id}.json").read_text())


def build_lab_catalog(disc: dict) -> dict:
    """Map every lab reference on the discipline's route to its lab name.

    Route scope = for each course on the route, only the chapters the route
    takes (`chapter_ids`). A reference outside that scope is not a valid
    backing lab even if the lab exists somewhere in the course.
    """
    catalog = {}
    for entry in disc["learning_route"]:
        course = entry["course_id"]
        if course in EXTERNAL_COURSES:
            continue
        outline = json.loads(
            (ROOT / "curricula" / course / "outline.json").read_text()
        )
        wanted = set(entry["chapters"]["chapter_ids"])
        for chapter in outline["chapters"]:
            if chapter["chapter_id"] not in wanted:
                continue
            for obj in chapter["objectives"]:
                m = OBJ_RE.match(obj["objective_id"])
                ch_no, lesson_no = int(m.group(1)), int(m.group(2))
                for i, lab in enumerate(obj["labs"], start=1):
                    ref = f"{course} {ch_no}.{lesson_no} lab {i}"
                    catalog[ref] = lab["name"]
    return catalog


def audit_ship(disc: dict, ship: list) -> list:
    """Return a list of error strings; empty means every claim is backed."""
    catalog = build_lab_catalog(disc)
    errors = []
    for g, group in enumerate(ship, start=1):
        title = group.get("title", f"group {g}")
        learn, backed_by = group["learn"], group["backed_by"]
        if len(backed_by) != len(learn):
            errors.append(
                f"[{title}] {len(learn)} learn bullets but "
                f"{len(backed_by)} backed_by entries"
            )
            continue
        for bullet, refs in zip(learn, backed_by):
            short = bullet[:60]
            if not refs:
                errors.append(f"[{title}] unbacked claim: \"{short}…\"")
                continue
            for ref in refs:
                if not REF_RE.match(ref):
                    errors.append(f"[{title}] malformed reference: \"{ref}\"")
                elif ref not in catalog:
                    errors.append(
                        f"[{title}] not a lab on this route: \"{ref}\" "
                        f"(backing \"{short}…\")"
                    )
    return errors


def audit_proposed(disc: dict, proposed: dict) -> list:
    """Extra checks for an agent-proposed role analysis."""
    errors = audit_ship(disc, proposed["ship"])
    for r, resp in enumerate(proposed["responsibilities"], start=1):
        if not resp["evidence"]:
            errors.append(
                f"[responsibility {r}] no posting evidence: \"{resp['text'][:60]}…\""
            )
    return errors


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    proposed = "--proposed" in sys.argv

    all_ids = sorted(p.stem for p in (ROOT / "disciplines").glob("*.json"))
    ids = args or all_ids

    failed = False
    for disc_id in ids:
        disc = load_discipline(disc_id)
        if proposed:
            path = ROOT / "agent" / "out" / f"{disc_id}.proposed.json"
            if not path.exists():
                print(f"-- {disc_id}: no proposed analysis at {path}")
                continue
            errors = audit_proposed(disc, json.loads(path.read_text()))
        else:
            errors = audit_ship(disc, disc["ship"])

        n_claims = sum(len(g["learn"]) for g in disc["ship"])
        if errors:
            failed = True
            print(f"FAIL {disc_id}:")
            for e in errors:
                print(f"     {e}")
        else:
            kind = "proposed" if proposed else "committed"
            print(f"ok   {disc_id}: every {kind} claim backed by a lab on the route "
                  f"({n_claims} claims)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
