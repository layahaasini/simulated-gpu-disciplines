#!/usr/bin/env python3
"""Validate the discipline definitions against the course curricula.

Checks that every discipline's learning route, capstone, milestone, walk
order and basic track resolve against the course outlines in curricula/,
and that the outlines themselves are well-formed (1-3 labs per lesson, a
level on every lesson, valid builds_on chains).

Usage: python3 tools/validate.py            # exit 0 = everything consistent
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Reused foundation course: every route starts with an existing Python
# course that is a prerequisite, not part of this curriculum set. Its
# outline is not in curricula/; the routes may take chapters 1-13 of it.
REUSED = {"python-essentials-for-agent-builders": set(range(1, 14))}

errors = []


def err(msg: str) -> None:
    errors.append(msg)


def load_outlines() -> dict:
    outlines = {}
    for d in sorted((ROOT / "curricula").iterdir()):
        f = d / "outline.json"
        if d.is_dir() and f.exists():
            outlines[d.name] = json.loads(f.read_text())
    return outlines


def outline_lessons(outline: dict) -> dict:
    """Map chapter_id -> {lesson_number: objective} for one course."""
    by_chapter = {}
    for ch in outline["chapters"]:
        lessons = {}
        for ob in ch["objectives"]:
            # objective_id is obj_CC_L (chapter zero-padded, lesson not)
            lesson_no = int(ob["objective_id"].rsplit("_", 1)[1])
            lessons[lesson_no] = ob
        by_chapter[ch["chapter_id"]] = lessons
    return by_chapter


def check_outline(course: str, outline: dict) -> None:
    seen_ids = set()
    chapter_ids = [ch["chapter_id"] for ch in outline["chapters"]]
    if len(set(chapter_ids)) != len(chapter_ids):
        err(f"{course}: duplicate chapter_id")
    for ch in outline["chapters"]:
        builds_on = ch.get("builds_on")
        if builds_on is not None and builds_on["chapter_id"] not in chapter_ids:
            err(f"{course} ch{ch['chapter_id']}: builds_on {builds_on['chapter_id']} not a chapter")
        for ob in ch["objectives"]:
            oid = ob["objective_id"]
            if oid in seen_ids:
                err(f"{course}: duplicate objective {oid}")
            seen_ids.add(oid)
            labs = ob.get("labs", [])
            if not 1 <= len(labs) <= 3:
                err(f"{course} {oid}: {len(labs)} labs (expected 1-3)")
            if "level" not in ob and "level_by_route" not in ob:
                err(f"{course} {oid}: no level")


def resolve(ref: str, outlines: dict) -> bool:
    """Resolve a lesson id of the form '<course> <chapter>.<lesson>'."""
    course, _, cl = ref.rpartition(" ")
    ch_s, _, l_s = cl.partition(".")
    try:
        ch, lesson = int(ch_s), int(l_s)
    except ValueError:
        return False
    if course in REUSED:
        return ch in REUSED[course]
    if course not in outlines:
        return False
    return lesson in outline_lessons(outlines[course]).get(ch, {})


def check_discipline(sku: dict, outlines: dict) -> dict:
    sid = sku["id"]
    total_chapters = 0
    scope = {}  # course_id -> set of chapter ids on this route
    for entry in sku["learning_route"]:
        cid = entry["course_id"]
        ch_ids = set(entry["chapters"]["chapter_ids"])
        scope[cid] = ch_ids
        if entry["chapter_count"] != len(ch_ids):
            err(f"{sid} {cid}: chapter_count {entry['chapter_count']} != {len(ch_ids)}")
        total_chapters += len(ch_ids)
        if cid in REUSED:
            if not ch_ids <= REUSED[cid]:
                err(f"{sid} {cid}: chapters outside the reused course")
            continue
        if cid not in outlines:
            err(f"{sid}: route course {cid} has no outline")
            continue
        have = {ch["chapter_id"] for ch in outlines[cid]["chapters"]}
        if not ch_ids <= have:
            err(f"{sid} {cid}: route chapters {sorted(ch_ids - have)} not in outline")
    if sku["total_courses"] != len(sku["learning_route"]):
        err(f"{sid}: total_courses mismatch")
    if sku["total_chapters"] != total_chapters:
        err(f"{sid}: total_chapters {sku['total_chapters']} != {total_chapters}")

    # capstone: the route's final graded lab must exist
    cap = sku["capstone"]
    cap_course = cap["course_id"]
    if cap_course in outlines:
        obs = outline_lessons(outlines[cap_course]).get(cap["chapter"], {})
        ob = obs.get(cap["lesson"])
        if ob is None:
            err(f"{sid}: capstone lesson {cap_course} {cap['chapter']}.{cap['lesson']} missing")
        elif len(ob.get("labs", [])) < cap["lab"]:
            err(f"{sid}: capstone lab {cap['lab']} missing")
    else:
        err(f"{sid}: capstone course {cap_course} has no outline")

    if not resolve(sku["milestone"]["lesson"], outlines):
        err(f"{sid}: milestone {sku['milestone']['lesson']} does not resolve")

    # walk_order: the learner path must cover the route scope exactly once
    walk = sku["walk_order"]
    if len(set(walk)) != len(walk):
        err(f"{sid}: duplicate lessons in walk_order")
    ported_expected = set()
    for cid, ch_ids in scope.items():
        if cid in REUSED or cid not in outlines:
            continue
        by_ch = outline_lessons(outlines[cid])
        for ch in ch_ids:
            for lesson_no in by_ch.get(ch, {}):
                ported_expected.add(f"{cid} {ch}.{lesson_no}")
    ported_walk = {w for w in walk if w.rpartition(" ")[0] not in REUSED}
    if ported_walk != ported_expected:
        missing = sorted(ported_expected - ported_walk)[:3]
        extra = sorted(ported_walk - ported_expected)[:3]
        err(f"{sid}: walk_order != route scope (missing {missing}, extra {extra})")

    basic = sku["basic_track"]
    if basic["lesson_count"] != len(basic["lessons"]):
        err(f"{sid}: basic_track lesson_count mismatch")
    walk_set = set(walk)
    for ref in basic["lessons"]:
        if ref not in walk_set:
            err(f"{sid}: basic lesson {ref} not on the walk")

    n_labs = sum(
        len(ob.get("labs", []))
        for cid, ch_ids in scope.items() if cid in outlines
        for ch, obs in outline_lessons(outlines[cid]).items() if ch in ch_ids
        for ob in obs.values()
    )
    return {"id": sid, "name": sku["name"], "courses": len(scope),
            "chapters": total_chapters, "lessons": len(walk),
            "basic": basic["lesson_count"], "labs": n_labs,
            "capstone": f"{cap_course} {cap['chapter']}.{cap['lesson']} ({cap['lab_slug']})"}


def main() -> int:
    outlines = load_outlines()
    for course, outline in outlines.items():
        check_outline(course, outline)

    rows = []
    for f in sorted((ROOT / "disciplines").glob("*.json")):
        rows.append(check_discipline(json.loads(f.read_text()), outlines))

    print(f"{len(outlines)} course outlines, {len(rows)} disciplines\n")
    for r in rows:
        print(f"{r['name']}")
        print(f"  {r['courses']} courses · {r['chapters']} chapters · "
              f"{r['lessons']} lessons ({r['basic']} basic) · {r['labs']} labs")
        print(f"  capstone: {r['capstone']}")
    print()
    if errors:
        print(f"FAIL — {len(errors)} problem(s):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("PASS — disciplines and curricula are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
