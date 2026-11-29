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
  python3 agent/audit.py --design        # audit staged designs in agent/out/design/
  python3 agent/audit.py --survey        # audit market surveys in agent/out/survey/
  python3 agent/audit.py --lessons       # audit generated lessons in agent/out/lessons/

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
    return check_ship(ship, build_lab_catalog(disc))


def check_ship(ship: list, catalog: dict) -> list:
    """Check every ship group's claims against a lab catalog."""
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


# --- Design audit ---------------------------------------------------------
# The checkable half of the design stage (agent/design.py): a staged route,
# staged course outlines and bound claims under agent/out/design/<id>/.

DESIGN_DIR = ROOT / "agent" / "out" / "design"
LEVELS = {"basic", "advanced"}


def build_design_catalog(design_dir: Path) -> dict:
    """Map every lab in a staged design to its name, like build_lab_catalog."""
    catalog = {}
    for path in sorted((design_dir / "courses").glob("*.json")):
        outline = json.loads(path.read_text())
        for chapter in outline["chapters"]:
            for obj in chapter["objectives"]:
                m = OBJ_RE.match(obj["objective_id"])
                if not m:
                    continue
                ch_no, lesson_no = int(m.group(1)), int(m.group(2))
                for i, lab in enumerate(obj["labs"], start=1):
                    ref = f"{path.stem} {ch_no}.{lesson_no} lab {i}"
                    catalog[ref] = lab["name"]
    return catalog


def audit_design(disc_id: str) -> list:
    """Deterministic checks on one staged design; returns error strings."""
    design_dir = DESIGN_DIR / disc_id
    route_path = design_dir / "route.json"
    if not route_path.exists():
        return [f"no staged route at {route_path.relative_to(ROOT)}"]
    route = json.loads(route_path.read_text())
    errors = []

    outlines = {
        path.stem: json.loads(path.read_text())
        for path in sorted((design_dir / "courses").glob("*.json"))
    }
    for course in route["courses"]:
        if course["course_id"] not in outlines:
            errors.append(f"route course {course['course_id']} has no staged outline")

    for cid, outline in outlines.items():
        chapter_ids = [ch["chapter_id"] for ch in outline["chapters"]]
        if len(set(chapter_ids)) != len(chapter_ids):
            errors.append(f"{cid}: duplicate chapter_id")
        seen, has_basic = set(), {}
        for ch in outline["chapters"]:
            builds_on = ch.get("builds_on")
            if builds_on and builds_on["chapter_id"] not in chapter_ids:
                errors.append(
                    f"{cid} ch{ch['chapter_id']}: builds_on chapter "
                    f"{builds_on['chapter_id']}, which is not in the course"
                )
            for obj in ch["objectives"]:
                oid = obj["objective_id"]
                m = OBJ_RE.match(oid)
                if not m or int(m.group(1)) != ch["chapter_id"]:
                    errors.append(
                        f"{cid}: objective id {oid} does not match "
                        f"chapter {ch['chapter_id']} (want obj_CC_L)"
                    )
                if oid in seen:
                    errors.append(f"{cid}: duplicate objective {oid}")
                seen.add(oid)
                if not 1 <= len(obj["labs"]) <= 3:
                    errors.append(f"{cid} {oid}: {len(obj['labs'])} labs (must be 1-3)")
                for lab in obj["labs"]:
                    if not lab.get("tools"):
                        errors.append(f"{cid} {oid}: lab without tools")
                if obj.get("level") not in LEVELS:
                    errors.append(f"{cid} {oid}: level must be basic or advanced")
                else:
                    has_basic[ch["chapter_id"]] = (
                        has_basic.get(ch["chapter_id"], False)
                        or obj["level"] == "basic"
                    )
        for ch_no, ok in has_basic.items():
            if not ok:
                errors.append(f"{cid} ch{ch_no}: no basic lesson (rule 7)")

    cap = route["capstone"]
    cap_outline = outlines.get(cap["course_id"])
    if cap_outline is None:
        errors.append(f"capstone course {cap['course_id']} has no staged outline")
    elif cap["chapter"] not in {ch["chapter_id"] for ch in cap_outline["chapters"]}:
        errors.append(f"capstone chapter {cap['chapter']} not in {cap['course_id']}")

    bound_path = design_dir / "designed.json"
    if not bound_path.exists():
        errors.append("claims not bound to designed labs yet (no designed.json)")
        return errors
    bound = json.loads(bound_path.read_text())
    errors += check_ship(bound["ship"], build_design_catalog(design_dir))
    for r, resp in enumerate(bound.get("responsibilities", []), start=1):
        if not resp["evidence"]:
            errors.append(
                f"[responsibility {r}] no posting evidence: \"{resp['text'][:60]}…\""
            )
    return errors


def audit_all_designs(ids: list) -> int:
    """Audit staged designs under agent/out/design/."""
    if not ids:
        if DESIGN_DIR.exists():
            ids = sorted(p.name for p in DESIGN_DIR.iterdir() if p.is_dir())
        if not ids:
            print("no staged designs under agent/out/design/")
            return 0
    failed = False
    for disc_id in ids:
        errors = audit_design(disc_id)
        if errors:
            failed = True
            print(f"FAIL {disc_id}:")
            for e in errors:
                print(f"     {e}")
        else:
            n = len(build_design_catalog(DESIGN_DIR / disc_id))
            print(f"ok   {disc_id}: staged route, outlines and bound claims "
                  f"pass the rules ({n} designed labs)")
    return 1 if failed else 0


# --- Survey audit ---------------------------------------------------------
# The checkable half of the market survey (agent/survey.py): bounds and
# arithmetic on agent/out/survey/<discipline>.json. A survey is directional
# evidence for curriculum emphasis; this gate keeps its numbers honest, it
# cannot make the sampling itself unbiased (the caveats field is for that).

SURVEY_MIN_SAMPLE = 30


def audit_survey(data: dict) -> list:
    """Deterministic checks on one survey; returns error strings."""
    errors = []
    n = data["sample_size"]
    if n < SURVEY_MIN_SAMPLE:
        errors.append(f"sample_size {n} below the {SURVEY_MIN_SAMPLE}-posting floor")
    for group in ("tracked", "emergent"):
        for t in data.get(group, []):
            name = t["term"]
            if not 0 <= t["count"] <= n:
                errors.append(f"{name}: count {t['count']} outside 0..{n}")
            if t["count"] > 0 and not t["examples"]:
                errors.append(f"{name}: counted but no example postings")
            pct = t.get("percent")
            if pct is not None and abs(pct - 100 * t["count"] / max(n, 1)) > 0.06:
                errors.append(f"{name}: percent {pct} does not match "
                              f"{t['count']}/{n}")
    return errors


def audit_all_surveys() -> int:
    """Audit every survey under agent/out/survey/."""
    files = sorted((ROOT / "agent" / "out" / "survey").glob("*.json"))
    if not files:
        print("no surveys under agent/out/survey/")
        return 0
    failed = False
    for path in files:
        errors = audit_survey(json.loads(path.read_text()))
        if errors:
            failed = True
            print(f"FAIL {path.stem}:")
            for e in errors:
                print(f"     {e}")
        else:
            print(f"ok   {path.stem}: sample, bounds and arithmetic check out")
    return 1 if failed else 0


# --- Lesson content audit -------------------------------------------------
# The checkable half of docs/curriculum-rules.md, applied to generated
# lessons (agent/out/lessons/<course>/<ch>.<lesson>.json).

LAB_KINDS = {"python", "cpp", "terminal"}
HARDWARE_MARKS = {"simulator", "real-gpu"}
# Rule 10: on a simulator, proof is counted work — never wall-clock.
BANNED_TIMING = ("time.time(", "perf_counter", "timeit", "wall-clock",
                 "elapsed second", "faster than", "speedup")


def audit_lesson(course: str, ch_no: int, lesson_no: int, data: dict) -> list:
    """Deterministic checks on one generated lesson; returns error strings."""
    errors = []
    outline = json.loads(
        (ROOT / "curricula" / course / "outline.json").read_text()
    )
    chapter = next(
        (c for c in outline["chapters"] if c["chapter_id"] == ch_no), None
    )
    if chapter is None:
        return [f"chapter {ch_no} not in {course}"]
    obj = next(
        (o for o in chapter["objectives"]
         if o["objective_id"] == f"obj_{ch_no:02d}_{lesson_no}"), None
    )
    if obj is None:
        return [f"lesson {ch_no}.{lesson_no} not in {course} outline"]

    # Rule 3: a reading, a quiz of at most 10 questions, 1-3 labs.
    words = len(data["reading"].split())
    if words < 200:
        errors.append(f"reading too thin: {words} words")
    quiz = data["quiz"]
    if not 1 <= len(quiz) <= 10:
        errors.append(f"quiz has {len(quiz)} questions (must be 1-10)")
    for i, q in enumerate(quiz, start=1):
        if not 3 <= len(q["options"]) <= 5:
            errors.append(f"quiz q{i}: {len(q['options'])} options (must be 3-5)")
        elif not 0 <= q["answer_index"] < len(q["options"]):
            errors.append(f"quiz q{i}: answer_index out of range")

    # Labs: one per spec in the outline, same tools, valid kind and mark.
    stubs = obj["labs"]
    labs = data["labs"]
    if len(labs) != len(stubs):
        errors.append(f"{len(labs)} labs but outline specifies {len(stubs)}")
    for i, (lab, stub) in enumerate(zip(labs, stubs), start=1):
        if lab["kind"] not in LAB_KINDS:
            errors.append(f"lab {i}: unknown kind \"{lab['kind']}\"")
        if lab["hardware"] not in HARDWARE_MARKS:
            errors.append(f"lab {i}: unknown hardware mark \"{lab['hardware']}\"")
        if set(lab["tools"]) != set(stub.get("tools", [])):
            errors.append(f"lab {i}: tools differ from the outline spec")
        if not lab["todos"]:
            errors.append(f"lab {i}: no TODOs")
        content = lab["student_file"]["content"]
        for t, todo in enumerate(lab["todos"], start=1):
            # Rule 12: one assertion per TODO.
            if not todo["assertion"].strip():
                errors.append(f"lab {i} TODO {t}: empty assertion")
            if lab["hardware"] == "simulator":
                hit = next((b for b in BANNED_TIMING
                            if b in todo["assertion"].lower()), None)
                if hit:
                    errors.append(
                        f"lab {i} TODO {t}: asserts on timing (\"{hit}\") — "
                        f"simulator labs assert on counted work"
                    )
            if todo["signature"] not in content:
                errors.append(
                    f"lab {i} TODO {t}: signature not in student_file: "
                    f"\"{todo['signature'][:50]}\""
                )
    return errors


def audit_all_lessons() -> int:
    """Audit every generated lesson under agent/out/lessons/."""
    lesson_files = sorted((ROOT / "agent" / "out" / "lessons").glob("*/*.json"))
    if not lesson_files:
        print("no generated lessons under agent/out/lessons/")
        return 0
    failed = False
    for path in lesson_files:
        m = re.match(r"^(\d+)\.(\d+)\.json$", path.name)
        if not m:
            print(f"FAIL {path.name}: not named <chapter>.<lesson>.json")
            failed = True
            continue
        course = path.parent.name
        errors = audit_lesson(course, int(m.group(1)), int(m.group(2)),
                              json.loads(path.read_text()))
        ref = f"{course} {int(m.group(1))}.{int(m.group(2))}"
        if errors:
            failed = True
            print(f"FAIL {ref}:")
            for e in errors:
                print(f"     {e}")
        else:
            print(f"ok   {ref}: reading, quiz and lab scaffolds pass the rules")
    return 1 if failed else 0


def main() -> int:
    if "--lessons" in sys.argv:
        return audit_all_lessons()

    if "--survey" in sys.argv:
        return audit_all_surveys()

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--design" in sys.argv:
        return audit_all_designs(args)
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
