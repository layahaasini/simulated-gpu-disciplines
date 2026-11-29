# How a discipline is reverse-engineered

The curricula in this repository are not organized around textbook topics. Each discipline starts from a **job** — a role companies are actively hiring for on the GPU stack — and works backwards to the lessons.

## 1. Role → responsibilities

Pick a role with real hiring demand (GPU inference engineer, GPU kernel engineer, LLM post-training engineer, GPU infrastructure engineer). From postings and from what the role does day to day, distill 5–8 **responsibilities** — the things the person is paid to do, phrased as work, not knowledge: *"Run LLMs with vLLM on an GPU"*, *"Compute serving metrics and compare two engine runs by counted work"*, *"Trace GPU work in one generation step"*.

## 2. Responsibilities → "what you'll ship"

Each responsibility is broken into three concrete, demonstrable outcomes ("learn bullets"). The test for a bullet is that it must be **backed by named labs** — if no lab makes a learner actually do it, it does not go on the discipline page. This is enforced at build time: a ship bullet whose backing lab is not on the discipline's route is an error.

## 3. Outcomes → route

The route is designed backwards from a **capstone**: one final lab per discipline with no scaffolding, hidden tests, and a human-graded report and oral. Everything between lesson 1 and the capstone exists to make the capstone reachable by a college freshman who may never have programmed.

Working constraints:

- **Shortest possible path.** A lesson that no responsibility needs is cut (kept in a backlog, not in the courses).
- **One goal per lesson, with an observable result.** A lesson is a reading, a quiz of at most 10 questions, and 1–3 labs.
- **Courses are shared across disciplines.** A discipline is an ordered list of courses, taking a listed subset of each course's chapters. A chapter holds only lessons that *every* discipline taking it needs.
- **Prerequisites are explicit.** Every lesson line declares what it needs; chapter `builds_on` links and course prerequisites are derived from those needs, and checked.

## 4. The hardware decision, per lesson

Every lab is marked `simulator` (runs on the simulated data-center GPU) or `real-gpu` (genuinely needs silicon: real timing, throughput, or hardware counters). The design bias is simulator-first — a lab proves correctness by **counted work** (kernels launched, instructions executed, bytes moved) rather than wall-clock speed, because a simulator's clock is not evidence. Every lab currently on the four routes runs on the simulator; lessons that would require real-GPU measurement are in the backlog with that mark.

## 5. Levels: a breadth-first basic track

Every lesson on a route is **basic** or **advanced**. The basic lessons, taken in route order, form a short end-to-end pass through the entire discipline: every chapter contributes at least one basic lesson, so a learner sees the whole shape of the job before going deep. The same lesson can be basic on one route and advanced on another.

## 6. Review and verification

The plan went through multiple review rounds (panel reviews against the design rules, persona walk-throughs as a first-time learner) before being frozen into the JSON here. The machine-checkable part is enforced by [`tools/validate.py`](../tools/validate.py): route scopes resolve, walk orders cover their scope exactly once, capstones and milestones exist, every lesson is levelled, every lesson has 1–3 labs.

## 7. The derivation, run by an agent

Steps 1–2 — gathering posting evidence and distilling it into responsibilities and ship bullets — also run as an agent pipeline in [`agent/`](../agent/): web research with exact quoted phrases and URLs, then distillation grounded in the route's lab catalog. The split is deliberate: judgment runs on the model, enforcement stays deterministic — [`agent/audit.py`](../agent/audit.py) resolves every claimed backing lab against the route, offline, and fails on any unbacked claim. The agent proposes into a staging area; nothing is promoted into `disciplines/` or these pages without passing the audit and a human review.

## The file formats

**`disciplines/<id>.json`** — one per discipline:

| Field | Meaning |
|---|---|
| `responsibilities`, `ship` | the role analysis (steps 1–2 above) |
| `learning_route` | ordered courses, each with its `chapter_ids` subset |
| `walk_order` | the full learner path, lesson by lesson (`"<course> <chapter>.<lesson>"`) |
| `basic_track` | the breadth-first short track: lesson ids + summary |
| `capstone`, `milestone` | the final graded lab; the first big hands-on moment |
| `platform`, `hardware` | `amd`; simulated data-center GPU |

**`curricula/<course>/outline.json`** — one per course: `chapters[]`, each with `goal`, `builds_on`, `learning_outcomes`, `topics`, and `objectives[]` (one per lesson: `objective_id` `obj_CC_L`, the `goal` it teaches, a `level` or per-route `level_by_route`, and 1–3 lab stubs with the tools each uses).

Every route also begins with a reused, pre-existing 62-lesson Python foundation course (`python-essentials-for-agent-builders`), referenced by id but not re-planned here.
