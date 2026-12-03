# The reverse-engineering agent

The derivation chain described in [docs/methodology.md](../docs/methodology.md),
run by an agent instead of by hand. The division of labor is deliberate:

- **Judgment runs on the model.** Finding live postings, quoting the
  responsibility phrases, distilling responsibilities, proposing ship
  bullets — the analyst work.
- **Enforcement stays deterministic.** `audit.py` is plain Python with no
  API calls: it either resolves every claimed backing lab on the route, or
  it fails. The agent's output is machine-checked, never trusted.
- **A human promotes.** The agent writes to `evidence/` and `out/` only.
  Nothing lands in `disciplines/` or `docs/` without review.

## Stages

```
                 ┌─ agent (Claude API) ─────────────────┐  ┌─ deterministic ─┐
 live job        │                                      │  │                 │
 postings ──────▶│ research ──▶ evidence/<id>.json      │  │                 │
                 │               quoted phrases + URLs  │  │                 │
                 │                      │               │  │                 │
 route's lab ───▶│ distill  ──▶ out/<id>.proposed.json ─┼─▶│ audit.py        │
 catalog         │               responsibilities +     │  │ every claim ──▶ │ human
                 │               ship bullets           │  │ backed by a     │ review
                 └──────────────────────────────────────┘  │ lab on route?   │
                                                           └─────────────────┘
```

(The `design` and `lessons` stages follow the same pattern as the figure:
agent output staged under `out/`, audited immediately, promoted only by a
human.)

Beside the pipeline sits one breadth tool: `survey.py` skims 60+ postings
per role and tallies what share mention each tool the curriculum teaches —
plus recurring terms it doesn't, so gaps surface. The model counts; the
percentages are computed deterministically and `--survey` re-checks bounds
and arithmetic offline. Depth for claims, breadth for stats: a survey
justifies curriculum emphasis, it never backs a ship claim.

1. **research** — web search for 6–10 live postings for the role, on any
   vendor's GPU stack; the posting must describe hands-on data-center-GPU
   work. Records exact quoted responsibility phrases with the URL of each
   posting. Output normalized to `evidence/<discipline>.json`, including a
   `caveats` list when the evidence is thin or widened. The audit can only
   prove this file is internally consistent; `verify.py` closes the
   ground-truth gap — it re-fetches every recorded URL and checks that
   every quoted phrase actually appears on the page (a blocked page is
   reported as unverifiable, never silently passed).
2. **distill** — given the evidence and the discipline's **lab catalog**
   (every lab on the route, keyed by its exact reference string), propose
   5–8 responsibilities (each citing posting phrases) and ship groups whose
   every learn bullet names its backing labs. The catalog is the agent's
   whole universe: a reference not copied from it will fail the audit.
3. **design** (`design.py`) — the from-scratch path: given claims
   distilled with `--no-catalog` (before any curriculum exists), design
   the curriculum itself in three sub-stages — `route` (an ordered course
   route with chapter scopes and the capstone), `outlines` (every lesson
   and lab stub of each designed course), `bind` (fill every claim's
   `backed_by` from the designed labs). Everything staged to
   `out/design/<discipline>/`, audited immediately.
4. **lessons** (`lessons.py`) — given one outline objective (its goal, the
   learner-facing description, the lab specs), write the lesson itself:
   a 500–900-word reading, a 5–8 question quiz, and one runnable lab
   scaffold per spec — student file, TODOs with signatures, one assertion
   per TODO. Output staged to `out/lessons/<course>/<ch>.<lesson>.json`.
5. **audit** — offline, three gates. *Ship claims:* every `backed_by`
   reference (`"<course> <chapter>.<lesson> lab <n>"`) must resolve against
   the route scope in `disciplines/<id>.json` plus the course outlines, and
   every responsibility needs posting evidence. *Designs* (`--design`):
   staged routes and outlines follow the structural rules — `obj_CC_L`
   ids matching their chapters, 1–3 labs per lesson with tools, a basic
   lesson in every chapter, resolvable `builds_on` chains, a real capstone
   chapter — and every bound claim resolves to a designed lab. *Lessons*
   (`--lessons`): quiz within 1–10 questions with one valid answer each,
   exactly one lab per outline spec carrying the spec's tools, a valid
   kind and hardware mark, 1+ TODOs each with exactly one assertion, no
   timing assertions on simulator labs (proof is counted work), and every
   TODO signature present in the student file. Exit 1 on any violation —
   the same contract as a CI gate.

## Running it

```
pip install anthropic
export ANTHROPIC_API_KEY=...        # or: ant auth login

python3 agent/run.py                         # all 4 disciplines, both stages
python3 agent/run.py gpu-kernel-engineer --stage research
python3 agent/lessons.py first-gpu-kernel 1.1 1.2   # generate two lessons
python3 agent/audit.py --proposed            # re-audit proposed analyses
python3 agent/audit.py --lessons             # re-audit generated lessons
python3 agent/audit.py                       # audit the committed disciplines
python3 agent/verify.py                      # re-fetch every cited posting and
                                             # confirm the quotes (network, no key)
python3 agent/survey.py gpu-kernel-engineer  # breadth: % of postings per tool

# the from-scratch path: claims first, then design the curriculum itself
python3 agent/run.py gpu-kernel-engineer --stage distill --no-catalog
python3 agent/design.py gpu-kernel-engineer  # route → outlines → bind, audited
python3 agent/audit.py --design              # re-audit staged designs
```

Model: Claude Opus with web search; a run writes one evidence file and one
proposed analysis per discipline, and one JSON per generated lesson. The
audit needs no key and runs anywhere. Generate lessons a few at a time and
read them — the audit catches rule violations, not bad teaching.

## Trust: narrowing the human gate

Rules catch what rules can check; everything else used to need a human
reading every artifact. The review stage (`review.py`) narrows that gate
with two independent mechanisms per staged lesson:

- **Blind re-solve** — a second pass takes the quiz without the answer
  key; any disagreement with the key flags the question. Independent
  re-derivation, the double-entry bookkeeping of quizzes.
- **A two-reviewer panel** — a principal systems engineer briefed only on
  correctness (recompute every number, check every lab contract) and a
  principal GenAI education engineer briefed only on teaching quality.
  Both return structured findings with severities, never prose.

A lesson with no blockers and a clean solve is marked `promote`; anything
else is `flag`, and a human looks at exactly the flagged points. The
human's job shifts from reading everything to owning the promotion
policy, spot-checking a sample of promoted lessons, and **calibrating the
reviewers with seeded defects**: a planted wrong answer key must be
caught, or the reviewer doesn't count.

```
python3 agent/review.py first-gpu-kernel 1.1 1.2   # review two lessons
python3 agent/review.py --staged                   # review everything staged
```

Keeping the curriculum current is scheduled, not remembered: the
`market-drift` workflow (.github/workflows/drift.yml) re-derives every
role analysis from the live market weekly, verifies the fresh evidence,
and audits the new claims against the committed routes — a red run means
the industry moved, and names the claims it moved away from.

## Why the committed disciplines already pass

`audit.py` with no flags audits the four committed `disciplines/*.json` —
108 ship claims resolve to labs on their routes. That is the baseline the
agent's proposals are held to: the pipeline can regenerate the role analysis
from today's market and show, claim by claim, where the live evidence has
drifted from the committed curriculum.

The committed curricula were derived by hand with this same method; the
design stage makes the derivation itself re-runnable. A from-scratch run
(`--no-catalog`, then `design.py`) produces a complete staged curriculum
for the same role, so the designed skeleton can be compared against the
committed one course by course — same claims, same rules, same audit.
