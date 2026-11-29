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

1. **research** — web search for 6–10 live postings for the role, on any
   vendor's GPU stack; the posting must describe hands-on data-center-GPU
   work. Records exact quoted responsibility phrases with the URL of each
   posting. Output normalized to `evidence/<discipline>.json`, including a
   `caveats` list when the evidence is thin or widened.
2. **distill** — given the evidence and the discipline's **lab catalog**
   (every lab on the route, keyed by its exact reference string), propose
   5–8 responsibilities (each citing posting phrases) and ship groups whose
   every learn bullet names its backing labs. The catalog is the agent's
   whole universe: a reference not copied from it will fail the audit.
3. **lessons** (`lessons.py`) — given one outline objective (its goal, the
   learner-facing description, the lab specs), write the lesson itself:
   a 500–900-word reading, a 5–8 question quiz, and one runnable lab
   scaffold per spec — student file, TODOs with signatures, one assertion
   per TODO. Output staged to `out/lessons/<course>/<ch>.<lesson>.json`.
4. **audit** — offline, two gates. *Ship claims:* every `backed_by`
   reference (`"<course> <chapter>.<lesson> lab <n>"`) must resolve against
   the route scope in `disciplines/<id>.json` plus the course outlines, and
   every responsibility needs posting evidence. *Lessons*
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
```

Model: Claude Opus with web search; a run writes one evidence file and one
proposed analysis per discipline, and one JSON per generated lesson. The
audit needs no key and runs anywhere. Generate lessons a few at a time and
read them — the audit catches rule violations, not bad teaching.

## Why the committed disciplines already pass

`audit.py` with no flags audits the four committed `disciplines/*.json` —
108 ship claims resolve to labs on their routes. That is the baseline the
agent's proposals are held to: the pipeline can regenerate the role analysis
from today's market and show, claim by claim, where the live evidence has
drifted from the committed curriculum.
