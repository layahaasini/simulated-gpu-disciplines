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
3. **audit** — offline. Parses every `backed_by` reference
   (`"<course> <chapter>.<lesson> lab <n>"`) and resolves it against the
   route scope in `disciplines/<id>.json` plus the course outlines. Also
   rejects responsibilities with no posting evidence. Exit 1 on any
   unbacked claim — the same contract as a CI gate.

## Running it

```
pip install anthropic
export ANTHROPIC_API_KEY=...        # or: ant auth login

python3 agent/run.py                         # all 4 disciplines, both stages
python3 agent/run.py gpu-kernel-engineer --stage research
python3 agent/audit.py --proposed            # re-audit proposed analyses
python3 agent/audit.py                       # audit the committed disciplines
```

Model: Claude Opus with web search; a run writes one evidence file and one
proposed analysis per discipline. The audit needs no key and runs anywhere.

## Why the committed disciplines already pass

`audit.py` with no flags audits the four committed `disciplines/*.json` —
108 ship claims resolve to labs on their routes. That is the baseline the
agent's proposals are held to: the pipeline can regenerate the role analysis
from today's market and show, claim by claim, where the live evidence has
drifted from the committed curriculum.
