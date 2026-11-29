# GPU Courses Built From Live Job Postings, Sans GPU

Complete curricula for four GPU engineering jobs — **inference, kernels, post-training, infrastructure** — whose hands-on labs run on a **simulated data-center GPU** instead of real silicon.

- **The problem:** the hardware you learn GPU engineering on costs more per hour than most learners can spend.
- **The bet:** most lessons don't need silicon — they need the *behavior* of a GPU: kernels launched, instructions counted, bytes moved, GPUs exchanging data. A cycle-level simulator imitates a GPU closely enough to run real GPU code and count every one of those.
- **The method:** every discipline is reverse-engineered from live job postings, by an agent pipeline that is machine-checked at each stage.
- **The rule:** no *"you'll learn X"* claim unless a named lab makes you actually do X. Plain Python enforces it, offline, in under a minute:

```
git clone https://github.com/layahaasini/simulated-gpu-disciplines
cd simulated-gpu-disciplines
python3 tools/validate.py   # 4 disciplines and 29 course outlines agree
python3 agent/audit.py      # all 108 "you'll learn" claims resolve to labs
```

![The pipeline: live job postings feed research, distill, design and lessons stages, gated by a deterministic audit, an evidence verifier and a human review](docs/pipeline.svg)

## The four disciplines

| Discipline | Courses | Chapters | Lessons | Labs | Capstone |
|---|---|---|---|---|---|
| GPU Inference Engineering | 18 | 68 | 328 | 392 | `send-missing-blocks` — KV-cache transfer between prefill and decode ranks |
| GPU Kernel Engineering | 23 | 78 | 367 | 392 | `causal-gqa-backward` — backward pass of causal GQA attention |
| LLM Post-Training Engineering | 16 | 62 | 301 | 328 | `grpo-capstone` — GRPO post-training run |
| GPU Infrastructure Engineering | 15 | 36 | 178 | 152 | `root-cause` — triage a failing GPU node |

(Lesson counts include a reused 62-lesson Python foundation course. Every lesson is levelled basic or advanced; the basic lessons form a breadth-first short track through the discipline.)

> **On the stack:** the current drafts are written against one vendor's GPU
> software stack end to end, because writing real labs forces concrete
> choices. Which simulator backs the labs — and with it, the final stack —
> is deliberately **not decided yet**: evaluating GPU simulators against
> these curricula is the next phase, and the stack-specific surfaces are
> isolated enough to re-target.

## The agent

Five stages ([agent/](agent/)). The agent proposes into a staging area; the audit and a human review decide what's promoted.

- `research` — finds live postings, records exact quotes with URLs
- `distill` — turns evidence into the claims a learner must ship
- `design` — drafts the course route, outlines and lab stubs from the claims
- `lessons` — writes lesson content: reading, quiz, runnable lab scaffolds
- `audit` + `verify` — deterministic gates: every claim must resolve to a lab, and every quote is re-fetched from its cited page

```
disciplines/   4 machine-readable discipline definitions
curricula/     29 course outlines (chapters → lessons → lab stubs)
docs/          methodology, curriculum rules, the 4 discipline pages
agent/         the pipeline above, plus its audit and verifier
tools/         validate.py — proves disciplines and curricula agree
```

- **Status:** curricula shipped and validated — 612 lessons, 815 lab stubs.
- **Next:** pick the simulator (candidates evaluated against these curricula), generate lesson content, map the simulator-vs-real-GPU boundary.

Part of GenBodha ([genbodha.ai](https://genbodha.ai)), built in public for SideQuest Sundays W26.
