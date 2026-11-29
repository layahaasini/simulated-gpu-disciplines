# GPU Education Built From Live Job Postings, Sans GPU

Four job-shaped GPU engineering disciplines — **612 lessons, 815 hands-on labs** — whose labs run on a **simulated data-center GPU** (a cycle-level simulator: a program that imitates a GPU precisely enough to run real GPU code and count every instruction) instead of real silicon. Reverse-engineered from live job postings by an agent pipeline, and machine-checked at every stage.

**The one rule everything here obeys:** a discipline may not claim *"you'll learn X"* unless a named hands-on lab makes you actually do X. That rule is enforced by plain Python, offline, in under a minute:

```
git clone https://github.com/layahaasini/simulated-gpu-disciplines
cd simulated-gpu-disciplines
python3 tools/validate.py   # 4 disciplines and 29 course outlines agree
python3 agent/audit.py      # all 108 "you'll learn" claims resolve to labs
```

![The pipeline: live job postings feed research, distill, design and lessons stages, gated by a deterministic audit, an evidence verifier and a human review](docs/pipeline.svg)

GPU programming education has a bootstrapping problem: the hardware you need to learn on costs more per hour than most learners can spend. This project tests how far a cycle-level GPU simulator can carry a real curriculum — which lessons genuinely need silicon, and which only need the *behavior* of a GPU: kernels launched, instructions counted, memory moved, GPUs exchanging data.

## The four disciplines

Each discipline is reverse-engineered from what employers actually hire for (see [docs/methodology.md](docs/methodology.md)), then built as an ordered route of courses, chapters and lessons. One lesson teaches one goal: a reading, a quiz of at most 10 questions, and 1–3 hands-on labs.

| Discipline | Courses | Chapters | Lessons | Labs | Capstone |
|---|---|---|---|---|---|
| GPU Inference Engineering | 18 | 68 | 328 | 392 | `send-missing-blocks` — KV-cache transfer between prefill and decode ranks |
| GPU Kernel Engineering | 23 | 78 | 367 | 392 | `causal-gqa-backward` — backward pass of causal GQA attention |
| LLM Post-Training Engineering | 16 | 62 | 301 | 328 | `grpo-capstone` — GRPO post-training run |
| GPU Infrastructure Engineering | 15 | 36 | 178 | 152 | `root-cause` — triage a failing GPU node |

(Lesson counts include a reused 62-lesson Python foundation course; lab counts cover the 29 courses defined here. Every lesson is levelled **basic** or **advanced**: the basic lessons form a breadth-first short track through the whole discipline.)

> **On the stack:** writing real labs forces concrete choices, so the current
> drafts are written against one vendor's GPU software stack end to end —
> compilers, runtimes, profilers and all. Which simulator backs the labs (and
> with it, the final stack) is deliberately **not decided yet**: evaluating
> GPU simulators against these curricula is the next phase of this project,
> and the stack-specific surfaces are isolated enough to re-target.

## Repository layout

```
disciplines/   4 machine-readable discipline definitions: ordered course route,
               chapter scope, lesson-by-lesson walk order, basic track, capstone
curricula/     29 course outlines (chapters → lessons → lab stubs)
docs/          methodology, curriculum design rules, and the 4 discipline pages
agent/         the reverse-engineering agent: live postings → responsibilities
               → ship bullets, with a deterministic audit of every claim
tools/         validate.py — proves disciplines and curricula agree
```

Check consistency (route coverage, capstones, walk orders, lesson levels):

```
python3 tools/validate.py
```

## The agent

The reverse-engineering itself runs as an agent ([agent/](agent/)): a
`research` stage searches live job postings and records exact quoted
responsibility phrases with URLs, a `distill` stage turns that evidence
into responsibilities and ship bullets, a `design` stage drafts the
curriculum itself — the course route, every chapter, every lesson and lab
stub — from those claims, and a `lessons` stage drafts full lesson
content — reading, quiz, runnable lab scaffolds — from the outline specs.
A deterministic, offline `audit` enforces the curriculum rules on all of
it: no claim without a backing lab, no lab without assertions, no timing
assertions on a simulator. The agent proposes into a staging area; the
audit and a human review decide what's promoted.

```
python3 agent/audit.py        # no API key needed: verify all 108 ship claims
python3 agent/run.py          # with a key: regenerate evidence + proposals
```

## Status

- **Curricula** (this drop): discipline definitions, 29 course outlines, 612 lessons, 815 lab stubs — validated.
- **Coming next**: the simulated-GPU lab environment (simulator-based lab image, vLLM running on the simulated GPU, multi-GPU communication labs), lesson content, and the simulator-vs-real-GPU boundary study.

Part of GenBodha ([genbodha.ai](https://genbodha.ai)), built in public for SideQuest Sundays W26.
