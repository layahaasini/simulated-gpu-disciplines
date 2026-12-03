# gpu ed, sans gpu!

Complete curricula for four GPU engineering jobs — **inference, kernels, post-training, infrastructure** — whose hands-on labs run on a **simulated data-center GPU** instead of real silicon.

- **The problem:** the hardware you learn GPU engineering on costs more per hour than most learners can spend.
- **The bet:** most lessons don't need silicon — they need the *behavior* of a GPU: kernels launched, instructions counted, bytes moved, GPUs exchanging data. A simulator imitates a GPU closely enough to run real GPU code and count every one of those.
- **The method:** every discipline is reverse-engineered from live job postings, by an agent pipeline that is machine-checked at each stage.
- **The rule:** no *"you'll learn X"* claim unless a named lab makes you actually do X. Plain Python enforces it, offline, in under a minute:

```
git clone https://github.com/layahaasini/simulated-gpu-disciplines
cd simulated-gpu-disciplines
python3 tools/validate.py   # 4 disciplines and 29 course outlines agree
python3 agent/audit.py      # all 108 "you'll learn" claims resolve to labs
```

![The agent loop: input (live job postings and the curriculum rules) feeds the agent — a deterministic Python harness exchanging prompts and structured JSON with an LLM — which stages output for a human review that reads only the flags; flagged findings loop back into the agent, and a weekly drift cron re-pulls the market](docs/agent-loop.svg)

Part of GenBodha ([genbodha.ai](https://genbodha.ai)), a genAI engineering course platform whose lessons are reverse-engineered from actively hiring job postings. Built in public for SideQuest Sundays W26: the goal is four hardware-level disciplines — labs on simulated GPUs included — ready to use by Dec 20.

## The four disciplines

| Discipline | Courses | Chapters | Lessons | Labs | Capstone |
|---|---|---|---|---|---|
| GPU Inference Engineering | 18 | 68 | 328 | 392 | `send-missing-blocks` — KV-cache transfer between prefill and decode ranks |
| GPU Kernel Engineering | 23 | 78 | 367 | 392 | `causal-gqa-backward` — backward pass of causal GQA attention |
| LLM Post-Training Engineering | 16 | 62 | 301 | 328 | `grpo-capstone` — GRPO post-training run |
| GPU Infrastructure Engineering | 15 | 36 | 178 | 152 | `root-cause` — triage a failing GPU node |

(Lesson counts include a reused 62-lesson Python foundation course. Every lesson is levelled basic or advanced; the basic lessons form a breadth-first short track through the discipline.)

```
disciplines/   4 machine-readable discipline definitions
curricula/     29 course outlines (chapters → lessons → lab stubs)
docs/          methodology, curriculum rules, the simulator report
agent/         the pipeline, its gates, review panel and survey
bakeoff/       the simulator bake-off receipts, one folder per candidate
tools/         validate.py — proves disciplines and curricula agree
```

## Week 1 — the pipeline and its gates

The reverse-engineering derivation, run by an agent instead of by hand. Judgment runs on the model; enforcement stays deterministic; a human promotes.

- Stages ([agent/](agent/)): `research` (live postings, exact quotes with URLs) → `distill` (evidence → claims) → `design` (route, outlines, lab stubs) → `lessons` (reading, quiz, lab scaffolds). One tool (web search); the agent writes only to a staging area.
- The gates that distrust it: `verify` re-fetches every cited page and confirms every quote (a blocked page is unverifiable, never passed); `audit` machine-checks every stage's rules offline, exit 1; `review` re-solves each quiz blind (no answer key) and runs a two-reviewer panel, calibrated with seeded defects.
- Ran live: 24 postings researched from employers' own pages; an 88-posting market survey (Triton in 54.5% of GPU-kernel postings; emerging gaps surfaced).
- A weekly drift workflow re-derives the analyses from the day's market and audits them against the committed routes — a red run means the industry moved, and names the claims that moved.

## Week 2 — choosing the simulator

The curricula were drafted against one vendor's stack; which simulator backs the labs was deliberately left open until it could be decided with receipts.

- **Bake-off** ([bakeoff/](bakeoff/)): seven candidates, the same small sample program on each, verbatim logs kept — gem5's Vega model, MGPUSim, the Triton interpreter, HIP-CPU, the numba CUDA simulator, PyTorch-CPU op counting, and rocjitsu.
- **The pick: rocjitsu** ([docs/simulators.md](docs/simulators.md)) — a functional simulator of an AMD Instinct MI350X, and the only candidate that presents as a complete GPU: `rocminfo`, PyTorch device properties, HIP binaries and instruction-mix counting all agree about one device.
- **Honest cons, flagged:** the multi-GPU lab track isn't enabled end-to-end yet (next up); no timing truth — performance lessons assert counted work and say so; pod-hosted, so the CPU-tier fragments from the bake-off stay on as the cheap CI check layer.
- **Triage of all 815 labs:** none requires real silicon; 24 performance-flavored lessons flagged as simulator-degraded-but-honest; 7 labs need GPU-library stubs.
- **Next:** a live lesson's lab running green on rocjitsu end to end; enable the multi-GPU lab track; wire the CPU tier into CI.
