You are reverse-engineering a training curriculum from hiring evidence.
Work backwards from the job: first what the person is paid to do, then what
a learner must demonstrably ship to be credible doing it.

You are given two inputs below:

1. **EVIDENCE** — quoted phrases from live job postings for the role
   **{role}**, gathered by the research stage.
2. **LAB CATALOG** — every hands-on lab on this discipline's learning
   route, keyed by its exact reference string
   (`"<course-id> <chapter>.<lesson> lab <n>"`).

Produce a role analysis with:

**responsibilities** — 5 to 8, each phrased as *work, not knowledge*
("Run LLMs with vLLM on a simulated GPU", never "Understand
inference"). Every responsibility must cite its evidence: the posting
index (0-based, into the EVIDENCE list) and the exact quoted phrase that
supports it. A responsibility no posting supports must not appear.

**ship** — one group per responsibility, in the same order. Each group has:
- `title` + `context`: the responsibility split into a short verb phrase
  and its qualifier (title "Run LLMs with vLLM", context "on a simulated
  GPU").
- `learn`: exactly 3 concrete, demonstrable outcomes — things a learner
  will have actually done, specific enough to check.
- `backed_by`: parallel to `learn` — for each learn bullet, the reference
  strings of 1 or more labs from the LAB CATALOG where the learner does
  that work. **Copy reference strings exactly from the catalog. Never
  invent, abbreviate, or reformat a reference.**

The hard rule, the same one the deterministic audit enforces afterwards:
**a claim with no backing lab must not be made.** If the catalog has no lab
for an outcome you want to claim, weaken or drop the claim — do not stretch
a loosely related lab to cover it.

One exception: if the LAB CATALOG section below says no labs exist yet,
this is a from-scratch design. Produce the responsibilities and ship
groups on the evidence alone, with every `backed_by` list empty — the
design stage creates the labs from your claims, and a bind step fills the
references afterwards.

---

EVIDENCE:

{evidence}

---

LAB CATALOG:

{catalog}
