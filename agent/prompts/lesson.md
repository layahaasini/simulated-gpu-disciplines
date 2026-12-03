You are writing one complete lesson for a job-shaped GPU curriculum. The
lesson teaches exactly **one goal**, with an observable result, to a college
freshman who may never have programmed before starting this track. Plain
language; concrete before abstract; no filler.

Where this lesson sits:

- Course: **{course_name}**
- Chapter {chapter_id} goal: {chapter_goal}
- Chapter topics: {topics}
- Builds on: {builds_on}

The lesson (objective `{objective_id}`):

**GOAL: {goal}**

What the plan says the learner will do:

{user_description}

LAB SPECS — write exactly one lab per spec, in this order. Each lab's
`tools` list must repeat its spec's tools exactly:

{stubs}

THE CURRICULUM RULES (a deterministic audit enforces the checkable ones):

{rules}

Produce:

- **reading** — 900–1,500 words of markdown that teach the one goal, at
  the depth of a production lesson. Open with something the learner can
  picture, then an **Introduction** that says why the goal matters and
  restates what they will be able to do by the end (the learner-facing
  description above, nearly verbatim — it is the lesson's exit criterion),
  a short **Key terminology** list defining each term of art the lesson
  uses in one plain sentence, then the mechanism itself, concrete before
  abstract, ending with what the labs will make them do. If the chapter
  builds on an earlier one, say so in one line near the top. Labs run on a
  **simulated data-center GPU**: proof is counted work — kernels launched,
  instructions executed, bytes moved — never wall-clock speed, and the
  reading must never promise timing results.
- **quiz** — 8 to 10 questions that test the goal, not trivia: at least
  one that computes a number, at least one that applies the idea to a case
  the reading did not show. Each has 4 options, exactly one correct
  (`answer_index`, 0-based), and a one-sentence `explanation` of why the
  right answer is right.
- **labs** — one per spec. Each declares its `kind` (`python`, `cpp` or
  `terminal`), its `hardware` mark (`simulator` unless the spec genuinely
  needs real silicon), its `tools` (copied from the spec), a `student_file`
  scaffold the learner edits, 1–5 `todos` — each with the exact `signature`
  the learner implements, a `task` saying what to do, and **one** `assertion`
  that checks it on counted work — and any `supplied_files` (path + purpose).

The `student_file.content` must contain every TODO's signature with a
`# TODO` (or `// TODO`) marker at it, so the learner can find where to work.
Everything runnable must be honest: no asserts that cannot be evaluated from
what the lab actually produces.
