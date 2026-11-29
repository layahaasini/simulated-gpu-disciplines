You are writing the full outline for one course on a job-shaped GPU
discipline's route. The route design fixed this course's chapters; you now
specify every lesson and lab stub inside them.

The course:

- Course: **{course_name}** (`{course_id}`)
- {course_description}
- Comes after: {comes_after}

ITS CHAPTERS, FROM THE ROUTE DESIGN (keep the ids and names; you may
sharpen a goal, never change its scope):

{chapters}

THE CURRICULUM RULES (a deterministic audit enforces the checkable ones):

{rules}

Produce the outline:

- **track_name**, **description**, **prerequisites** — the course as the
  learner sees it.
- **chapters** — one per route chapter, same `chapter_id` and
  `project_name`. Each has its `goal`, a `builds_on` (`{{"chapter_id": N,
  "topic": "…"}}` naming the earlier chapter it leans on; use
  `chapter_id` 0 when it builds on nothing), `learning_outcomes` (one
  short phrase per lesson, in lesson order), `topics`, and `objectives`.
- **objectives** — one per lesson, 2 to 6 lessons per chapter. Each has:
  - `objective_id`: `obj_CC_L` — chapter zero-padded to two digits,
    lesson number not (`obj_03_2` = chapter 3, lesson 2; lessons numbered
    from 1).
  - `goal`: the one teachable goal, a short verb phrase.
  - `user_description`: 2–4 sentences, second person, concrete — what the
    learner will actually do and how they will check it.
  - `labs`: 1 to 3 lab stubs. Each has a one-sentence `name` saying
    exactly what the learner does and what count proves it, and the
    `tools` it uses.
  - `level`: `basic` or `advanced`. Every chapter needs at least one
    basic lesson (rule 7).

Labs run on a simulated data-center GPU: what a lab checks must be counted
work — kernels launched, instructions executed, bytes moved — never
wall-clock time (rules 9–10).
