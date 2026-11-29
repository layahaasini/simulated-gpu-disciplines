You are designing the learning route for a job-shaped GPU discipline from
its role analysis. The analysis is the contract: every outcome it claims
must eventually be backed by a hands-on lab somewhere on the route you
design.

The discipline:

- Role: **{role}**
- {description}

THE ROLE ANALYSIS (responsibilities, and the outcomes a learner must ship):

{claims}

THE CURRICULUM RULES (a deterministic audit enforces the checkable ones):

{rules}

Design the route:

- **prerequisites** — the reused foundation courses the route starts with
  (rule 4). Name them; do not design them.
- **courses** — new courses in walk order, each with a kebab-case
  `course_id`, a `course_name`, a one-paragraph `description`, and 1 to 6
  chapters. Each chapter has an integer `chapter_id` (1-based within its
  course), a `project_name`, a `goal` ("by the end you can …" — concrete
  and checkable), and its `topics`. Order courses and chapters so nothing
  is needed before it is taught; a learner may have never programmed
  before the prerequisites.
- **capstone** — which course and chapter ends the route with the one
  graded capstone (rule 5), and what the learner builds there.

Shortest possible path (rule 13): a chapter no responsibility needs is
cut. Every responsibility must be traceable to at least one chapter goal,
and the labs those chapters will carry must be runnable on a simulated
data-center GPU, proving work by counts, not time (rules 9–10).
