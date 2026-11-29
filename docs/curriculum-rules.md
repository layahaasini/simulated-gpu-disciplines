# Curriculum design rules

The rules every course, chapter, lesson and lab in this repository follows. They exist so four job-shaped disciplines can share courses without stepping on each other, and so a college freshman — possibly one who has never programmed — can walk any route end to end.

## Structure

1. **A discipline is an ordered list of courses.** Each course appears once per route; for each course the route takes a listed subset of chapters. Chapters are walked in ascending number, lessons in ascending number within a chapter.
2. **A chapter holds only lessons that every discipline taking it needs.** A lesson no discipline uses goes to the backlog, not into a course.
3. **A lesson teaches one goal**, with an observable result: a reading, a quiz of at most 10 questions, and 1 to 3 labs. No chapter-level quizzes.
4. **Every route starts with the same Python foundation** (the reused 62-lesson `python-essentials-for-agent-builders`), with per-route chapter subsets, and includes the shared LLM-basics chapter on how an LLM runs and trains.

## Assessment

5. **One capstone per discipline.** The route's final lab, with no TODO scaffold: the learner designs the solution, hidden tests check it on the simulator, and a person grades a report and a short oral against one rubric (correctness on hidden tests, design justification, prediction against counted results, the learner's own edge-case tests, honesty about the simulator's limits, and the oral).
6. **Written derivations replace the quiz for 11 maths-heavy lessons.** The learner derives the result step by step; one rubric for all: correctness of each step 50%, completeness 30%, clarity 20%. A practice quiz may remain, ungraded.

## Levels

7. **Every lesson on a route is `basic` or `advanced`** — per route, since a shared lesson can differ by route. Basics is breadth-first: every chapter on the route has at least one basic lesson and every named topic is covered, so the basic track is a short end-to-end pass through the discipline. Milestones are basic; capstones are advanced.
8. A basic lesson may depend on an advanced one; the dependency is noted in the reading ("builds on"), not pulled into the basic track.

## Hardware

9. **Simulator-first.** Labs run on a simulated data-center GPU by default. Every lesson and lab carries `hardware: simulator` or `hardware: real-gpu`; a lesson is marked `real-gpu` only when it genuinely needs silicon — real timing, throughput, or hardware counters. All labs currently on the four routes are `simulator`.
10. **Proof by counted work, not wall-clock.** On a simulator, speed claims are not evidence. Labs assert on what can be counted: kernels launched, instructions executed by class, bytes moved, blocks transferred.
11. **One multi-GPU communication library.** All device-to-device data movement goes through a single communication library, chosen together with the simulator; no `torch.distributed` data movement — with one narrow exception: a lab may start a CPU-only gloo group purely for rank bootstrap.

## Labs

12. **Three lab kinds:** `python`, `cpp`, `terminal`. Each lab declares its kind, its student file, its TODOs (with signatures and one assertion per TODO), the files it is supplied, and what it takes from the lab image.
13. **Shortest possible path.** If a responsibility doesn't need it, it's cut. The backlog keeps what was cut, with the same hardware marks, so it can return if a route later needs it.
