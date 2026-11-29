You are binding a role analysis to a designed curriculum. The claims and
the labs were produced in separate stages; your only job is to connect
them.

THE ROLE ANALYSIS (responsibilities with evidence, ship groups with learn
bullets, `backed_by` not yet filled):

{claims}

THE LAB CATALOG (every lab in the staged design, keyed by its exact
reference string `"<course-id> <chapter>.<lesson> lab <n>"`):

{catalog}

Return the same analysis with every `backed_by` filled: parallel to
`learn`, for each learn bullet the reference strings of 1 or more labs
from the catalog where the learner actually does that work. **Copy
reference strings exactly from the catalog. Never invent, abbreviate, or
reformat one.**

Keep the responsibilities (with their evidence), titles, contexts and
learn bullets exactly as given. If a learn bullet has no honest backing
lab in the catalog, leave its `backed_by` list empty so the audit flags
the gap — never stretch a loosely related lab to cover it.
