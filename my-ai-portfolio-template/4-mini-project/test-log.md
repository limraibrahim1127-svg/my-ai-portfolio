# Test log

## Automated tests

Command: `python -m unittest discover -s tests -v`  
Result: **PASS — 22 tests, 0 failures** (local `myenv` Python; no Streamlit server started).

| Test input / behavior | Result |
|---|---|
| Valid CSV and computed total | PASS |
| Empty CSV | PASS |
| Header-only CSV with no student rows | PASS |
| Missing required column | PASS |
| Non-numeric mark | PASS |
| Individual mark outside 0-100 | PASS |
| Combined total above 100 | PASS |
| Missing mark excluded from total | PASS |
| Blank student identity | PASS |
| Repeated student-subject rows aggregated | PASS |
| Class average skips incomplete marks | PASS |
| Student above every class average | PASS |
| Valid four-week JSON plan | PASS |
| Invalid JSON response | PASS |
| Wrong number of plan weeks | PASS |
| Unsupported numeric task claim | PASS |
| Unsupported percentage claim | PASS |
| Negative “student is weak” label | PASS |
| Negative “weak student” label | PASS |
| Unapproved plan focus subject | PASS |
| Invalid first answer triggers one retry | PASS |
| Invalid second answer is rejected | PASS |

## Manual marks-sheet checks

Checked the CSV rows and pandas summaries by hand for three synthetic students.
The hand-checked focus is the student's only subject in this sample, so it is
also the lowest-scoring subject:

| Student | Subject | Internal + external | Total | Class average | Comparison |
|---|---|---:|---:|---:|---|
| Nithin Raj (`S001`) | Physics | 10 + 32 | 42 | 62.93 | Below average |
| Neha Joshi (`S003`) | Mathematics | 10 + 20 | 30 | 48.33 | Below average |
| Ananya Patel (`S009`) | Database Management | 27 + 22 | 49 | 51.00 | Below average |

For each illustrative plan, the four weekly focus subjects were checked against
the corresponding subject above. The plan schema was also exercised with a
four-week response using the real sample facts. These were manual/mock checks,
not live Groq-generated plans.

The hand-authored plans used that student's subject for each week: review lesson
notes, work examples, explain a concept, then revisit missed questions. These
tasks make no additional mark claims.

## Prompt change and retest

One prompt change was made: the system prompt now says to repeat numeric values
exactly as supplied and not recalculate totals or class averages from components.
The pre-change suite passed **20/20** tests. After the change, the same suite
passed **20/20**; the final suite, including percentage and negative-label cases,
passed **22/22**.

The mocked retry test confirms an unsupported number is rejected, a retry is
requested, and a valid second response is accepted; a second invalid response
is rejected. This demonstrates the application's validation/retry path, not
improved behavior from a live model. No Groq request was made, so whether the
prompt change improves Groq's responses is **not verified**.

## Responsible AI and submission checks

- The bundled dataset is synthetic; no real personal or confidential data was
  uploaded or sent to an AI service.
- The app sends only the selected student's computed facts, not the full CSV.
- Missing score components are excluded from totals and averages, and tested.
- Output numeric claims are checked against the exact supplied computed figures.
- Negative student-label checks and the all-subjects-above-average case passed.
- `.env` and Streamlit secrets are ignored by `.gitignore`; `.env.example` has
  only a placeholder.
- Streamlit was not run and no live API call or deployment was performed.
- This workspace is not an initialized Git repository, so no remote repository,
  commit history, or live app URL was created. README documents the deployment
  steps and marks the live app as not deployed.
