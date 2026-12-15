# Student Performance Study Planner

Streamlit app for exploring a synthetic student-marks dataset and generating a
four-week, student-specific study plan with the Groq API. Pandas computes every
mark total, subject average, comparison, and chart value; the model only explains
those supplied facts and suggests study tasks.

## Problem and dataset source

The app demonstrates how to summarize student subject marks and produce supportive
next-step study guidance. The bundled CSV is synthetic and included at
[`data/synthetic_student_performance.csv`](data/synthetic_student_performance.csv).
It uses one row per student/subject with `student_id`, `name`, `subject`,
`internal_marks`, `external_marks`, and optional `attendance_pct` columns. Do not
upload real personal or confidential data.

## Run locally

1. Use Python 3.10 or later and install dependencies with `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY` to a key from Groq, or add
   `GROQ_API_KEY` to Streamlit app Secrets.
3. Start the app with `streamlit run app.py`. The app uses the bundled synthetic
   CSV by default; upload a different supported CSV in the page to replace it.

The app reports clear errors for empty, malformed, or incompatible CSV files.
Rows with missing marks remain visible, but their incomplete subject totals are
excluded from averages and evidence-based plans.

## AI workflow and prompts

The app sends only the selected student's computed subject totals and matching
class averages to Groq (not the whole CSV). The configured model is
`llama-3.3-70b-versatile`. Prompt source files are in [`prompts/`](prompts/).
Responses must be valid JSON with an explanation and exactly four plan entries.
The app checks the schema, allowed focus subjects, negative labels, and every
numeric value in generated prose against the figures passed in the prompt. It
asks Groq to regenerate once after a validation failure, then reports an error
instead of displaying an unvalidated plan. Numeric plan week fields are required
schema values, not marks or model-generated performance claims.

Generated figures are not used to calculate results. Model suggestions are
general study ideas, not a diagnosis or substitute for educator guidance.

## Testing and improvement

Run the focused checks without starting Streamlit:

```powershell
python -m unittest discover -s tests -v
```

See [`test-log.md`](test-log.md) for the recorded test results, manual plan
checks, prompt change and retest, and responsible-AI checks.

## Deployment

No live deployment has been created yet. To deploy, push this project to a GitHub
repository, create a Streamlit Community Cloud app pointing to `app.py`, and add
`GROQ_API_KEY` in the app's Settings > Secrets. Never commit `.env` or Streamlit
secrets. Add the public deployment URL here after publishing:

**Live app:** Not deployed.
