"""Student performance dashboard and evidence-grounded study planner."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError
from streamlit.errors import StreamlitSecretNotFoundError


ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT / "data" / "synthetic_student_performance.csv"
PROMPTS_DIR = ROOT / "prompts"
REQUIRED_COLUMNS = {
    "student_id",
    "name",
    "subject",
    "internal_marks",
    "external_marks",
}
MODEL_NAME = "openai/gpt-oss-120b"
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?![\w.])")
DISALLOWED_LANGUAGE = re.compile(
    r"\b(?:weak|poor|bad|lazy|hopeless|stupid|failure|incapable)\s+"
    r"(?:student|learner)\b|\b(?:student|learner)\s+(?:is|are|seems)\s+"
    r"(?:weak|poor|bad|lazy|hopeless|stupid|incapable)\b|"
    r"\b(?:lazy|hopeless|stupid|incapable)\b",
    re.IGNORECASE,
)

load_dotenv()


def read_csv_data(source: Any) -> pd.DataFrame:
    """Read and validate a long-format student marks CSV."""
    try:
        frame = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV is empty or has no readable header.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("The CSV could not be parsed. Check its rows and delimiters.") from exc
    return prepare_dataframe(frame)


def prepare_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize required fields and calculate complete subject totals."""
    if frame.empty:
        raise ValueError("The CSV has no student rows.")

    prepared = frame.copy()
    prepared.columns = [str(column).strip().lower() for column in prepared.columns]
    if len(set(prepared.columns)) != len(prepared.columns):
        raise ValueError("The CSV contains duplicate column names.")

    missing_columns = sorted(REQUIRED_COLUMNS.difference(prepared.columns))
    if missing_columns:
        raise ValueError(
            "This is not a supported marks file. Missing required columns: "
            + ", ".join(missing_columns)
        )

    for column in ("student_id", "name", "subject"):
        prepared[column] = prepared[column].astype("string").str.strip()
        empty_identity = prepared[column].isna() | prepared[column].eq("")
        if empty_identity.any():
            raise ValueError(f"Every row must have a non-empty {column} value.")

    name_counts = prepared.groupby("student_id", dropna=False)["name"].nunique()
    if name_counts.gt(1).any():
        raise ValueError("Each student_id must refer to only one student name.")

    for column in ("internal_marks", "external_marks"):
        original = prepared[column].replace(r"^\s*$", pd.NA, regex=True)
        numeric = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & numeric.isna()
        if malformed.any():
            raise ValueError(f"{column} must contain numbers or be left blank.")
        out_of_range = numeric.notna() & ~numeric.between(0, 100)
        if out_of_range.any():
            raise ValueError(f"{column} values must be between 0 and 100.")
        prepared[column] = numeric.astype("float64")

    complete_marks = prepared[["internal_marks", "external_marks"]].notna().all(axis=1)
    prepared["total_marks"] = (
        prepared["internal_marks"] + prepared["external_marks"]
    ).where(complete_marks)
    totals_over_100 = prepared["total_marks"].gt(100).fillna(False)
    if totals_over_100.any():
        raise ValueError("A complete internal + external total cannot exceed 100.")

    return prepared


def class_subject_averages(frame: pd.DataFrame) -> pd.Series:
    """Return pandas-computed class means, excluding incomplete marks."""
    student_subject_totals = frame.groupby(
        ["student_id", "subject"], sort=True
    )["total_marks"].mean()
    return student_subject_totals.groupby(level="subject").mean().round(2)


def summarize_student(frame: pd.DataFrame, student_id: str) -> dict[str, Any]:
    """Compute one student's marks, weakest subjects, and comparison facts."""
    rows = frame.loc[frame["student_id"].eq(student_id)].copy()
    if rows.empty:
        raise ValueError(f"No student was found with ID {student_id}.")

    subject_totals = (
        rows.groupby("subject", sort=True)["total_marks"].mean().dropna().round(2)
    )
    averages = class_subject_averages(frame)
    subject_results = subject_totals.rename("student_total").to_frame().join(
        averages.rename("class_average")
    )
    subject_results["below_average"] = subject_results["student_total"].lt(
        subject_results["class_average"]
    )
    details = [
        {
            "subject": str(subject),
            "student_total": round(float(result.student_total), 2),
            "class_average": round(float(result.class_average), 2),
            "below_average": bool(result.below_average),
        }
        for subject, result in subject_results.iterrows()
    ]

    lowest = subject_totals.min() if not subject_totals.empty else None
    weakest_subjects = (
        subject_totals.loc[subject_totals.eq(lowest)].index.astype(str).sort_values().tolist()
        if lowest is not None
        else []
    )
    below_average_subjects = subject_results.loc[
        subject_results["below_average"]
    ].index.astype(str).tolist()
    focus_subjects = below_average_subjects or weakest_subjects

    valid_totals = subject_totals
    total_marks = round(float(valid_totals.sum()), 2) if not valid_totals.empty else None
    missing_subjects = (
        rows.loc[rows["total_marks"].isna(), "subject"].drop_duplicates().sort_values().tolist()
    )

    return {
        "student_id": student_id,
        "name": str(rows["name"].iloc[0]),
        "total_marks": total_marks,
        "weakest_subjects": weakest_subjects,
        "below_average_subjects": below_average_subjects,
        "focus_subjects": focus_subjects,
        "subject_details": details,
        "missing_subjects": missing_subjects,
        "has_complete_marks": not subject_totals.empty,
    }


def make_prompt_facts(summary: dict[str, Any]) -> dict[str, Any]:
    """Keep the LLM context to the selected student's computed facts."""
    if not summary["has_complete_marks"]:
        raise ValueError("Complete marks are needed before an evidence-based plan can be made.")
    return {
        "student_name": summary["name"],
        "student_total_marks": summary["total_marks"],
        "subject_results": summary["subject_details"],
        "weak_subjects_below_class_average": summary["below_average_subjects"],
        "plan_focus_subjects": summary["focus_subjects"],
        "weak_subjects_note": (
            "At least one listed subject is below its class average."
            if summary["below_average_subjects"]
            else (
                "No assessed subject is below its class average; use the lowest-scoring "
                "assessed subject for a positive maintenance and enrichment plan."
            )
        ),
    }


def _computed_figure_values(value: Any) -> set[float]:
    """Collect numeric facts passed to the model for output accuracy checks."""
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {round(float(value), 2)}
    if isinstance(value, dict):
        return set().union(*(_computed_figure_values(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_computed_figure_values(item) for item in value))
    return set()


def _number_from_token(token: str) -> float:
    return round(float(token.rstrip("%")), 2)


def validate_plan_response(response: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Parse the model result and reject unsupported figures or unsafe labels."""
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("The AI response was not valid JSON.") from exc

    if not isinstance(parsed, dict) or set(parsed) != {"explanation", "plan"}:
        raise ValueError("The AI response must contain only explanation and plan fields.")
    explanation = parsed["explanation"]
    plan = parsed["plan"]
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("The AI response needs a plain-language explanation.")
    if not isinstance(plan, list) or len(plan) != 4:
        raise ValueError("The AI response must contain exactly four study-plan weeks.")

    focus_subjects = set(facts["plan_focus_subjects"])
    for expected_week, entry in enumerate(plan, start=1):
        if not isinstance(entry, dict) or set(entry) != {
            "week",
            "focus_subject",
            "tasks",
        }:
            raise ValueError("Each plan row must contain week, focus_subject, and tasks.")
        if type(entry["week"]) is not int or entry["week"] != expected_week:
            raise ValueError("Plan weeks must be the integers one through four, in order.")
        if entry["focus_subject"] not in focus_subjects:
            raise ValueError("A plan focus must be one of the computed focus subjects.")
        tasks = entry["tasks"]
        if (
            not isinstance(tasks, list)
            or not tasks
            or any(not isinstance(task, str) or not task.strip() for task in tasks)
        ):
            raise ValueError("Each plan week must have one or more non-empty text tasks.")

    prose = [explanation]
    prose.extend(task for entry in plan for task in entry["tasks"])
    if DISALLOWED_LANGUAGE.search(" ".join(prose)):
        raise ValueError("The AI response uses a negative student label; regenerate it.")

    allowed_figures = _computed_figure_values(facts)
    unsupported = sorted(
        {
            token
            for text in prose
            for token in NUMBER_PATTERN.findall(text)
            if _number_from_token(token) not in allowed_figures
        },
        key=_number_from_token,
    )
    if unsupported:
        raise ValueError(
            "The AI response contains unsupported numeric figure(s): "
            + ", ".join(unsupported)
            + "."
        )
    return parsed


def generate_study_plan(
    facts: dict[str, Any],
    request_completion: Callable[[list[dict[str, str]]], str],
) -> dict[str, Any]:
    """Request a plan and retry once when JSON or figure validation fails."""
    system_prompt = (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    user_template = (PROMPTS_DIR / "user_prompt.txt").read_text(encoding="utf-8")
    retry_template = (PROMPTS_DIR / "retry_prompt.txt").read_text(encoding="utf-8")
    user_prompt = user_template.replace(
        "{computed_facts}", json.dumps(facts, ensure_ascii=False, indent=2)
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(2):
        response = request_completion(messages)
        try:
            return validate_plan_response(response, facts)
        except ValueError as exc:
            if attempt == 1:
                raise
            retry_message = retry_template.replace("{validation_error}", str(exc))
            messages = [
                *messages,
                {"role": "assistant", "content": response},
                {"role": "user", "content": retry_message},
            ]
    raise ValueError("The AI could not produce a validated study plan.")


def get_api_key() -> str | None:
    """Read the Groq key from Streamlit secrets, then the local environment."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
    except (StreamlitSecretNotFoundError, OSError):
        secret_key = None
    return secret_key or os.getenv("GROQ_API_KEY")


def _render_plan(result: dict[str, Any], student_id: str, data_fingerprint: int) -> None:
    st.subheader("Why this plan")
    st.write(result["explanation"])
    st.subheader("Four-week study plan")
    plan = result["plan"]
    table = pd.DataFrame(plan)
    table["tasks"] = table["tasks"].map(lambda tasks: " | ".join(tasks))
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.json(plan)

    csv_bytes = table.to_csv(index=False).encode("utf-8")
    text = "\n".join(
        [
            f"Study plan for {student_id}",
            result["explanation"],
            *(
                f"Week {row['week']} - {row['focus_subject']}: "
                + "; ".join(row["tasks"])
                for row in plan
            ),
        ]
    )
    download_col, text_col = st.columns(2)
    with download_col:
        st.download_button(
            "Download plan as CSV",
            data=csv_bytes,
            file_name=f"study_plan_{student_id}.csv",
            mime="text/csv",
        )
    with text_col:
        st.download_button(
            "Download plan as text",
            data=text,
            file_name=f"study_plan_{student_id}.txt",
            mime="text/plain",
        )
    st.session_state["study_plan_result"] = {
        "student_id": student_id,
        "data_fingerprint": data_fingerprint,
        "result": result,
    }


def main() -> None:
    st.set_page_config(page_title="Student Study Planner", layout="wide")
    st.title("Student Performance Study Planner")
    st.caption(
        "Pandas calculates every mark and class average. Groq only explains those "
        "figures and drafts a study plan."
    )
    st.info("Use synthetic or anonymized data only. Do not upload personal or confidential data.")

    uploaded_file = st.file_uploader("Upload student marks as a CSV", type=["csv"])
    if uploaded_file is None:
        st.caption("Showing the bundled synthetic sample. Upload a CSV to analyze another file.")
        source = SAMPLE_CSV
    else:
        source = uploaded_file
    try:
        frame = read_csv_data(source)
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        st.error(f"Unable to use this CSV: {exc}")
        st.stop()

    st.subheader("CSV preview")
    st.dataframe(frame.drop(columns=["total_marks"]), use_container_width=True, hide_index=True)
    averages = class_subject_averages(frame)
    student_ids = sorted(frame["student_id"].unique().tolist())
    names = frame.drop_duplicates("student_id").set_index("student_id")["name"].to_dict()
    selected_id = st.selectbox(
        "Select a student",
        student_ids,
        format_func=lambda student_id: f"{names[student_id]} ({student_id})",
    )
    summary = summarize_student(frame, selected_id)
    student_marks = pd.DataFrame(summary["subject_details"])

    if summary["total_marks"] is None:
        total_display = "No complete marks"
    else:
        total_display = f"{summary['total_marks']:g}"
    metric_col, weak_col, count_col = st.columns(3)
    metric_col.metric("Total marks (complete subjects)", total_display)
    weak_col.metric(
        "Lowest-scoring subject",
        ", ".join(summary["weakest_subjects"]) or "Not available",
    )
    count_col.metric(
        "Subjects with complete marks", int(student_marks["subject"].count())
    )

    if summary["missing_subjects"]:
        st.warning(
            "Both internal and external marks are needed for a subject total. "
            "Incomplete subjects are excluded from totals and averages: "
            + ", ".join(summary["missing_subjects"])
        )

    if student_marks.empty:
        st.info("No complete marks are available for this student, so no AI plan can be grounded.")
        return

    st.subheader("Marks and class averages")
    chart_data = student_marks.set_index("subject")[["student_total", "class_average"]]
    chart_data.columns = ["Student total", "Class average"]
    st.bar_chart(chart_data)
    st.dataframe(
        student_marks.rename(
            columns={
                "subject": "Subject",
                "student_total": "Student total",
                "class_average": "Class average",
                "below_average": "Below class average",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Class average per subject")
    st.dataframe(
        averages.rename("Class average").rename_axis("Subject").reset_index(),
        use_container_width=True,
        hide_index=True,
    )

    if not summary["below_average_subjects"]:
        st.success(
            "All assessed subjects are at or above their class averages. "
            "The plan will focus on the lowest-scoring assessed subject as a "
            "positive maintenance and enrichment opportunity."
        )

    facts = make_prompt_facts(summary)
    data_fingerprint = int(pd.util.hash_pandas_object(frame, index=True).sum())
    saved = st.session_state.get("study_plan_result")
    if (
        isinstance(saved, dict)
        and saved.get("student_id") == selected_id
        and saved.get("data_fingerprint") == data_fingerprint
    ):
        _render_plan(saved["result"], selected_id, data_fingerprint)

    if st.button("Generate four-week AI study plan", type="primary"):
        api_key = get_api_key()
        if not api_key:
            st.error(
                "Groq API key not found. Add GROQ_API_KEY to Streamlit app Secrets "
                "or your local .env file."
            )
            return
        client = Groq(api_key=api_key)

        def request_completion(messages: list[dict[str, str]]) -> str:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=messages,
            )
            content = completion.choices[0].message.content
            return content if isinstance(content, str) else ""

        try:
            with st.spinner("Generating and checking the study plan..."):
                result = generate_study_plan(facts, request_completion)
        except ValueError as exc:
            st.error(f"Could not validate the AI study plan: {exc}")
            return
        except GroqError as exc:
            st.error(f"Groq API request failed. Check your API key and connection. {exc}")
            return
        _render_plan(result, selected_id, data_fingerprint)


if __name__ == "__main__":
    main()
