"""
AutoGrade — Gradio interface.

The only module that imports Gradio. `api.py` deliberately does not, so the
service can be run, tested, and deployed without this file or its dependency
tree being present.

The interface mirrors the two-stage upload the API expects: reference materials
first (question, solution, rubric), then the batch of student submissions. The
Hugging Face token is entered at run time into a password field and is held
only for the duration of the call.

Unlike the API, this path runs synchronously and reports progress through
Gradio's own progress channel, which suits interactive use on modest batches.
Large cohorts are better driven through the API's polling interface.
"""

from __future__ import annotations

import csv
import os
import tempfile

import gradio as gr
from huggingface_hub import InferenceClient

from .pipeline import (
    extract_submission,
    parse_materials,
    internal_plagiarism,
    grade_submission,
    parse_grading_result,
)

DESCRIPTION = """
# AutoGrade

Rubric-aware batch grading with plagiarism screening, on free Hugging Face
inference.

**1.** Paste a Hugging Face access token (read scope) — it is used only for this
run and is never stored.
**2.** Upload the reference materials: question, solution, rubric. One combined
file or up to three separate ones.
**3.** Upload the student submissions: PDFs, or ZIP archives containing PDFs and
`.py` / `.v` sources.

Pages that appear to hold diagrams are flagged for manual review rather than
graded. Plagiarism signals are advisory.
"""


def _run(hf_token, materials_files, submission_files, progress=gr.Progress()):
    """Execute a full grading pass and return (csv_path, markdown_preview)."""
    if not hf_token or not hf_token.strip():
        raise gr.Error(
            "A Hugging Face access token is required. Create one with read "
            "scope at huggingface.co/settings/tokens"
        )
    if not materials_files or not submission_files:
        raise gr.Error(
            "Upload the reference materials and at least one student submission."
        )

    client = InferenceClient(token=hf_token.strip(), provider="hf-inference")

    progress(0.05, desc="Reading reference materials")
    materials = {
        os.path.basename(f.name): open(f.name, "rb").read()
        for f in materials_files
    }
    materials_text = parse_materials(materials)

    progress(0.10, desc="Parsing submissions")
    submissions = [
        extract_submission(os.path.basename(f.name), open(f.name, "rb").read())
        for f in submission_files
    ]

    progress(0.20, desc="Screening for internal plagiarism")
    flagged, text_sim, ids = internal_plagiarism(client, submissions)

    rows = []
    for idx, sub in enumerate(submissions):
        progress(
            0.20 + 0.75 * (idx / max(len(submissions), 1)),
            desc=f"Grading {sub.student_id}",
        )
        result = grade_submission(client, sub, idx, ids, text_sim, materials_text)
        marks, reason = parse_grading_result(result)
        internal = [
            f"{b} ({s}, {k})" for a, b, s, k in flagged if a == sub.student_id
        ] + [
            f"{a} ({s}, {k})" for a, b, s, k in flagged if b == sub.student_id
        ]
        rows.append([
            sub.student_id,
            marks,
            reason,
            "; ".join(internal) if internal else "NONE",
        ])

    out = tempfile.NamedTemporaryFile(
        delete=False, suffix=".csv", mode="w", newline=""
    )
    writer = csv.writer(out)
    writer.writerow(["Student", "Marks", "Reason", "Internal Plagiarism"])
    writer.writerows(rows)
    out.close()

    preview = "| Student | Marks | Internal plagiarism |\n|---|---|---|\n"
    for r in rows:
        preview += f"| {r[0]} | {r[1]} | {r[3]} |\n"

    return out.name, preview


def build_ui():
    """Construct the Blocks app. Caller decides how to serve it."""
    with gr.Blocks(title="AutoGrade") as demo:
        gr.Markdown(DESCRIPTION)

        token = gr.Textbox(
            label="Hugging Face access token",
            type="password",
            placeholder="Read-scope token from huggingface.co/settings/tokens",
        )
        with gr.Row():
            materials = gr.File(
                label="Reference materials — question, solution, rubric",
                file_count="multiple",
            )
            submissions = gr.File(
                label="Student submissions — PDF or ZIP",
                file_count="multiple",
            )

        run = gr.Button("Grade", variant="primary")
        report = gr.File(label="Report (CSV)")
        preview = gr.Markdown()

        run.click(_run, [token, materials, submissions], [report, preview])

    return demo
