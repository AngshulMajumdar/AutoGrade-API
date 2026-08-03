"""
AutoGrade — FastAPI service layer.

This module imports FastAPI, huggingface_hub, and `pipeline` only. It never
imports Gradio. The separation is deliberate and structural: an operator
running or testing the API alone need not install Gradio, and Gradio's own
dependency churn cannot break the service. `ui.py` is the sole Gradio importer.

Concurrency model
-----------------
Grading a cohort takes minutes, which exceeds any reasonable HTTP timeout, so
`POST /grade` is asynchronous: it validates and buffers the upload, registers a
job, and returns immediately with an identifier. The client polls `GET
/jobs/{id}` for progress and retrieves the report once the stage reaches
`complete`.

Credentials
-----------
The Hugging Face token arrives as a per-request form field and is passed only
to the worker coroutine handling that job. It is never read from the process
environment and never written to the job store, so a single public deployment
serves many callers, each drawing on their own free quota.

Endpoints
---------
  GET  /                     service metadata
  POST /grade                start a run          -> {job_id, status_url}
  GET  /jobs/{job_id}        stage and progress
  GET  /jobs/{job_id}/report CSV download (409 until complete)
"""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from huggingface_hub import InferenceClient

from .pipeline import (
    extract_submission,
    parse_materials,
    internal_plagiarism,
    grade_submission,
    parse_grading_result,
)

app = FastAPI(
    title="AutoGrade API",
    version="1.0.0",
    description=(
        "Rubric-aware batch grading with plagiarism screening, running on free "
        "Hugging Face inference. Each request carries the caller's own token."
    ),
)

# Process-local job registry. Adequate for a single-worker deployment; replace
# with Redis or a database to survive restarts or to scale across workers.
# Tokens are never stored here — only stage, counters, and finished rows.
JOBS: dict = {}

REPORT_COLUMNS = [
    "Student", "Marks", "Reason", "Internal Plagiarism", "External Plagiarism",
]


@app.get("/")
def root():
    """Liveness probe and service metadata."""
    return {
        "service": "AutoGrade API",
        "version": app.version,
        "status": "ok",
        "endpoints": ["/grade", "/jobs/{job_id}", "/jobs/{job_id}/report"],
    }


def _run_job(job_id: str, hf_token: str, materials: dict, files: list) -> None:
    """
    Background worker: parse, screen, grade, accumulate rows.

    Exceptions are captured onto the job record rather than raised, so a failure
    is reportable through `GET /jobs/{id}` instead of vanishing into the
    background task runner.
    """
    job = JOBS[job_id]
    try:
        client = InferenceClient(token=hf_token, provider="hf-inference")

        job["stage"] = "parsing"
        materials_text = parse_materials(materials)
        submissions = [extract_submission(n, c) for n, c in files]
        job["total"] = len(submissions)

        job["stage"] = "similarity"
        flagged, text_sim, ids = internal_plagiarism(client, submissions)

        job["stage"] = "grading"
        rows = []
        for idx, sub in enumerate(submissions):
            result = grade_submission(
                client, sub, idx, ids, text_sim, materials_text
            )
            marks, reason = parse_grading_result(result)

            internal = [
                f"{b} ({s}, {k})" for a, b, s, k in flagged if a == sub.student_id
            ] + [
                f"{a} ({s}, {k})" for a, b, s, k in flagged if b == sub.student_id
            ]
            rows.append({
                "student": sub.student_id,
                "marks": marks,
                "reason": reason,
                "internal_plagiarism": "; ".join(internal) if internal else "NONE",
                "external_plagiarism": "NOT CHECKED",
            })
            job["done"] = idx + 1

        job["rows"] = rows
        job["stage"] = "complete"
        job["finished_at"] = datetime.utcnow().isoformat()

    except Exception as exc:
        job["stage"] = "error"
        job["error"] = str(exc)


@app.post("/grade")
async def grade(
    background_tasks: BackgroundTasks,
    hf_token: str = Form(..., description="Hugging Face access token, read scope"),
    materials: list[UploadFile] = File(
        ..., description="Question, solution, rubric — one to three files"
    ),
    submissions: list[UploadFile] = File(
        ..., description="Student submissions — PDFs and/or ZIP archives"
    ),
):
    """
    Accept a cohort and start grading.

    Uploads are read fully before returning, because the request's temporary
    files are closed as soon as the response is sent — the worker runs after
    that point and must operate on buffered bytes.
    """
    if not hf_token or not hf_token.strip():
        raise HTTPException(400, "hf_token is required.")

    materials_data = {f.filename: await f.read() for f in materials}
    submission_data = [(f.filename, await f.read()) for f in submissions]

    if not submission_data:
        raise HTTPException(400, "At least one submission is required.")

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "stage": "queued",
        "total": len(submission_data),
        "done": 0,
        "created_at": datetime.utcnow().isoformat(),
    }
    background_tasks.add_task(
        _run_job, job_id, hf_token.strip(), materials_data, submission_data
    )
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    """Current stage, per-submission progress, and any captured error."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job_id.")
    return JSONResponse({
        "job_id": job_id,
        "stage": job.get("stage"),
        "done": job.get("done", 0),
        "total": job.get("total", 0),
        "error": job.get("error"),
        "report_ready": job.get("stage") == "complete",
    })


@app.get("/jobs/{job_id}/report")
def job_report(job_id: str):
    """
    Stream the finished report as CSV.

    Returns 409 while the job is still running, distinguishing "not yet" from
    the 404 that an unknown identifier produces.
    """
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job_id.")
    if job.get("stage") != "complete":
        raise HTTPException(409, f"Report not ready (stage: {job.get('stage')}).")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(REPORT_COLUMNS)
    for r in job["rows"]:
        writer.writerow([
            r["student"], r["marks"], r["reason"],
            r["internal_plagiarism"], r["external_plagiarism"],
        ])
    buf.seek(0)

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="grading_report_{job_id}.csv"'
        },
    )
