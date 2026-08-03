# AutoGrade API

## Rubric-aware batch assessment with asynchronous FastAPI, heterogeneous submission parsing, and plagiarism screening

**Angshul Majumdar · IIIT Delhi · Version 1.0 · August 2026**

[Open the API tester notebook](AutoGrade_API_Tester.ipynb) · [Open the browser-interface Colab notebook](AutoGrade_Colab.ipynb) · [View the academic companion](https://github.com/AngshulMajumdar/AutoGrade-Explained)

![AutoGrade API pipeline](assets/figures/fig-pipeline.png)

> **Canonical documentation.** The complete technical whitepaper is rendered directly in this README. There is no separate PDF to open and no LaTeX source to compile. The diagrams under `assets/figures/` are displayed inline throughout the document.

---

## Repository at a glance

AutoGrade-API accepts an instructor's question, model solution, and rubric together with a cohort of heterogeneous student submissions. It extracts evidence from PDFs and ZIP archives, separates prose from supported source-code forms, screens the cohort for unusually similar work, grades each student against the rubric through Hugging Face inference, and returns a CSV suitable for moderation.

The service is designed for academics who need a transparent batch-processing assistant rather than an opaque answer-key matcher. The rubric controls the marks. The model solution is evidence, not a mandatory method. Alternative correct derivations are explicitly admissible. Figure pages and plagiarism signals are surfaced for human review rather than converted into confident automatic decisions.

![API surface](assets/figures/fig-api-surface.png)

## Quick start

### Test in Google Colab

1. Open `AutoGrade_API_Tester.ipynb` in Colab.
2. Run the installation and server-start cells.
3. Paste a Hugging Face token in the marked line and run the verification cell.
4. Upload the question, solution, and rubric together in the first upload action.
5. Upload one top-level PDF or ZIP per student in the second upload action.
6. Submit the job, poll until `complete`, and click the generated CSV download button.

### Run locally

```bash
python -m pip install -r requirements.txt
uvicorn autograde.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API schema.

---

# Abstract

AutoGrade-API is a framework-separated HTTP service for rubric-aware grading at cohort scale. It accepts one to three reference files containing the question, model solution, and marking rubric, plus one top-level PDF or ZIP for each student. It normalises the heterogeneous submissions into a common representation, extracts PDF text page by page, flags pages likely to contain figures, separates structurally unambiguous Verilog blocks from prose, captures `.py` and `.v` members from archives, and constructs independent prose and code representations for internal-similarity screening. Each student is then graded in a separate language-model call against the instructor's rubric, with method-neutral instructions that permit correct alternatives to the model solution. The result is streamed as CSV through an asynchronous FastAPI job interface.

The design targets the operational constraints of real teaching rather than an idealised benchmark. A cohort may contain report-only PDFs, code-only archives, reports with code embedded in the PDF, and ZIPs containing several files. Grading may take minutes or hours on free inference, so the API returns a job identifier immediately and exposes polling and report endpoints. The caller provides their own Hugging Face token for each request; the server does not keep a persistent inference credential. Internal similarity is computed through separate prose and source-code embedding paths, while external public-web matching remains a separate advisory script because it is rate-limited and institutionally sensitive.

This README is both user guide and technical whitepaper. It explains the repository module by module, defines the API contract, describes the data and control flow, provides direct Colab, curl, Python, Docker, and browser-interface instructions, develops examples in optimisation, analogue electronics, Verilog, philosophy of artificial intelligence, functional analysis, and combinatorial-auction programming, and states the limits that require human review. All figures are included inline so that the repository page itself is the complete document.

## Contents

- [Assessment at Cohort Scale](#assessment-at-cohort-scale)
- [Implementation Architecture](#implementation-architecture)
- [The API Contract in Detail](#the-api-contract-in-detail)
- [Running the Repository](#running-the-repository)
- [Using the API Tester Notebook](#using-autograde_api_testeripynb)
- [Dependency Rationale](#dependency-rationale)
- [Configuration Reference](#configuration-reference)
- [Code Walkthrough](#code-walkthrough-from-upload-to-csv)
- [End-to-End Workflow](#end-to-end-workflow)
- [Ingestion and Normalisation](#ingestion-and-normalisation)
- [PDF Extraction and Figure Awareness](#pdf-extraction-and-figure-awareness)
- [Separating Prose and Source Code](#separating-prose-and-source-code)
- [Internal Similarity at Cohort Scale](#internal-similarity-at-cohort-scale)
- [Rubric-Aware Grading](#rubric-aware-grading)
- [Plagiarism Screening as a Review Aid](#plagiarism-screening-as-a-review-aid)
- [Reporting and Auditability](#reporting-and-auditability)
- [Cross-Disciplinary Examples](#cross-disciplinary-examples)
- [Evaluation and Calibration](#evaluation-and-calibration)
- [Rubric Engineering](#rubric-engineering)
- [Security, Privacy, and Operational Boundaries](#security-privacy-and-operational-boundaries)
- [Governance, Privacy, and Academic Responsibility](#governance-privacy-and-academic-responsibility)
- [Scaling and Productionisation](#scaling-and-productionisation)
- [Limitations and Failure Boundaries](#limitations-and-failure-boundaries)
- [Extensions and Research Directions](#extensions-and-research-directions)
- [Troubleshooting](#troubleshooting)
- [Reproducibility and Moderation Checklist](#reproducibility-and-moderation-checklist)
- [Repository Layout](#repository-layout)
- [References](#references)

---


# Implementation Architecture

AutoGrade-API is deliberately divided into a framework-neutral pipeline, a machine-facing FastAPI layer, an optional Gradio interface, and two thin entrypoints. This division is not ornamental. It makes the core grading logic testable without starting a web server, lets the API run without importing Gradio, and gives operators several deployment modes without duplicating the assessment logic.

![Module boundaries](assets/figures/fig-module-boundaries.png)

## `autograde/pipeline.py`: the core

`pipeline.py` owns the data model and every substantive transformation: PDF extraction, figure-page detection, embedded Verilog separation, ZIP normalisation, Hugging Face embedding, pairwise similarity screening, prompt assembly, model fallback, response parsing, and the optional external-source matching primitives. It imports neither FastAPI nor Gradio. With the exception of the two functions that call Hugging Face, the module is deterministic and can be exercised with ordinary unit tests and injected fake clients.

The principal data structure is:

```python
@dataclass
class Submission:
    student_id: str
    pdf_texts: list = field(default_factory=list)
    code_files: dict = field(default_factory=dict)
```

A single `Submission` therefore represents all supported top-level shapes. A bare PDF contributes one entry to `pdf_texts`. A ZIP may contribute several PDFs and several `.py` or `.v` members. The object exposes `text_blob()`, `code_blob()`, and `flagged_pages()` so later stages do not need to remember how the work arrived.

![Normalisation](assets/figures/fig-api-normalisation.png)

The current implementation accepts student work as a top-level PDF or ZIP. Inside a ZIP, PDFs, Python files, and Verilog files are recognised. Unknown members are ignored. This choice makes the service tolerant of harmless extras such as a README, editor metadata, or a directory wrapper. It does not currently parse `.ipynb` as student source; a notebook should therefore be exported to PDF for the report and, where code-level similarity matters, accompanied by a `.py` export inside the student's ZIP.

## `autograde/api.py`: asynchronous HTTP service

The API module creates the FastAPI application, defines the process-local job registry, validates and buffers uploads, starts the background worker, exposes status, and streams the finished CSV. It does not import `autograde.ui` and has no path to Gradio.

![API surface](assets/figures/fig-api-surface.png)

The service exposes four operations:

| Method | Path | Meaning |
|---|---|---|
| `GET` | `/` | liveness and service metadata |
| `POST` | `/grade` | accept both upload groups and register an asynchronous job |
| `GET` | `/jobs/{job_id}` | report stage, completed count, and captured error |
| `GET` | `/jobs/{job_id}/report` | stream the CSV once the job is complete |

The endpoint semantics intentionally distinguish an unknown identifier from a known job whose report is not ready.

![HTTP semantics](assets/figures/fig-http-semantics.png)

`POST /grade` reads every `UploadFile` completely before returning. FastAPI closes request-scoped temporary files when the response ends, whereas the background task starts after that point. Passing the original file object to the worker would therefore create a race against closed handles. The implementation passes owned bytes instead.

![Request buffering](assets/figures/fig-request-buffering.png)

## Background job state

A job record contains stage, total, completed count, timestamps, finished rows, and an error string if the worker fails. It deliberately excludes the Hugging Face token. The token is passed directly to `_run_job` and used to construct one worker-local `InferenceClient`.

![Job record](assets/figures/fig-job-record.png)

The in-memory dictionary is a conscious single-process design. It is sufficient for Colab, a local workstation, and a one-worker container. It is not durable. Restarting the service loses jobs; running multiple Uvicorn workers creates independent registries. A production multi-worker deployment should place the state and work queue in Redis, a relational database, or a dedicated task system.

## `autograde/ui.py`: optional browser interface

The Gradio interface mirrors the same two-upload contract but executes synchronously because Gradio already provides its own progress channel. It is suitable for modest batches and demonstrations. The API polling route is better for large cohorts, automation, and clients that must survive a long run.

`main.py` mounts the Gradio application at `/` on the same FastAPI origin. This avoids a second server and removes the need for cross-origin configuration.

## `scripts/external_plagiarism.py`: deliberately separate

Public-web matching is not part of the grading job. It is slower, depends on search-engine availability, and produces evidence that requires interpretation. Standard theorem statements, library idioms, and assignment boilerplate can all match legitimate sources. The script therefore prints candidate phrases and URLs for a human rather than altering marks or asserting misconduct.

![External plagiarism](assets/figures/fig-external-pass.png)

# The API Contract in Detail

## Multipart request

The request has one scalar field and two repeated file fields:

| Field | Cardinality | Accepted role |
|---|---:|---|
| `hf_token` | exactly one | caller's Hugging Face token |
| `materials` | one to three | question, model solution, rubric, combined or separate |
| `submissions` | one or more | one top-level PDF or ZIP per student |

The two file groups are not two separate HTTP requests. They are selected in two human upload steps by the Colab tester, then transmitted together in one multipart `POST /grade` request. This distinction matters: the server creates a job only when it has both the normative material and the complete cohort.

![Two-upload contract](assets/figures/fig-twoupload.png)

A curl request is:

```bash
curl -X POST http://127.0.0.1:8000/grade \
  -F "hf_token=$HF_TOKEN" \
  -F "materials=@question.pdf" \
  -F "materials=@solution.pdf" \
  -F "materials=@rubric.pdf" \
  -F "submissions=@student_001.pdf" \
  -F "submissions=@student_002.zip"
```

The response returns immediately:

```json
{
  "job_id": "a1b2c3d4e5f6",
  "status_url": "/jobs/a1b2c3d4e5f6"
}
```

## Job stages

The state machine is monotone in a successful run:

```text
queued → parsing → similarity → grading → complete
                                    ↘ error
```

During grading, `done` is updated after each student. A client can therefore show meaningful progress without retaining a connection to the original POST request.

![Job state machine](assets/figures/fig-statemachine.png)

## Status polling

```bash
curl http://127.0.0.1:8000/jobs/a1b2c3d4e5f6
```

Typical response:

```json
{
  "job_id": "a1b2c3d4e5f6",
  "stage": "grading",
  "done": 47,
  "total": 200,
  "error": null,
  "report_ready": false
}
```

Clients should stop only at `complete` or `error`. A transient lack of progress is not necessarily failure because free inference can impose rate-limit delays.

## Report download

`GET /jobs/{job_id}/report` returns HTTP 409 while the known job is unfinished. After completion it streams UTF-8 CSV with five columns:

```text
Student,Marks,Reason,Internal Plagiarism,External Plagiarism
```

The API leaves the external column as `NOT CHECKED` because the optional public-web pass is separate.

# Running the Repository

![Deployment modes](assets/figures/fig-deployment-modes.png)

## Install locally

```bash
git clone https://github.com/AngshulMajumdar/AutoGrade-API.git
cd AutoGrade-API
python -m pip install -r requirements.txt
```

Python 3.11 is the reference container environment. The pinned numerical stack avoids binary incompatibilities between NumPy and scikit-learn. If a notebook runtime already contains incompatible versions, restart the runtime after installation before importing the stack.

## Service only

```bash
uvicorn autograde.api:app --host 127.0.0.1 --port 8000
```

The OpenAPI interface appears at `http://127.0.0.1:8000/docs`.

## Service with browser UI

```bash
uvicorn main:app --host 0.0.0.0 --port 7860
```

The Gradio interface is mounted at `/`; the API endpoints remain available on the same origin.

## Docker

```bash
docker build -t autograde-api .
docker run --rm -p 7860:7860 autograde-api
```

The supplied image starts `main:app`. Operators who require the machine API only can replace the command with `uvicorn autograde.api:app --host 0.0.0.0 --port 8000`.

# Using `AutoGrade_API_Tester.ipynb`

The repository includes the final Colab test client. It clones this repository, installs its dependencies, starts the service locally inside the Colab runtime, validates the caller's Hugging Face token, opens two upload selectors, creates the grading job, polls it, and presents the CSV as a browser download button.

![Tester flow](assets/figures/fig-tester-flow.png)

## Cell-by-cell sequence

1. **Clone and install.** The cell replaces any previous `/content/AutoGrade-API` directory, clones the latest repository snapshot, and installs `requirements.txt`.
2. **Launch the service.** Uvicorn starts in a subprocess on `127.0.0.1:8000`. The cell waits for the root liveness endpoint and prints the server log if startup fails.
3. **Token.** Paste a Hugging Face token into the designated assignment and run the cell. The token is checked against `whoami-v2`, so successful authentication is explicit.
4. **Reference upload.** Select the question, model solution, and rubric in one upload action. One combined file or up to three separate PDF/TXT/MD files is accepted by the notebook.
5. **Submission upload.** Select every student top-level PDF and ZIP in a second upload action. One uploaded item is one student.
6. **Create job.** The notebook builds the repeated multipart fields and sends both groups together to `/grade`.
7. **Poll.** The notebook queries the status endpoint every five seconds and displays stage and completed count.
8. **Download.** The final cell fetches the CSV into memory and renders a download button. It does not import pandas and does not silently save the report to the Colab filesystem.

The notebook is a test client, not a replacement implementation. All grading logic remains in the API repository.

# Dependency Rationale

![Dependency graph](assets/figures/fig-modules.png)

| Dependency | Role | Why the version matters |
|---|---|---|
| `fastapi==0.115.0` | request validation and OpenAPI service | stable multipart and background-task behaviour |
| `uvicorn[standard]==0.30.6` | ASGI server | reference runtime |
| `python-multipart==0.0.12` | repeated multipart file fields | required by FastAPI forms |
| `gradio==4.44.0` | optional browser interface | UI layer only |
| `pdfplumber==0.11.4` | PDF text and page-object extraction | exposes `curves` and `images` |
| `huggingface_hub>=0.28.0,<1.0.0` | embedding and chat inference | lower bound supplies `provider`; upper bound preserves compatibility with Gradio imports |
| `scikit-learn==1.5.2` | cosine similarity | paired with pinned NumPy |
| `numpy==1.26.4` | embedding matrices | avoids ABI mismatch in common notebook runtimes |
| `requests==2.32.3` | optional web pass and clients | HTTP transport |
| `beautifulsoup4==4.12.3` | visible-text extraction | external-source script |
| `googlesearch-python==1.2.5` | candidate URL search | external-source script only |

The dependency split is architectural. Running `autograde.api:app` still imports FastAPI, Hugging Face, and the core numerical stack, but the source code ensures that Gradio itself is not imported through the API module. A lighter service-only requirements file could be introduced later without changing the core.

# Configuration Reference

The principal constants are at the top of `autograde/pipeline.py`:

| Constant | Default | Function |
|---|---:|---|
| `TEXT_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | prose representation |
| `CODE_EMBED_MODEL` | `microsoft/unixcoder-base` | source-code representation |
| `GRADING_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | primary grader |
| `GRADING_FALLBACK` | `meta-llama/Llama-3.1-8B-Instruct` | secondary grader |
| `TEXT_THRESHOLD` | `0.85` | internal prose flag |
| `CODE_THRESHOLD` | `0.80` | internal code flag |
| `SIM_REPORT_THRESHOLD` | `0.70` | minimum prose overlap included in a grading prompt |
| `CURVE_THRESHOLD` | `1` | figure-page heuristic |
| `EMBED_INPUT_CHARS` | `2000` | embedding input truncation |
| `GRADING_MAX_TOKENS` | `1500` | maximum grading response |

Thresholds are starting points, not universal laws. Departments should calibrate them on known independent and copied submissions from their own assignment types before interpreting flags operationally.

![Thresholds](assets/figures/fig-threshold.png)

# Code Walkthrough: From Upload to CSV

## 1. Parse reference material

`parse_materials` accepts a filename-to-bytes mapping. PDFs are extracted, text and Markdown are decoded, and each file is given a visible delimiter in the reference block. The function does not attempt to infer which file is the question, which is the solution, or which is the rubric. That ordering is semantically available to the grader from the content and avoids brittle filename rules.

## 2. Normalise students

`extract_submission` derives `student_id` from the top-level filename and fills a `Submission`. Student identity is therefore stable across all inner files of a ZIP. Institutions that require roster identifiers should place the identifier in the top-level filename before upload.

## 3. Build prose and code blobs

`text_blob()` strips embedded Verilog from each PDF and concatenates the remaining prose. `code_blob()` concatenates `.py` and `.v` members and any `module … endmodule` blocks recovered from PDF text. Empty modalities remain empty rather than removing the student from the cohort.

## 4. Embed and screen

`embed_texts` truncates each nonempty input, obtains feature-extraction output, mean-pools token vectors when necessary, and supplies zero vectors for empty inputs after the embedding dimension is known. `internal_plagiarism` computes independent cosine matrices for prose and code and scans only the upper triangle.

![Dual embeddings](assets/figures/fig-dual-embedding.png)

For normalised vectors, cosine similarity is

$$
\operatorname{sim}(x,y)=\frac{x^{\mathsf T}y}{\lVert x\rVert_2\lVert y\rVert_2}.
$$

The complete matrix is still quadratic in cohort size, but the operation is a fast local matrix calculation after only linear many embedding calls. The model grader is never called pairwise.

## 5. Assemble one grading prompt per student

The prompt contains the full reference block, all available prose and source for one student, notes identifying figure pages, and only text-similarity values at or above `SIM_REPORT_THRESHOLD`. Omitting unremarkable scores prevents a 200-student cohort from adding 199 mostly useless lines to every prompt.

![Prompt economy](assets/figures/fig-prompt-economy-api.png)

## 6. Generate with retry and fallback

The primary and fallback models are tried in order. Rate or quota messages trigger linear sleep-and-retry behaviour. Other failures move directly to the next model. If both fail, the function returns an explicit error string rather than raising out of the grading loop.

![Model fallback](assets/figures/fig-model-fallback.png)

## 7. Parse and accumulate

The parser looks for `TOTAL:` and bullet lines under `BREAKDOWN:`. If the model violates the contract, the raw beginning of its answer is retained as the reason. This is intentionally lossy but observable: a malformed result does not silently disappear.

![Response parser](assets/figures/fig-response-parser.png)

The worker converts each flagged pair into a student-centric string, appends a row, and increments `done`. Once all rows exist, `stage` becomes `complete` and the report endpoint can stream the CSV.

![CSV report](assets/figures/fig-csv-report.png)

# Security, Privacy, and Operational Boundaries

## Token handling

The repository does not ship with a Hugging Face token. The caller supplies one per run. The service does not write it to disk or the job record. A public deployment must use HTTPS because the token travels in the request body. Operators should also configure upload-size limits and authentication at the reverse proxy if the service is exposed beyond a trusted group.

![Credential flow](assets/figures/fig-credential-flow.png)

## Student data

The current implementation buffers uploads in memory and stores extracted results in process memory until restart. It does not persist submissions. That minimises storage but does not itself constitute an institutional privacy policy. Before using real coursework, instructors should determine where the service runs, which inference provider receives the text, how long logs are kept, and whether student consent or an approved data-processing agreement is required.

## No source execution

The service reads code but never runs it. This avoids executing untrusted student programs, but it also means that functional correctness is inferred from the submitted source and report rather than established by tests. A later sandboxed execution subsystem should be isolated from the web process and governed by strict resource limits.

## No automatic misconduct finding

Similarity thresholds create review candidates. They do not establish copying, intent, or culpability. The CSV should be treated as a triage document. An instructor must inspect the actual pair, the assignment's constrained solution space, shared templates, and allowed collaboration before acting.

# Scaling and Productionisation

![Scaling](assets/figures/fig-api-scaling.png)

The implementation performs approximately one extraction per uploaded PDF, one prose embedding and one code embedding per student when the corresponding modality exists, one local pairwise matrix per modality, and one grading completion per student. In practical free-tier runs, the grading completions dominate elapsed time.

For a single instructor testing on Colab or a workstation, the process-local architecture is appropriate. Production scale requires several changes:

1. Replace `BackgroundTasks` with a durable queue.
2. Store jobs and rows outside the worker process.
3. Stream or spool large uploads rather than retaining every byte in memory.
4. Add authenticated tenancy and quotas.
5. Record model, prompt, configuration, and software versions with each report.
6. Add idempotency keys so repeated client requests do not duplicate jobs.
7. Separate public-web search from core grading infrastructure.
8. Add a calibration store for assignment-specific thresholds.

![Failure containment](assets/figures/fig-failure-containment.png)

# Repository Layout

![Repository layout](assets/figures/fig-api-repo-layout.png)

```text
AutoGrade-API/
├── README.md
├── AutoGrade_API_Tester.ipynb
├── AutoGrade_Colab.ipynb
├── Dockerfile
├── main.py
├── requirements.txt
├── autograde/
│   ├── __init__.py
│   ├── api.py
│   ├── pipeline.py
│   └── ui.py
├── scripts/
│   ├── __init__.py
│   └── external_plagiarism.py
└── assets/
    └── figures/
```

There is no separate PDF or LaTeX whitepaper. This README is the canonical documentation and all figures render inline on GitHub.


---

# Assessment at Cohort Scale

## Why the problem is not simple answer matching

A university assignment is rarely a single-output computation. Even when the final numerical answer is unique, the route to it may be non-unique. A functional-analysis proof can proceed through the Uniform Boundedness Principle or through the Closed Graph Theorem. A T-network transimpedance may be derived by nodal analysis, current flow, a test source, or branch-current equations. A Verilog arbiter may use a rotating mask, a pointer and circular scan, or an explicit state machine. A robust grader must therefore assess fulfilment of criteria rather than resemblance to one canonical derivation.

Manual grading handles this diversity naturally when the cohort is small. At scale, however, three effects become prominent. First, the time cost grows essentially linearly in the number of scripts. Second, marker fatigue introduces order effects: the fortieth correct proof is not read with the same patience as the first. Third, plagiarism review creates a separate pairwise burden, because suspicious similarity is a relationship between submissions rather than a property of one script.


![Division of labour. The system performs repetitive evidence processing; the examiner retains academic authority.](assets/figures/fig-division.png)

*Division of labour. The system performs repetitive evidence processing; the examiner retains academic authority.*


## Design principles

The design is governed by the principles in the following table. These are not aspirational slogans. Each one corresponds to a concrete implementation choice.


| **Principle**           | Meaning                                               | Implementation consequence                                                                       |
|:------------------------|:------------------------------------------------------|:-------------------------------------------------------------------------------------------------|
| **Rubric fidelity**     | Marks come from instructor criteria, not model taste. | The complete rubric is inserted into every grading prompt and marks are requested per criterion. |
| **Method agnosticism**  | Correct alternatives must not be penalised.           | The prompt explicitly awards full credit to valid methods absent from the model solution.        |
| **Declared limits**     | The system must not fabricate competence.             | Figure-like pages are flagged and plagiarism signals are advisory.                               |
| **Heterogeneous input** | Students need not follow one packaging convention.    | PDFs and ZIPs are normalised into a common submission object.                                    |
| **Auditability**        | The instructor must see why a mark was proposed.      | Output includes criterion-level reasoning rather than a bare score.                              |
| **Scale awareness**     | Expensive inference must not be used for every pair.  | Embeddings provide a cheap cohort-wide pre-filter before human review.                           |

Design principles and their operational consequences.


> **Design principle**  
> The normative hierarchy The question defines the task. The rubric defines how achievement is rewarded. The model solution is evidence of one valid route, not a complete taxonomy of all valid routes. The language model is an evaluator of evidence against the rubric, not an author of the assessment standard.


## What the system promises and what it does not

The system promises a structured first pass: extracted content, similarity measurements, rubric-linked marks, and explicit review flags. It does not promise perfect optical recognition, runtime verification of programs, or misconduct findings. It also does not promise that a language model’s interpretation is final. The intended workflow is asymmetric: easy and clearly correct cases are accelerated; ambiguous cases receive more human attention, not less.

---

# End-to-End Workflow

## The two-upload contract

The instructor interacts with the system twice. The first upload carries the assessment definition: question, model solution, and rubric. These may be one combined document or up to three separate files. The second upload carries student submissions. Each top-level file represents one student and may be a PDF or a ZIP containing reports and source files.

This separation is central. Reference material is shared across all students; submissions are individual evidence bundles. Mixing the two would make file identity ambiguous and would complicate both the service’s data structures and the API’s multipart contract.


![The two-upload interaction model used by both the service and the API.](assets/figures/fig-twoupload.png)

*The two-upload interaction model used by both the service and the API.*


## Four processing phases

The workflow has four principal phases and one optional phase.

1.  **Extract and normalise.** Read PDFs, inspect page objects, unpack ZIPs, identify code files, and construct one record per student.

2.  **Analyse the cohort.** Create separate prose and code representations and compute pairwise similarity.

3.  **Grade independently.** Present each student, the common reference block, and a compact similarity context to the grader.

4.  **Report.** Parse the structured response and assemble a CSV.

5.  **Optional external search.** Search selected distinctive phrases against public web sources for instructor review.


![Conceptual end-to-end pipeline.](assets/figures/fig-pipeline.png)

*Conceptual end-to-end pipeline.*


## Core data contract

After normalisation, every student is represented by the same conceptual structure, regardless of the original packaging: $$S_i = \bigl(\text{id}_i,\; \mathcal{P}_i,\; \mathcal{C}_i\bigr),$$ where $\mathcal{P}_i$ is a list of extracted PDF records and $\mathcal{C}_i$ is a mapping from source filenames to source text. Each PDF record contains its filename, extracted text, and a set of figure-like page numbers.

The reference materials are folded into a single labelled text block: $$R = \bigoplus_{k=1}^{m} \left(\text{filename}_k \oplus \text{text}_k\right),
\qquad 1\le m\le 3.$$ The delimiter preserves provenance without requiring the system to infer which file is the rubric and which is the model solution.

---

# Ingestion and Normalisation

## Accepted submission shapes

A batch may legitimately mix the following forms:

1.  one PDF containing report and code;

2.  one ZIP containing a report PDF and a separate source file;

3.  source only, stored inside a ZIP;

4.  code printed to PDF without a separate report;

5.  report only.

The two-hundred-student Verilog stress corpus was deliberately constructed to cover all five shapes.


![Heterogeneous submission shapes converge to one internal representation.](assets/figures/fig-normalise.png)

*Heterogeneous submission shapes converge to one internal representation.*


## Student identity

The student identifier is derived from the top-level filename by removing the final extension. This makes the upload package the unit of identity. An archive `Student_041.zip` containing nested files remains one submission, while its internal filenames retain provenance in the extracted record.

This convention is predictable but places one responsibility on the instructor: top-level filenames should be unique and meaningful. If an LMS exports anonymous identifiers, those identifiers should remain in the filenames until after grading so that the CSV can be joined back to the roster safely.

## Archive handling

ZIP members are processed in sorted order. Directories are skipped. PDFs are extracted; `.py` and `.v` files are decoded with replacement for malformed bytes; unknown members are ignored rather than causing the entire batch to fail. This tolerant policy reflects real student archives, which often contain a README, operating-system metadata, or editor artefacts.

``` python
def extract_submission(name, content):
    student_id = remove_final_extension(name)
    submission = Submission(student_id)

    if name.endswith(".pdf"):
        submission.add_pdf(read_pdf(content))
    elif name.endswith(".zip"):
        for member in sorted(zip_members(content)):
            if member.endswith(".pdf"):
                submission.add_pdf(read_pdf(member.bytes))
            elif member.endswith((".py", ".v")):
                submission.add_source(member.name, decode(member.bytes))
    return submission
```

## Why no rigid manifest is required

A formal manifest would make parsing easier but impose friction on every instructor and student. The system instead uses extensions and structural delimiters for the small set of supported artefacts. This is appropriate for a proof-of-concept academic tool. A production LMS integration could add a manifest after ingestion, without changing the grading logic.

---

# PDF Extraction and Figure Awareness

## Text layers and page objects

PDF is a page-description format, not a semantic document format. A page may contain font glyphs, straight lines, vector curves, and embedded raster images. Text extraction recovers only the glyph stream and its inferred reading order. A circuit, graph, or hand-drawn annotation may therefore be visually central and textually absent.


![The extraction layer separates recoverable text from page objects that require visual review.](assets/figures/fig-pdfobjects.png)

*The extraction layer separates recoverable text from page objects that require visual review.*


## The figure-page heuristic

The notebook and API use `pdfplumber`. For each page they extract text and inspect two object collections: `page.curves` and `page.images`. A page is flagged when it contains at least one vector curve or any embedded raster image.

$$F(p)=
\begin{cases}
1, & \#\mathrm{curves}(p)\ge \tau_c \;\lor\; \#\mathrm{images}(p)>0,\\
0, & \text{otherwise},
\end{cases}
\qquad \tau_c=1.
\label{eq:figureflag}$$

The heuristic is intentionally asymmetric. A false positive sends a page to human review; a false negative may cause relevant visual evidence to be ignored. It is therefore rational to prefer sensitivity over precision at this stage.


![Figure-aware page routing. The system flags rather than interprets.](assets/figures/fig-figureroute.png)

*Figure-aware page routing. The system flags rather than interprets.*


## Why equations generally remain on the text path

TeX mathematical pages contain fraction rules, radical bars, matrix lines, and delimiter glyphs. These are typically represented as straight segments or font outlines rather than page-level curve objects. Dense mathematical derivations therefore remain unflagged in the tested corpus, while circuit drawings and embedded plots are flagged.

The distinction is empirical, not a theorem about all PDF generators. A plotting package may convert axes and curves in unexpected ways; a scanned equation page is an image and will be flagged; a vector diagram constructed only from straight segments may evade curve counting. The correct interpretation of the flag is therefore *likely visual evidence*, not *proven diagram*.

## Failure modes and mitigation


| **Failure mode**                      | Effect                                  | Required response                                              |
|:--------------------------------------|:----------------------------------------|:---------------------------------------------------------------|
| **Scanned handwriting**               | Little or no text extracted             | Mark manually or add a trusted OCR/vision stage.               |
| **Vector figure with no curves**      | May not be flagged                      | Inspect assignments known to require diagrams.                 |
| **Plot on an otherwise textual page** | Page is flagged although text is usable | Grade extracted text and review the figure if rubric-relevant. |
| **Broken reading order**              | Equations or columns may be interleaved | Check previews; repair source PDF or grade manually.           |
| **Password-protected PDF**            | Parser fails                            | Ask for an unlocked submission.                                |

PDF extraction failure modes.


> **Important limitation**  
> A figure flag is not a grading decision The flag only states that the text extraction may be incomplete. It neither awards nor removes marks. The grading prompt is instructed to state that flagged pages could not be evaluated, preserving an audit trail for the instructor.

---

# Separating Prose and Source Code

## Why one similarity model is insufficient

Natural-language solutions and program source have different invariances. A prose similarity model should treat paraphrases as close. A code similarity model should tolerate renamed variables, formatting changes, and superficial syntax while preserving structural relationships. Applying one representation to both creates systematic errors.

## Conservative embedded-code extraction

When code is pasted into a PDF, the service extracts only structurally unambiguous Verilog blocks using the regular expression `module...endmodule`. Python is not inferred from report text. Mathematical writing contains many patterns that resemble Python: $f(x)=x^2$, function names, indentation in aligned derivations, and parenthesised expressions. Aggressive inference would route proofs into a code encoder and corrupt both plagiarism analysis and grading context.


![Conservative separation of embedded Verilog from report prose.](assets/figures/fig-codesplit.png)

*Conservative separation of embedded Verilog from report prose.*


## What happens to Python pasted into a report

It remains in the prose stream. This is not ideal for code-structure comparison, but it is safer than misclassifying mathematics. Verbatim copying is still detectable through text similarity. In assignments where Python code structure is central, instructors should require a separate `.py` file inside each student’s ZIP.

## Language extension

Additional languages can be supported when they possess reliable compilation-unit boundaries. Examples include `class...` structures in Java only if parsed with a real grammar, or fenced code blocks when the PDF source reliably preserves delimiters. The guiding rule is to prefer a false negative in language classification over a false positive that contaminates an entire proof.

---

# Internal Similarity at Cohort Scale

## Mean-pooled embeddings

For a tokenised document with hidden states $h_1,\ldots,h_L\in\mathbb{R}^d$ and attention mask $m_i\in\{0,1\}$, the service computes a masked mean: $$\bar h = \frac{\sum_{i=1}^{L}m_i h_i}{\sum_{i=1}^{L}m_i}.
\label{eq:meanpool}$$ The prose path uses the MiniLM sentence-embedding model; the code path uses UniXcoder. The complete model identifiers are `all-MiniLM-L6-v2` and `unixcoder-base`, respectively. The notebook downloads them into the Colab runtime and uses a GPU when available. The API reaches the corresponding models through Hugging Face inference.

## Cosine similarity

For submission vectors $u_i$ and $u_j$, the cohort comparison is $$\mathrm{sim}(i,j)=\frac{u_i^\top u_j}{\lVert u_i\rVert_2\lVert u_j\rVert_2}.
\label{eq:cosine}$$ Only the upper triangle is scanned, because the matrix is symmetric and the diagonal is trivial.


![Separate representation paths for prose and source code.](assets/figures/fig-dualpath.png)

*Separate representation paths for prose and source code.*


## Heterogeneous submissions and zero vectors

Some students submit only code; others submit only prose. Skipping empty inputs would shorten one embedding matrix and destroy alignment with student indices. The API therefore represents an empty modality by a zero vector after the embedding dimension is known. The notebook tests whether any text or any code exists before constructing the corresponding matrix.

## Pairwise complexity

For $n$ students, the number of unordered pairs is $$N_{\mathrm{pairs}}=\binom{n}{2}=\frac{n(n-1)}{2}.$$ At $n=200$, this is 19,900 pairs. Computing cosine similarities over fixed-dimensional vectors is inexpensive compared with asking a generative model to adjudicate every pair. Embeddings therefore serve as a pre-filter, not as a misconduct judge.


![Illustrative cohort similarity matrix.](assets/figures/fig-simmatrix.png)

*Illustrative cohort similarity matrix.*


## Thresholds

The reference API uses a prose flag threshold of 0.85 and a code flag threshold of 0.80. A lower code threshold reflects the fact that constrained programming tasks naturally produce structurally similar solutions. The notebook reports these thresholds visibly so that they can be calibrated for a new course.


![Qualitative threshold trade-off. Raising the threshold reduces review load but increases false negatives.](assets/figures/fig-threshold.png)

*Qualitative threshold trade-off. Raising the threshold reduces review load but increases false negatives.*


> **Human review requirement**  
> Similarity is evidence, not a verdict A high score may arise from copying, collaboration, a common tutor, standard theorem wording, or a tightly constrained specification. The system reports the measurement and the kind of representation that produced it. An instructor reviews context and policy.

---

# Rubric-Aware Grading

## Prompt composition

Each student is graded independently. The prompt contains the common reference block, the student’s extracted text and code, any figure-page notes, and similarity context. The instructions impose a fixed response structure so that the result can be parsed into marks and reasons.


![Assembly of one rubric-aware grading request.](assets/figures/fig-promptassembly.png)

*Assembly of one rubric-aware grading request.*


## Why the rubric is primary

A model solution is necessarily incomplete as a catalogue of valid reasoning. The analogue-electronics example below admits five distinct derivations. The functional-analysis example admits several theorem chains. If the grader were instructed to match the model solution, it would systematically punish originality. The prompt therefore makes a direct distinction:

> The student may use a correct method not in the model solution; award full marks if valid.

The model solution remains useful as a source of expected intermediate results, notation, and proof obligations. The rubric defines how those obligations translate to marks.

## Structured response contract

The requested response has four sections: student identifier, total, criterion breakdown, and plagiarism/notes fields. The parser extracts `TOTAL:` and all bullet lines under `BREAKDOWN:`. If the model deviates, the first part of the raw response is preserved rather than returning an empty record.

```
STUDENT: <student_id>
TOTAL: <marks>/<max_marks>
BREAKDOWN:
- <criterion>: <marks> - <reasoning>
...
PLAGIARISM: <NONE or FLAGGED - details>
NOTES: <additional observations>
```

## A criterion-level grading model

Let a rubric contain criteria $C_1,\ldots,C_K$ with maximum marks $w_k$. The proposed score is $$M(S_i;R)=\sum_{k=1}^{K} m_{ik},\qquad 0\le m_{ik}\le w_k.$$ The essential output is not only $M$, but the vector $(m_{i1},\ldots,m_{iK})$ and its reasons. This allows the instructor to detect a plausible total built from implausible components.

## Prompt economy in the API

The notebook’s direct implementation includes the full text-similarity row in each prompt. The API improves prompt economy by including only scores at or above a reporting threshold. For a two-hundred-student cohort, this removes nearly two hundred low-information lines from most prompts. The principle is general: the grader should receive actionable context, not every intermediate number produced by the pipeline.

---

# Plagiarism Screening as a Review Aid

## Internal and external questions differ

Internal similarity asks whether two members of the current cohort are unusually close. External search asks whether distinctive wording appears on a public source. The first is naturally cohort-wide and matrix-based. The second is slow, rate-limited, and institutionally sensitive. The notebook includes both; the API keeps external search as a separate script so that it does not dominate the grading job.


![Two distinct plagiarism-screening paths converge only at human review.](assets/figures/fig-plagpaths.png)

*Two distinct plagiarism-screening paths converge only at human review.*


## Distinctive phrase selection

The external checker splits text into rough sentences, excludes short or symbol-heavy lines, sorts by length, and searches a small number of candidate phrases. A sliding window then verifies that a substantial consecutive span appears in the retrieved page. This is a candidate generator, not a plagiarism detector in the legal or academic-policy sense.

## Canonical language

Mathematics and programming contain legitimate common language: theorem statements, standard definitions, API boilerplate, module headers, and conventional proof phrases. A literal match may therefore be expected. The more constrained the task, the more likely independent work converges. This is especially important in Verilog, where interface names and handshake logic may be fixed by the question.


![Escalation from measurement to institutional decision. The final transition is never automated.](assets/figures/fig-plagescalation.png)

*Escalation from measurement to institutional decision. The final transition is never automated.*

---

# Reporting and Auditability

## CSV schema

The output contains five columns: student identifier, marks, criterion-linked reason, internal plagiarism, and external plagiarism. This deliberately compact schema is easy to open in Excel or Google Sheets and easy to join with an LMS export.


| **Column**              | Meaning                                                                  |
|:------------------------|:-------------------------------------------------------------------------|
| **Student**             | Identifier derived from the top-level submission filename.               |
| **Marks**               | Parsed total in the model’s `earned/max` form.                           |
| **Reason**              | Semicolon-separated criterion-level reasoning.                           |
| **Internal Plagiarism** | Peer identifiers, similarity scores, and modality for thresholded pairs. |
| **External Plagiarism** | Candidate public-source matches or a not-checked/none marker.            |

Report columns.


![Assembly of the final report.](assets/figures/fig-reportassembly.png)

*Assembly of the final report.*


## Why reasoning is retained

A score without reasoning is difficult to audit and easy to over-trust. Criterion-level reasons allow the instructor to sample the output intelligently: inspect all low scores, all plagiarism flags, all figure-page notes, and a random sample of high scores. This turns the assistant into a triage mechanism rather than an opaque oracle.

## Recommended review procedure

A practical review order is:

1.  inspect all parser failures and blank extractions;

2.  inspect all figure-page notes where diagrams carry marks;

3.  inspect all similarity candidates, especially shared unusual mistakes;

4.  inspect all marks near grade boundaries;

5.  inspect a random sample from each score band;

6.  correct the CSV before importing marks into the official system.

---

# Cross-Disciplinary Examples

## Why examples matter

The system is only as general as the forms of evidence it can preserve and the rubrics it can apply. The examples below deliberately span derivations, proofs, essays, hardware description, and Python code. They also illustrate why method agnosticism and modality-aware similarity are essential.


![Six subject families used to exercise the workflow.](assets/figures/fig-subjects.png)

*Six subject families used to exercise the workflow.*


## Sparse optimisation: deriving ISTA

The task asks students to derive the Iterative Soft Thresholding Algorithm for $$\min_x \frac12\lVert Ax-b\rVert_2^2+\lambda\lVert x\rVert_1.$$ Several routes can deserve full credit: majorisation-minimisation, proximal-gradient reasoning, or an iteratively reweighted formulation if it is completed correctly and linked to the requested update. The rubric should allocate marks to the surrogate or proximal construction, the thresholding operation, and the final iteration. A student who writes Orthogonal Matching Pursuit has solved a different sparse approximation problem and should not receive method credit merely because the topic is sparse recovery.

This example tests whether the grader distinguishes a valid alternative from an adjacent but incorrect algorithm. It also tests partial credit: a student may construct the quadratic upper bound but fail to derive the soft-threshold operator.

## Analogue electronics: equivalent T-network reasoning

An ideal operational amplifier with a feedback T-network leads to $$\frac{v_o}{i_{in}}=-\left(R_1+R_2+\frac{R_1R_2}{R_3}\right).$$ The same result can be reached by nodal analysis, current flow, feedback-network reduction, a test-source method, or branch-current equations. A rubric based only on one solution would be brittle. A criterion-based rubric can instead reward virtual-ground recognition, correct conservation laws, the intermediate node relation, and the final sign and expression.

This subject also exposes the figure limitation. If the circuit diagram is essential and appears only as an image, the page should be reviewed manually. The surrounding derivation remains usable.

## Verilog: parameterised round-robin packet arbiter

The Verilog assignment requires a synthesizable parameterised arbiter with handshake stability, timeout handling, fairness, one-hot grants, and protection against repeatedly accepting a continuously asserted request. Correct architectures include pointer plus circular scan, rotating masks, token-ring designs, and explicit state machines.

Submissions may contain a report and source in one PDF, a PDF plus `.v` in a ZIP, source only, code printed to PDF, or report only. This example therefore exercises every ingestion shape. It also requires separate code similarity: two honest solutions may share the prescribed module interface, while copied code may disguise itself through identifier renaming and formatting.


| **Criterion**                  | Evidence                                                            | Typical marks |
|:-------------------------------|:--------------------------------------------------------------------|:--------------|
| **Round-robin correctness**    | Search begins after the previous completed or timed-out transaction | 5             |
| **Handshake stability**        | Grant and output data remain stable under backpressure              | 4             |
| **Timeout**                    | Correct count, cancellation, one-cycle error indication             | 4             |
| **Persistent request**         | No duplicate acceptance before deassertion and reassertion          | 3             |
| **Parameterisation**           | Works for arbitrary supported $N$ and data width                    | 3             |
| **Synthesizability and reset** | No latches, well-defined synchronous reset, valid indexing          | 3             |
| **Explanation/report**         | Fairness and edge cases explained                                   | 3             |

Illustrative Verilog rubric dimensions.


## Philosophy of AI: inevitable hallucination

The question considers an AGI trained on a finite past and forced to give a definite answer to every admissible query. Correct solutions may use a branching-continuation argument over computable environments, a diagonal construction, or a Bayesian non-identifiability argument if the assumptions are stated carefully. Gödel, Tarski, and Löb can strengthen the account of formal self-limitation, but citing them without connecting them to the forced-answering theorem is not a proof.

This example tests long-form reasoning, assumption control, and the difference between a complete but invalid argument and an incomplete but promising one. Similarity signals require caution because formal theorem statements are naturally shared across students and public sources.

## Functional analysis: weak continuity and boundedness

Let $X,Y$ be Banach spaces and $T:X\to Y$ linear. Suppose $y^*\circ T\in X^*$ for every $y^*\in Y^*$. Students can prove boundedness through Uniform Boundedness plus Hahn–Banach, through the Closed Graph Theorem plus separation of points, or through an induced dual-operator formulation. Mixing two approaches can also produce circular reasoning, for example assuming the boundedness needed to define an adjoint and then using the adjoint to prove boundedness.

The rubric should reward the theorem hypotheses, the point-separating step, and the final boundedness conclusion. This subject is a strong test of whether the grader follows logical dependencies rather than keyword counting.

## Python and AI: winner determination

In a combinatorial auction, students solve the winner-determination problem using either direct branch-and-bound or a self-written mixed-integer linear programming route. Pre-existing optimisation packages are prohibited. A complete submission may be a Python file plus report, a notebook plus report, or a combined PDF.

The key distinction is exactness. Greedy selection may produce a feasible allocation but does not solve the problem to optimality. A direct exhaustive search is exact but inefficient and should lose efficiency marks rather than correctness marks on small instances. A MILP-labelled solution that never solves LP relaxations is not genuinely the requested MILP route. This example tests both code reading and algorithmic claims in the report.

## Cross-domain summary


| **Subject**              | Primary evidence            | Alternative methods                      | Principal risk                               |
|:-------------------------|:----------------------------|:-----------------------------------------|:---------------------------------------------|
| **Subject**              | Primary evidence            | Alternative methods                      | Principal risk                               |
| **ISTA**                 | Mathematical derivation     | MM, proximal, reweighted formulations    | Adjacent algorithm mistaken for solution     |
| **Electronics**          | Equations plus circuit      | Five equivalent circuit-analysis routes  | Diagram omitted by text extraction           |
| **Verilog**              | Source plus explanation     | Multiple RTL architectures               | Honest structural convergence vs copying     |
| **AI philosophy**        | Formal prose proof          | Computability, diagonal, Bayesian routes | Famous theorem names without valid inference |
| **Functional analysis**  | Theorem-based proof         | UBP, closed graph, dual operator         | Circular theorem use                         |
| **Winner determination** | Python/notebook plus report | Direct B&B or self-written MILP          | Heuristic presented as exact                 |

What each subject contributes to system validation.

---

# Evaluation and Calibration

## Known-answer synthetic cohorts

A useful evaluation set must include more than correct and incorrect extremes. For each assignment, construct submissions spanning the rubric: complete alternative methods, correct results with minor sign errors, incomplete setups, polished but invalid arguments, irrelevant methods, missing reports, missing code, and unreadable or empty artefacts. The expected mark band should be established before running the assistant.

## The two-hundred-submission stress case

The Verilog corpus contains two hundred synthetic students balanced across five packaging forms. Within each form, the logical quality ranges from fully correct through edge-case failures to incomplete or unsynthesizable code. This corpus tests extraction, archive handling, modality separation, pairwise scale, and report generation independently of real student data.


![Balanced packaging distribution in the two-hundred-student Verilog stress corpus.](assets/figures/fig-200formats.png)

*Balanced packaging distribution in the two-hundred-student Verilog stress corpus.*


## Evaluation dimensions


| **Dimension**                 | Measurement                                        | Failure signal                             |
|:------------------------------|:---------------------------------------------------|:-------------------------------------------|
| **Extraction coverage**       | Non-empty expected reports; source files captured  | Blank or truncated evidence                |
| **Rubric fidelity**           | Agreement with criterion-level expected marks      | Correct total for wrong reasons            |
| **Alternative-method credit** | Full marks on valid non-reference solutions        | Penalisation for divergence                |
| **Partial-credit ordering**   | Monotonicity across increasingly complete attempts | Incomplete answer outranks correct one     |
| **Similarity ranking**        | Deliberate near-duplicates appear near top         | Flags dominated by ordinary shared wording |
| **Packaging robustness**      | Equal treatment across file shapes                 | Score depends on PDF vs ZIP packaging      |
| **Operational stability**     | Cohort completes and report downloads              | Silent stalled jobs or missing rows        |

Recommended evaluation dimensions.


## Runtime scaling

Embedding work is approximately linear in the number of submissions, while matrix construction and upper-triangle scanning are quadratic. Grading is linear in cohort size but dominated by network latency and rate limits.


![Qualitative scaling of principal stages. Absolute runtime depends on model service and document size.](assets/figures/fig-scaling.png)

*Qualitative scaling of principal stages. Absolute runtime depends on model service and document size.*


## Calibration rather than blind acceptance

Thresholds and prompt instructions should be calibrated on known-answer submissions from the target course. A theorem-heavy mathematics course and a constrained RTL course have different legitimate similarity baselines. The correct workflow is to inspect score distributions, review false positives and false negatives, and document course-specific settings before marking real students.

## Sampling audit

Even after calibration, a human sampling audit is required. Stratify by score band and by flag status. A minimum audit should include every low-confidence case and a random sample of unflagged high-scoring work. The goal is not only to catch errors, but to detect systematic bias: for example, undervaluing terse proofs or overvaluing verbose reports.

---

# Rubric Engineering

## A rubric is executable policy

The assistant can only be as consistent as the rubric. Vague phrases such as “good explanation” invite model discretion. Better criteria identify observable evidence and bounded marks. For example, “correctly holds grant and output data stable until `out_valid && out_ready`” is more reliable than “good handshake design.”

## Method-neutral criteria

Where multiple solution paths exist, criteria should be stated at the level of obligations rather than techniques. For the T-network problem, “correct conservation law leading to the central-node relation” accommodates nodal and branch-current solutions. For functional analysis, “establishes a closed graph or an equivalent uniform bound under the correct hypotheses” accommodates distinct theorems.


![Transforming a brittle rubric into a method-neutral one.](assets/figures/fig-rubrictransform.png)

*Transforming a brittle rubric into a method-neutral one.*


## Partial credit

A robust rubric defines what incomplete progress is worth. The rubric should distinguish:

- correct assumptions with no derivation;

- correct setup with an algebraic or coding error;

- complete method with a final sign or off-by-one error;

- a complete but invalid argument;

- a solution to a different problem;

- missing required artefacts such as report or source.

These distinctions enable the model to order submissions sensibly and make its reasoning auditable.

## Rubric caps

Caps are useful when a required component is absent. For example, a programming assignment may cap a report-only submission below full marks even if the prose describes a plausible design. A code-only submission may lose explanation marks but should not be capped below the maximum technical-code marks if the rubric permits code to demonstrate all technical criteria.

---

# Governance, Privacy, and Academic Responsibility

## Human-in-the-loop control

The system supports an examiner; it does not assume delegated authority to publish final grades. The human loop has three explicit checkpoints: input validation, review of candidate flags and borderline marks, and approval of the corrected CSV.


![Human control loop from assessment design to official grades.](assets/figures/fig-humanloop.png)

*Human control loop from assessment design to official grades.*


## Privacy

Student filenames should use pseudonymous identifiers. Instructors should understand where model calls are sent and should follow institutional policy for external processing. The notebook’s local extraction and embedding stages still run in a cloud runtime. The API sends extracted text or embedding inputs to Hugging Face inference. A private deployment does not by itself remove third-party model processing unless models are hosted locally.

## Credentials

Tokens must not be committed to public repositories. The academic notebook supplied here does not contain a Hugging Face token. The direct notebook uses Colab’s AI service for grading. API clients should inject tokens at runtime and avoid storing them in source files or logs.

## Misconduct

Similarity is a triage signal. A formal misconduct process normally requires examination of shared errors, drafting history, oral explanation, permitted collaboration rules, and institutional procedure. An automated score is not due process.

## Bias and style

Language models may prefer verbose, conventional, or stylistically polished answers. Rubric-linked criterion grading and method-neutral instructions reduce this risk but do not eliminate it. Terse Soviet-style mathematical proofs, non-native English, and unusual but valid coding styles should be included in calibration sets.


| **Risk**                         | Technical control                  | Human control                   |
|:---------------------------------|:-----------------------------------|:--------------------------------|
| **Blank extraction**             | Character counts and previews      | Stop run and repair input       |
| **Misread figure**               | Page-object flag                   | Manual visual inspection        |
| **Alternative method penalised** | Explicit method-agnostic prompt    | Review unexpected low marks     |
| **Similarity false positive**    | Separate modalities and thresholds | Contextual misconduct review    |
| **Model formatting failure**     | Fallback parser retains raw text   | Inspect malformed rows          |
| **Credential leakage**           | Per-request or runtime token       | Never commit tokens; use HTTPS  |
| **Grade bias**                   | Criterion-level reasons            | Stratified audit and correction |

Risk-control matrix.

---

# Limitations and Failure Boundaries

## Figures are detected, not understood

The present design does not reliably grade hand-drawn circuits, geometric constructions, plots, or annotations. It localises likely figure pages so that the instructor knows which submissions require visual inspection. A future vision stage should preserve this conservative contract: uncertainty must remain explicit.

## Code is read, not executed

Neither the service nor the API runs untrusted student code. Consequently, runtime failures, synthesis errors, timing violations, and numerical corner cases may be missed. Secure execution requires isolation, language-specific toolchains, time and memory limits, and a test specification. That is a distinct subsystem, not a safe one-line extension.

## Model availability

The notebook depends on Colab services and downloadable transformer models. The API depends on Hugging Face models and free-tier availability. Model identifiers, access policies, and rate limits can change. Operational instructions should therefore be versioned with the repository, and failures should be visible rather than silently replaced by empty marks.

## PDF is not a universal submission format

Scanned handwriting, unusual fonts, multi-column reading order, and corrupted text layers remain difficult. The simplest mitigation is procedural: require digitally generated PDFs for assignments intended for automated first-pass grading, while preserving a manual channel for exceptions.

## The grading theorem is not correctness

A language model can construct plausible but wrong reasoning. The system’s value lies in consistency, structured evidence, and triage, not a guarantee of truth. The final grade remains an instructor decision.

---

# Extensions and Research Directions

## Multimodal evidence

A trustworthy vision extension would crop flagged pages, preserve page numbers, and return structured observations with confidence rather than unconstrained descriptions. The grading prompt should distinguish text-derived and vision-derived evidence so that an instructor can audit them separately.

## Secure code execution

A future execution layer could compile Verilog, run Python unit tests, or solve hidden optimisation instances inside disposable containers. This would add objective evidence to the rubric. It must be isolated from the grading model and from the host, with resource limits and no network by default.

## Durable job infrastructure

The API can replace its in-memory dictionary with a queue, durable database, and object store. The natural architecture is a thin request service, a job queue, stateless workers, and a report store. Progress events can be streamed rather than polled.

## Calibration models

A research version could compare proposed marks with instructor corrections and learn course-specific calibration without learning the answers themselves. The target would be correction of systematic score bias, not replacement of the rubric.

## LMS integration

The CSV is deliberately generic. Integrations can map student identifiers to LMS records, attach criterion-level comments, and require explicit instructor approval before posting. The approval gate is essential.


![A staged roadmap that preserves explicit human approval.](assets/figures/fig-roadmap.png)

*A staged roadmap that preserves explicit human approval.*

---

# Conclusion

AutoGrade demonstrates that a useful grading assistant is primarily an exercise in disciplined system boundaries. The inference call is only one stage. The difficult work lies in preserving heterogeneous evidence, separating source from prose, avoiding quadratic generative comparisons, expressing the rubric as the normative standard, reporting uncertainty, and keeping academic decisions reversible.

The API implementation and tester notebook makes the pipeline visible to instructors and students of educational technology. The API repository shows how the same stages can be isolated behind an asynchronous service contract. Across mathematics, electronics, philosophy, optimisation, and hardware design, the system’s most important property is not that it produces marks quickly. It is that it exposes enough structure for a human examiner to decide whether those marks deserve to be trusted.

---

# Troubleshooting


| **Symptom**                                 | Likely cause                                     | Remedy                                                                      |
|:--------------------------------------------|:-------------------------------------------------|:----------------------------------------------------------------------------|
| **Symptom**                                 | Likely cause                                     | Remedy                                                                      |
| **Material preview is empty**               | Scanned or malformed reference PDF               | Replace with a text PDF or manually paste text.                             |
| **Student has zero PDF text**               | Scanned handwriting or image-only code           | Mark manually or require a digital artefact.                                |
| **Runtime requests restart**                | Binary package update in Colab                   | Restart, then rerun earlier cells in order.                                 |
| **NumPy dtype-size error**                  | Incompatible compiled packages in an old runtime | Start a fresh runtime; install pinned compatible versions before importing. |
| **Similarity matrix missing**               | No text or no code exists in cohort              | This is normal for the absent modality.                                     |
| **Many Verilog pairs flagged**              | Constrained interface and architecture           | Raise threshold only after reviewing known honest examples.                 |
| **Model response malformed**                | Generative output ignored format                 | Inspect raw response; parser preserves a fallback excerpt.                  |
| **API report returns 409**                  | Job is still running                             | Continue polling status.                                                    |
| **API job disappears**                      | Process restarted or different worker answered   | Use one worker or add a shared durable job store.                           |
| **External search yields textbook matches** | Canonical language is common                     | Treat as advisory and apply academic context.                               |

Common failures and remedies.

---

# Reproducibility and Moderation Checklist

## Before grading

1.  The question, model solution, and rubric are final and internally consistent.

2.  The rubric states observable criteria, partial credit, and any missing-component caps.

3.  At least five known-answer submissions have been graded manually for calibration.

4.  Student filenames are unique and pseudonymous.

5.  Required diagrams are identified in advance for manual review.

6.  Institutional policy permits the selected cloud and model services.

## During the run

1.  Reference-material previews contain the expected text.

2.  Every student record reports a plausible count of PDFs and source files.

3.  Empty or figure-heavy submissions are separated for manual marking.

4.  Similarity thresholds and model identifiers are recorded.

5.  Raw model responses are retained until moderation is complete.

## After the run

1.  Every flagged similarity pair has been reviewed by a human.

2.  Every score near a grade boundary has been reviewed.

3.  A stratified random sample of unflagged scripts has been audited.

4.  Corrections are written into the final CSV, not only noted separately.

5.  The approved grade file is stored according to institutional policy.

6.  Tokens, temporary student files, and cloud runtimes are cleared when no longer needed.

---

# Reference Prompt and Rubric Template

## Reference grading instruction

A concise grading instruction should state the hierarchy explicitly:

    Grade strictly according to the rubric, criterion by criterion.
    The model solution is one valid route, not the only route.
    Award full marks for any mathematically or technically valid alternative.
    State when evidence could not be assessed.
    Treat similarity as a review signal, not a misconduct finding.
    Return total marks and a reason for every criterion.

## Generic rubric skeleton

| No. | Criterion                                        | Marks | Partial-credit guidance |
|:----|:-------------------------------------------------|:------|:------------------------|
| 1   | Correct interpretation and assumptions           |       |                         |
| 2   | Valid method or architecture                     |       |                         |
| 3   | Correct intermediate reasoning or implementation |       |                         |
| 4   | Correct final result or behaviour                |       |                         |
| 5   | Explanation, verification, or presentation       |       |                         |

Generic rubric skeleton for use with the system.

## Repository links

- Academic companion: [AutoGrade-Explained](https://github.com/AngshulMajumdar/AutoGrade-Explained)

- Service implementation: [AutoGrade-API](https://github.com/AngshulMajumdar/AutoGrade-API)

---

# References


1. A. Majumdar, *AutoGrade-Explained*, GitHub repository, 2026. [AutoGrade-Explained](https://github.com/AngshulMajumdar/AutoGrade-Explained)

2. A. Majumdar, *AutoGrade-API*, GitHub repository, 2026. [AutoGrade-API](https://github.com/AngshulMajumdar/AutoGrade-API)

3. FastAPI Documentation. <https://fastapi.tiangolo.com/>

4. Hugging Face Hub and Inference Documentation. <https://huggingface.co/docs>

5. `pdfplumber` documentation and source repository. <https://github.com/jsvine/pdfplumber>

6. Sentence Transformers, `all-MiniLM-L6-v2` model card. <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>

7. Microsoft, `unixcoder-base` model card. <https://huggingface.co/microsoft/unixcoder-base>