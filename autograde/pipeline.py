"""
AutoGrade pipeline — core logic.

Pure functions with no FastAPI, Gradio, or notebook dependency. The only
external service is the Hugging Face Inference API, and that dependency is
confined to two functions (`embed_texts`, `llm_generate`), so every other
function in this module is deterministic and trivially unit-testable.

Stage order:
  1. extract_text_from_pdf   PDF bytes      -> text + diagram-page flags
  2. extract_embedded_code   PDF text       -> (prose, [code blocks])
  3. extract_submission      upload         -> Submission
  4. embed_texts             [str]          -> ndarray            (network)
  5. internal_plagiarism     [Submission]   -> flagged pairs
  6. grade_submission        Submission     -> structured marking (network)
  7. external_check          text           -> web matches        (network)
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pdfplumber
from huggingface_hub import InferenceClient
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

TEXT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CODE_EMBED_MODEL = "microsoft/unixcoder-base"

GRADING_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GRADING_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

TEXT_THRESHOLD = 0.85        # cosine >= this flags two prose answers
CODE_THRESHOLD = 0.80        # cosine >= this flags two code answers
SIM_REPORT_THRESHOLD = 0.70  # only scores >= this enter the grading prompt

CURVE_THRESHOLD = 1          # >= this many vector curves => page holds a figure

EMBED_INPUT_CHARS = 2000     # truncation before embedding
GRADING_MAX_TOKENS = 1500


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class Submission:
    """One student's work, however it arrived (loose PDF or ZIP bundle)."""

    student_id: str
    pdf_texts: list = field(default_factory=list)   # [(filename, text, flagged_pages)]
    code_files: dict = field(default_factory=dict)  # {filename: source}

    def text_blob(self) -> str:
        """Prose only, with code stripped out — input to the text embedder."""
        parts = []
        for _, text, _ in self.pdf_texts:
            prose, _ = extract_embedded_code(text)
            parts.append(prose)
        return "\n".join(parts)

    def code_blob(self) -> str:
        """All source, from ZIP members and from inside PDFs — code embedder."""
        parts = list(self.code_files.values())
        for _, text, _ in self.pdf_texts:
            _, embedded = extract_embedded_code(text)
            parts.extend(embedded)
        return "\n".join(parts)

    def flagged_pages(self) -> list:
        return [p for _, _, fl in self.pdf_texts for p in fl]


# --------------------------------------------------------------------------- #
# 1. PDF text extraction + diagram detection
# --------------------------------------------------------------------------- #

def extract_text_from_pdf(pdf_bytes: bytes, curve_threshold: int = CURVE_THRESHOLD):
    """
    Extract text page by page and flag pages that likely carry a figure.

    Detection rests on vector *curve* objects. TeX mathematical typesetting
    emits only straight segments (fraction bars, radical rules, matrix rules);
    a circuit — hand-drawn and scanned, or TikZ — necessarily contains curved
    wire arcs and rounded gate bodies. Counting curves therefore separates the
    two page classes without OCR, rasterisation, or a vision model.

    Returns (full_text, flagged_pages) with 1-based page numbers.
    """
    full_text = ""
    flagged_pages = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            has_figure = len(page.curves) >= curve_threshold or len(page.images) > 0
            if has_figure:
                flagged_pages.append(i)
            full_text += page_text + "\n"

    return full_text.strip(), flagged_pages


# --------------------------------------------------------------------------- #
# 2. Embedded-code extraction
# --------------------------------------------------------------------------- #

_VERILOG_RE = re.compile(r"(module\b.*?endmodule)", re.DOTALL)


def extract_embedded_code(text: str):
    """
    Split structurally unambiguous code out of PDF text.

    Only Verilog is recognised, via the `module ... endmodule` delimiter pair.
    Python is deliberately *not* inferred from prose: mathematical notation
    (`f(x) = ...`, `S(y) = y . T`) matches every naive Python heuristic, and an
    earlier revision misclassified whole functional-analysis proofs as source.
    Code pasted into a PDF still reaches the text-similarity path, so the
    conservative choice costs no detection power.

    Returns (prose_without_code, [code_blocks]).
    """
    code_blocks = _VERILOG_RE.findall(text)
    remaining = _VERILOG_RE.sub("", text)
    return remaining.strip(), code_blocks


# --------------------------------------------------------------------------- #
# 3. Submission and materials parsing
# --------------------------------------------------------------------------- #

def extract_submission(name: str, content: bytes) -> Submission:
    """
    Normalise one uploaded artefact into a Submission.

    Accepts a bare PDF, or a ZIP holding any mix of PDFs and `.py` / `.v`
    sources. Unknown members are ignored rather than rejected, so a stray
    README or build artefact in a student's ZIP does not fail the batch.
    """
    student_id = name.rsplit(".", 1)[0]
    sub = Submission(student_id=student_id)

    lower = name.lower()
    if lower.endswith(".pdf"):
        text, flagged = extract_text_from_pdf(content)
        sub.pdf_texts.append((name, text, flagged))

    elif lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for inner in sorted(z.namelist()):
                if inner.endswith("/"):
                    continue
                data = z.read(inner)
                il = inner.lower()
                if il.endswith(".pdf"):
                    text, flagged = extract_text_from_pdf(data)
                    sub.pdf_texts.append((inner, text, flagged))
                elif il.endswith((".py", ".v")):
                    sub.code_files[inner] = data.decode("utf-8", errors="replace")

    return sub


def parse_materials(materials: dict) -> str:
    """
    Fold the question, solution, and rubric into one reference block.

    `materials` maps filename -> bytes. The instructor may supply these as one
    combined document or as up to three separate ones; the grading prompt does
    not care which, so no structural assumption is imposed here.
    """
    parsed = {}
    for name, content in materials.items():
        lower = name.lower()
        if lower.endswith(".pdf"):
            text, _ = extract_text_from_pdf(content)
            parsed[name] = text
        elif lower.endswith((".txt", ".md")):
            parsed[name] = content.decode("utf-8", errors="replace")
    return "\n\n---\n\n".join(f"=== {n} ===\n{t}" for n, t in parsed.items())


# --------------------------------------------------------------------------- #
# 4. Embeddings (network)
# --------------------------------------------------------------------------- #

def embed_texts(client: InferenceClient, texts: list, model: str) -> np.ndarray:
    """
    Mean-pooled embeddings via HF feature-extraction.

    Empty inputs embed as a zero vector so that row indices stay aligned with
    the submission list — a student who submitted only code must still occupy
    a row in the text-similarity matrix.
    """
    vectors = []
    dim = None
    for t in texts:
        t = (t or "").strip()
        if not t:
            vectors.append(None)
            continue
        emb = np.array(client.feature_extraction(t[:EMBED_INPUT_CHARS], model=model))
        pooled = emb.mean(axis=0) if emb.ndim == 2 else emb
        dim = pooled.shape[0]
        vectors.append(pooled)

    if dim is None:
        return np.zeros((len(texts), 1))
    return np.vstack([v if v is not None else np.zeros(dim) for v in vectors])


# --------------------------------------------------------------------------- #
# 5. Internal plagiarism
# --------------------------------------------------------------------------- #

def pairwise_flags(ids, sim_matrix, threshold, kind):
    """Upper-triangle scan of a similarity matrix into flagged pairs."""
    flags = []
    n = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i][j])
            if score >= threshold:
                flags.append((ids[i], ids[j], round(score, 3), kind))
    return flags


def internal_plagiarism(client, submissions):
    """
    Screen a cohort for copying between students.

    Prose and source are embedded on separate paths with separate thresholds.
    This separation is load-bearing: a sentence embedder scores two identical
    programs with renamed identifiers as *dissimilar*, while a code embedder is
    meaningless on prose. A single-path revision conflated them and produced
    unusable flags.

    Returns (flagged_pairs, text_similarity_matrix, student_ids).
    """
    ids = [s.student_id for s in submissions]
    text_blobs = [s.text_blob() for s in submissions]
    code_blobs = [s.code_blob() for s in submissions]

    has_text = any(t.strip() for t in text_blobs)
    has_code = any(c.strip() for c in code_blobs)

    flagged = []
    text_sim = np.zeros((len(ids), len(ids)))

    if has_text:
        emb = embed_texts(client, text_blobs, TEXT_EMBED_MODEL)
        text_sim = cosine_similarity(emb)
        flagged += pairwise_flags(ids, text_sim, TEXT_THRESHOLD, "text")

    if has_code:
        emb = embed_texts(client, code_blobs, CODE_EMBED_MODEL)
        code_sim = cosine_similarity(emb)
        flagged += pairwise_flags(ids, code_sim, CODE_THRESHOLD, "code")

    return flagged, text_sim, ids


# --------------------------------------------------------------------------- #
# 6. Grading (network)
# --------------------------------------------------------------------------- #

def _similarity_context(idx, ids, text_sim, threshold=SIM_REPORT_THRESHOLD):
    """
    Render only the notable overlaps for one student.

    Emitting the full row would add n-1 lines to every prompt — 199 lines per
    prompt in a 200-student cohort — inflating token cost without adding
    signal, since sub-threshold scores are never actionable.
    """
    lines = []
    for j in range(len(ids)):
        if j == idx:
            continue
        score = round(float(text_sim[idx][j]), 3)
        if score >= threshold:
            lines.append(f"  vs {ids[j]}: {score}")
    return "\n".join(lines) if lines else "  No unusually high similarity detected."


def llm_generate(client, prompt, max_tokens=GRADING_MAX_TOKENS, max_retries=5):
    """
    Chat completion with model fallback and rate-limit backoff.

    The free Inference tier is rate-limited rather than budget-metered, so HTTP
    402/429 means "retry later", not "give up" — the loop sleeps with linear
    backoff instead of dropping the submission. Any other error falls through
    to the secondary model.
    """
    for model in (GRADING_MODEL, GRADING_FALLBACK):
        for attempt in range(max_retries):
            try:
                r = client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    model=model,
                    max_tokens=max_tokens,
                )
                return r.choices[0].message.content
            except Exception as e:
                msg = str(e)
                if any(code in msg for code in ("402", "429")) or "rate" in msg.lower():
                    time.sleep(20 * (attempt + 1))
                else:
                    break
    return "ERROR: all models failed"


GRADING_TEMPLATE = """You are a university grading assistant. Grade the following student submission.

=== REFERENCE MATERIALS (question, solution, rubric) ===
{materials}

=== STUDENT SUBMISSION: {sid} ===
{submission}

=== HIGH SIMILARITY FLAGS WITH OTHER STUDENTS ===
{sim_context}

INSTRUCTIONS:
1. Grade strictly according to the rubric. Award marks per criterion.
2. The student may use a correct method not in the model solution - award full marks if valid.
3. If any diagram pages are flagged above, note that those pages could not be evaluated.
4. Comment on the similarity scores: if any score is unusually high (>0.80), flag it as a
   potential plagiarism concern and explain why it may or may not be coincidental.

Respond in this exact format:
STUDENT: <student_id>
TOTAL: <marks>/<max_marks>
BREAKDOWN:
- <criterion 1>: <marks> - <reasoning>
- <criterion 2>: <marks> - <reasoning>
...
PLAGIARISM: <NONE / FLAGGED - details>
NOTES: <any additional observations>
"""


def grade_submission(client, sub, idx, ids, text_sim, materials_text):
    """Assemble one grading prompt and return the model's raw response."""
    parts = []
    for _, text, flagged in sub.pdf_texts:
        parts.append(text)
        if flagged:
            parts.append(
                f"[NOTE: pages {flagged} likely contain diagrams not captured as text]"
            )
    for fname, code in sub.code_files.items():
        parts.append(f"=== CODE: {fname} ===\n{code}")

    prompt = GRADING_TEMPLATE.format(
        materials=materials_text,
        sid=sub.student_id,
        submission="\n".join(parts),
        sim_context=_similarity_context(idx, ids, text_sim),
    )
    return llm_generate(client, prompt)


def parse_grading_result(result_text: str):
    """
    Recover (marks, reason) from the structured response.

    Falls back to a truncated verbatim copy when the model deviates from the
    requested format, so a malformed response degrades to less-structured
    output rather than an empty row.
    """
    marks = ""
    reason_lines = []
    in_breakdown = False
    for line in result_text.split("\n"):
        s = line.strip()
        if s.startswith("TOTAL:"):
            marks = s.replace("TOTAL:", "").strip()
        elif s.startswith("BREAKDOWN:"):
            in_breakdown = True
        elif s.startswith(("PLAGIARISM:", "NOTES:")):
            in_breakdown = False
        elif in_breakdown and s.startswith("-"):
            reason_lines.append(s.lstrip("- "))
    reason = "; ".join(reason_lines) if reason_lines else result_text[:300]
    return marks, reason


# --------------------------------------------------------------------------- #
# 7. External plagiarism
# --------------------------------------------------------------------------- #

def get_distinctive_phrases(text, min_words=8, max_phrases=5):
    """
    Select prose-heavy candidate phrases for exact-phrase search.

    Lines dense in mathematical symbols are skipped: they neither survive
    search-engine tokenisation nor discriminate between sources.
    """
    candidates = []
    for s in re.split(r"[.\n]", text):
        s = s.strip()
        words = s.split()
        if not words:
            continue
        alpha_ratio = sum(1 for w in words if w[0].isalpha()) / len(words)
        if len(words) >= min_words and alpha_ratio >= 0.5:
            candidates.append(s)
    candidates.sort(key=len, reverse=True)
    return candidates[:max_phrases]


def external_check(text, searcher, fetcher):
    """
    Look for verbatim overlap with public web sources.

    `searcher(query) -> [url]` and `fetcher(url) -> page_text` are injected, so
    the search backend is a substitution rather than an edit. Returns
    [(phrase, url, matched_snippet)]; every hit is advisory.
    """
    hits = []
    for phrase in get_distinctive_phrases(text):
        query = " ".join(phrase.split()[:12])
        for url in searcher(query):
            page = (fetcher(url) or "").lower()
            words = query.lower().split()
            k = min(6, len(words))
            for start in range(len(words) - k + 1):
                snippet = " ".join(words[start:start + k])
                if snippet in page:
                    hits.append((query, url, snippet))
                    break
        time.sleep(1)
    return hits
