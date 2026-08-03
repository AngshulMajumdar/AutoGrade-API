"""
Standalone external-plagiarism pass.

Held apart from the grading run for three reasons. An external-source match is
an institutional-policy matter, decided independently of the mark. The pass is
slow and rate-limited by the search backend, so folding it into grading would
dominate the runtime of a cohort. And its output requires human judgement:
standard theorems, library idioms, and boilerplate legitimately match published
sources, and a match is therefore evidence to examine, never a finding.

Usage:
    python -m scripts.external_plagiarism SUBMISSION.pdf [SUBMISSION.pdf ...]
"""

from __future__ import annotations

import sys

import requests
from bs4 import BeautifulSoup
from googlesearch import search as gsearch

from autograde.pipeline import extract_submission, external_check

PAGE_CHARS = 5000
USER_AGENT = "Mozilla/5.0"


def searcher(query: str, num_results: int = 3):
    """Exact-phrase web search. Returns URLs, or an empty list on failure."""
    try:
        return list(gsearch(f'"{query}"', num_results=num_results, sleep_interval=2))
    except Exception as exc:
        print(f"      search error: {exc}")
        return []


def fetcher(url: str, timeout: int = 10) -> str:
    """Retrieve visible page text, stripped of markup and chrome."""
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:PAGE_CHARS]
    except Exception:
        return ""


def main(paths):
    for path in paths:
        with open(path, "rb") as fh:
            sub = extract_submission(path.split("/")[-1], fh.read())

        text = "\n".join(t for _, t, _ in sub.pdf_texts)
        text += "\n" + "\n".join(sub.code_files.values())

        print(f"\n{sub.student_id}")
        hits = external_check(text, searcher, fetcher)
        if hits:
            print(f"  {len(hits)} candidate match(es) — review required:")
            for phrase, url, _ in hits:
                print(f'    "{phrase[:60]}"')
                print(f'      {url}')
        else:
            print("  no candidate matches")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
