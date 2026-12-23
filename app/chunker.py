"""Sentence-aware chunking with overlap. Each chunk keeps its page numbers and section heading."""

import re

from . import config as C

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Z].{2,80})$")  # e.g. '11.2 Propagation of Sound'
# Unnumbered end-of-chapter sections. The summary is useful; the exercises are only questions
# with no answers, and they look exactly like a student's question, so they would win retrieval
# and push out the chunk that actually holds the answer. We skip them.
SPECIAL_HEAD = re.compile(r"^(What you have learnt|Exercises)$", re.I)
SKIP_SECTIONS = {"exercises"}
MIN_CHUNK_WORDS = 15


def _words(s: str) -> int:
    return len(s.split())


def _units(page_text: str):
    """Yield ('H', heading) or ('P', paragraph). Hard-wrapped lines are joined into paragraphs."""
    para: list[str] = []
    page_text = re.sub(r"\bWhat\s+you\s+have\s+learnt\b", "\nWhat you have learnt\n", page_text)
    for ln in page_text.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if HEAD.match(ln) or SPECIAL_HEAD.match(ln):
            if para:
                yield ("P", " ".join(para))
                para = []
            yield ("H", ln)
        else:
            para.append(ln)
    if para:
        yield ("P", " ".join(para))


def _sentences(paragraph: str, max_words: int):
    for s in SENT.split(paragraph):
        s = s.strip()
        if not s:
            continue
        if _words(s) > max_words:  # bullet lists / formulas with no full stops: hard split by words
            w = s.split()
            for i in range(0, len(w), max_words):
                yield " ".join(w[i : i + max_words])
        else:
            yield s


def chunk_pages(pages, target_words=None, overlap_words=None) -> list[dict]:
    target = target_words or C.CHUNK_WORDS
    overlap = C.OVERLAP_WORDS if overlap_words is None else overlap_words
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[tuple[str, int]] = []  # (sentence, page number)

    def buf_text() -> str:
        return " ".join(s for s, _ in buf)

    def flush(carry_overlap: bool):
        nonlocal buf
        text = buf_text().strip()
        if _words(text) >= MIN_CHUNK_WORDS and section.lower() not in SKIP_SECTIONS:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({pg for _, pg in buf}),
                    "section": section,
                }
            )
        if not carry_overlap:
            buf = []
            return
        # carry the last few sentences forward so an idea on a boundary appears in both chunks
        tail, n = [], 0
        for item in reversed(buf):
            if n >= overlap:
                break
            tail.insert(0, item)
            n += _words(item[0])
        buf = tail if len(tail) < len(buf) else []

    for p in pages:
        for kind, u in _units(p["text"]):
            if kind == "H":
                flush(carry_overlap=False)  # never let overlap leak across sections
                section = u
                continue
            for s in _sentences(u, target):
                buf.append((s, p["page"]))
                if _words(buf_text()) >= target:
                    flush(carry_overlap=True)
    flush(carry_overlap=False)
    return chunks
