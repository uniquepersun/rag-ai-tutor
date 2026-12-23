"""PDF -> clean text pages.

Handles the problems in the NCERT Sound chapter: two-column layout, bold text that is printed
several times ('SOUND SOUND SOUND'), running headers/footers and bare page numbers.
"""

import re

import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)


def _dedupe_lines(text: str) -> str:
    """Drop noise lines and collapse consecutive repeats of the same line."""
    out: list[str] = []
    for ln in (l.strip() for l in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def _reading_order_key(block, mid: float):
    # left column top->bottom first, then right column top->bottom.
    # A block starting clearly in the left half (e.g. a full-width title) counts as left.
    x0, y0 = block[0], block[1]
    col = 0 if x0 < mid - 20 else 1
    return (col, round(y0), x0)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{"page": int, "text": str}, ...]. Raises ValueError for invalid or scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:  # pymupdf raises several exception types for broken files
        raise ValueError(f"Not a valid PDF: {e}") from e
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password protected")
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")
        pages = []
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # type 0 = text, 1 = image
            blocks.sort(key=lambda b: _reading_order_key(b, mid))
            text = _dedupe_lines("\n".join(b[4] for b in blocks))
            if text:
                pages.append({"page": i, "text": text})
    finally:
        doc.close()
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text (scanned or image-only PDF?). OCR is not supported.")
    return pages
