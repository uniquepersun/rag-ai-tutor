"""Shared helper for the scripts: extract + chunk + embed a PDF in memory (no server needed)."""

import numpy as np

from app import chunker, extract, llm


def index_pdf(pdf_path: str, chunk_words=None, overlap_words=None):
    pages = extract.extract_pages(pdf_path)
    chunks = chunker.chunk_pages(pages, chunk_words, overlap_words)
    vecs = np.vstack(
        [
            llm.embed([c["text"] for c in chunks[i : i + 16]], "passage")
            for i in range(0, len(chunks), 16)
        ]
    )
    return pages, chunks, vecs
