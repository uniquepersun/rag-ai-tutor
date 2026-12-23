"""Unit tests for extraction and chunking (no server, no models)."""

from app import chunker, extract


def test_two_column_reading_order_and_noise(sample_pdf):
    pages = extract.extract_pages(str(sample_pdf))
    t = " ".join(pages[0]["text"].split())
    # left column (Production) must come entirely before right column (Propagation)
    assert t.index("vibrating objects") < t.index("Sound needs a medium")
    assert "Reprint 2025-26" not in t
    assert "\nSOUND\n" not in "\n" + t + "\n"
    assert "\n131\n" not in "\n" + t + "\n"


def test_scanned_pdf_raises(scanned_pdf):
    try:
        extract.extract_pages(str(scanned_pdf))
    except ValueError as e:
        assert "scanned" in str(e).lower()
    else:
        raise AssertionError("expected ValueError")


def test_chunks_keep_page_and_section(sample_pdf):
    pages = extract.extract_pages(str(sample_pdf))
    chunks = chunker.chunk_pages(pages, target_words=40, overlap_words=10)
    assert len(chunks) >= 4
    sections = {c["section"] for c in chunks}
    assert "11.1 Production of Sound" in sections and "11.3 Reflection of Sound" in sections
    echo = [c for c in chunks if "echo" in c["text"]]
    assert echo and all(c["pages"] == [2] for c in echo)
    assert all(len(c["text"].split()) <= 40 + 60 for c in chunks)  # target + one long sentence max


def test_overlap_carries_sentences(sample_pdf):
    pages = extract.extract_pages(str(sample_pdf))
    chunks = chunker.chunk_pages(pages, target_words=40, overlap_words=10)
    same_section = [(a, b) for a, b in zip(chunks, chunks[1:]) if a["section"] == b["section"]]
    assert any(a["text"].split(". ")[-1][:30] in b["text"] for a, b in same_section)


def test_long_run_on_line_is_split():
    pages = [{"page": 1, "text": " ".join(["word"] * 500)}]
    chunks = chunker.chunk_pages(pages, target_words=100, overlap_words=0)
    assert len(chunks) == 5 and all(len(c["text"].split()) == 100 for c in chunks)
