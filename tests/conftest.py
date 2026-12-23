"""Test setup: a temp data folder, generated sample PDFs and images, and a stand-in for the two
API calls so the suite runs in seconds without a key or network, Sound.pdf or the real diagrams.
"""

import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="ai-tutor-test-"))
os.environ["DATA_DIR"] = str(TMP / "data")
os.environ["IMAGES_DIR"] = str(TMP / "images")
# the stand-in embedder below scores lower than a real model; use thresholds that suit it
os.environ.setdefault("EMBED_CACHE", "0")  # each test sees fresh embeddings
os.environ.setdefault("CHUNK_WORDS", "40")  # small sample PDF: small chunks
os.environ.setdefault("OVERLAP_WORDS", "10")
os.environ.setdefault("MIN_SIM", "0.2")
os.environ.setdefault("IMG_MIN_SIM", "0.15")
sys.path.insert(0, str(ROOT))

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import pymupdf  # noqa: E402
import pytest  # noqa: E402

from app import llm  # noqa: E402

REAL_API_EMBED = llm._api_embed
REAL_API_CHAT = llm._api_chat
_STOP = set("the and for are was were with this that from what which who how why when where does did can "
            "you your our its into also called about there their them they has have had not but".split())


def stub_embed(texts, kind):
    """Bag-of-words hashed into 256 numbers: deterministic and good enough to test the plumbing."""
    out = []
    for t in texts:
        v = [0.0] * 256
        for w in re.findall(r"[a-z]+", t.lower()):
            if len(w) >= 3 and w not in _STOP:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        out.append(v)
    return out


def stub_chat(system, user):
    ctx = user.split("CONTEXT:", 1)[-1].split("QUESTION:", 1)[0].strip()
    return "Answer from context: " + ctx[:300]


@pytest.fixture(autouse=True)
def stub_models(monkeypatch):
    monkeypatch.setattr(llm, "_api_embed", stub_embed)
    monkeypatch.setattr(llm, "_api_chat", stub_chat)


def _tiny_png() -> bytes:
    raw = b"\x00\xff\xff\xff"
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


(TMP / "images").mkdir(parents=True)
for it in json.load(open(ROOT / "data" / "images.json")):
    (TMP / "images" / it["filename"]).write_bytes(_tiny_png())

LEFT = """11.1 Production of Sound
Sound is a form of energy which produces a sensation of hearing in our ears. Sound is produced by vibrating objects. When a school bell is struck it vibrates, and if you touch the bell you can feel the vibration. A stretched rubber band also vibrates when it is plucked and we hear a sound. In humans the voice is produced by the vibration of the vocal cords in the larynx, also called the voice box. In musical instruments like the sitar a stretched string vibrates, and in a drum a stretched membrane vibrates."""
RIGHT = """11.2 Propagation of Sound
Sound needs a medium such as air, water or steel to travel. It cannot travel through a vacuum because there are no particles to carry the vibration. A vibrating tuning fork pushes the air in front of it, creating a region of high pressure called a compression. When it moves back it creates a region of low pressure called a rarefaction. Sound travels as a longitudinal wave of compressions and rarefactions. The speed of sound in air is about 344 m/s at 22 degrees Celsius."""
PAGE2 = """11.3 Reflection of Sound
Sound bounces off a hard surface like a wall, just as light does, and obeys the laws of reflection. The angle of incidence equals the angle of reflection. If we shout near a tall building we hear the sound again after a short time. This reflected sound is called an echo. To hear a distinct echo the time gap between the original sound and the reflected sound must be at least 0.1 s. Repeated reflections cause reverberation, which is reduced with sound absorbing materials such as curtains and fibre boards."""


def make_two_column_pdf(path: Path):
    doc = pymupdf.open()
    page = doc.new_page()  # A4-ish 595 x 842
    w = page.rect.width
    for _ in range(3):  # 'bold' header printed several times, like the real chapter
        page.insert_text((40, 30), "SOUND", fontsize=10)
    page.insert_textbox(pymupdf.Rect(40, 60, w / 2 - 15, 800), LEFT, fontsize=10)
    page.insert_textbox(pymupdf.Rect(w / 2 + 15, 60, w - 40, 800), RIGHT, fontsize=10)
    page.insert_text((40, 820), "Reprint 2025-26", fontsize=8)
    page.insert_text((w / 2, 820), "131", fontsize=8)
    p2 = doc.new_page()
    p2.insert_textbox(pymupdf.Rect(40, 60, w / 2 - 15, 800), PAGE2, fontsize=10)
    doc.save(path)


def make_image_only_pdf(path: Path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    doc.save(path)


@pytest.fixture(scope="session")
def sample_pdf() -> Path:
    p = TMP / "sound_sample.pdf"
    if not p.exists():
        make_two_column_pdf(p)
    return p


@pytest.fixture(scope="session")
def scanned_pdf() -> Path:
    p = TMP / "scanned.pdf"
    if not p.exists():
        make_image_only_pdf(p)
    return p


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)
