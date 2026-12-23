"""Image metadata, embeddings and selection: pick ONE matching diagram per answer, or none."""

import json
import logging

import numpy as np

from . import config as C, llm

log = logging.getLogger("images")
KEYWORD_BONUS = 0.03  # tie-breaker only; too large and a single word decides the picture


def load_images(path=None) -> list[dict]:
    """Load metadata; skip (with a warning) any entry whose PNG is missing instead of crashing."""
    with open(path or C.IMAGES_JSON) as f:
        items = json.load(f)
    ok = []
    for it in items:
        if (C.IMAGES_DIR / it["filename"]).exists():
            ok.append(it)
        else:
            log.warning("image file missing, skipped: %s", it["filename"])
    return ok


def image_text(it: dict) -> str:
    # What we embed: title + keywords + description (what the picture SHOWS, not its filename)
    return f"{it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray:
    return llm.embed([image_text(i) for i in items], "passage") if items else np.zeros((0, 1), dtype="float32")


def score_images(query: str, answer_text: str, items, img_vecs) -> np.ndarray:
    """Score = 0.6 * sim(question) + 0.4 * sim(first 500 chars of answer) + small keyword bonus."""
    qv = llm.embed([query, answer_text[:500]], "query")
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])
    text = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        s[j] += KEYWORD_BONUS * sum(k.lower() in text for k in it["keywords"])
    return s


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """Return ONE best image dict or None. A wrong picture is worse than no picture."""
    if not grounded or not items:
        return None
    s = score_images(query, answer_text, items, img_vecs)
    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None
    return {**items[j], "url": f"/static/images/{items[j]['filename']}", "score": round(float(s[j]), 3)}
