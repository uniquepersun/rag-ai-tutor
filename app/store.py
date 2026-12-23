"""Per-topic persistence on disk.

data/<topicId>/chunks.json   chunk text + page + section
data/<topicId>/vectors.npy   one normalised embedding row per chunk
data/<topicId>/meta.json     source filename, page count, embedding model

Vectors live on disk, so a topicId keeps working after a server restart.
"""

import json
import os
import shutil
import tempfile
import threading

import numpy as np

from . import config as C

_cache: dict[str, tuple] = {}
_lock = threading.Lock()


def valid_topic_id(topic_id: str) -> bool:
    # IDs come from the browser: treat them as hostile. Alphanumeric only blocks '../../etc'.
    return bool(topic_id) and topic_id.isalnum() and topic_id.isascii() and len(topic_id) <= 64


def tdir(topic_id: str):
    if not valid_topic_id(topic_id):
        raise ValueError("bad topicId")
    return C.DATA_DIR / topic_id


def exists(topic_id: str) -> bool:
    return (tdir(topic_id) / "chunks.json").exists()


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray, meta: dict) -> None:
    """Write to a temp folder first, then rename: a crash mid-write never leaves half a topic."""
    final = tdir(topic_id)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=C.DATA_DIR, prefix=".tmp-")
    try:
        with open(os.path.join(tmp, "chunks.json"), "w") as f:
            json.dump(chunks, f, ensure_ascii=False)
        np.save(os.path.join(tmp, "vectors.npy"), vectors)
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f)
        with _lock:
            if final.exists():
                shutil.rmtree(final)
            os.replace(tmp, final)
            _cache.pop(topic_id, None)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def load(topic_id: str):
    """Return (chunks, vectors, meta) or None if the topic does not exist."""
    d = tdir(topic_id)
    with _lock:
        if topic_id in _cache:
            return _cache[topic_id]
    if not (d / "chunks.json").exists():
        return None
    with open(d / "chunks.json") as f:
        chunks = json.load(f)
    vectors = np.load(d / "vectors.npy")
    meta = {}
    if (d / "meta.json").exists():
        with open(d / "meta.json") as f:
            meta = json.load(f)
    obj = (chunks, vectors, meta)
    with _lock:
        _cache[topic_id] = obj
    return obj
