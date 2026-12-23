"""FastAPI app: the front desk. Validates input, calls the helper modules, returns JSON or a clear error."""

import hashlib
import logging
import os
import tempfile

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from . import chunker, config as C, extract, images, llm, rag, store

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="AI Tutor (RAG + images)")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")

IMAGES = images.load_images()
_img_vecs = None  # built lazily on first chat so the server starts even if the model is slow


@app.exception_handler(llm.LLMUnavailable)
def _llm_down(_: Request, e: llm.LLMUnavailable):
    # Model server down or timed out: a clear 503 instead of a 500 stack trace.
    return JSONResponse(
        status_code=503,
        content={"detail": f"The AI model is not reachable right now. Check GEMINI_API_KEY, NVIDIA_API_KEY and your connection. ({str(e)[:200]})"},
    )


def _image_vectors():
    global _img_vecs
    if _img_vecs is None:
        _img_vecs = images.build_image_index(IMAGES)
    return _img_vecs


def _load_topic(topic_id: str):
    try:
        t = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")
    return t


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "chat_model": C.CHAT_MODEL, "embed_model": C.EMBED_MODEL, "images": len(IMAGES)}


async def _read_limited(file: UploadFile) -> bytes:
    """Read at most MAX_PDF_MB (+1 byte) so a huge upload is rejected before any heavy work."""
    limit = C.MAX_PDF_MB * 1024 * 1024
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    return bytes(buf)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    data = await _read_limited(file)
    if not data.startswith(b"%PDF"):  # check magic bytes, not just the extension
        raise HTTPException(400, "File is not a real PDF")

    # Same PDF + same embedding model => same topicId. Re-uploading is instant and never duplicates.
    digest = hashlib.sha256(data + llm.embed_model_name().encode()).hexdigest()
    topic_id = digest[:16]
    if store.exists(topic_id):
        chunks, _, meta = store.load(topic_id)
        return {"topicId": topic_id, "pages": meta.get("pages"), "chunks": len(chunks), "cached": True}

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name
    try:
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    vecs = [
        llm.embed([c["text"] for c in chunks[i : i + 16]], "passage")  # batches of 16
        for i in range(0, len(chunks), 16)
    ]
    meta = {"filename": file.filename, "pages": len(pages), "embed_model": llm.embed_model_name()}
    store.save(topic_id, chunks, np.vstack(vecs), meta)  # nothing is stored if any step above failed
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks), "cached": False}


class ChatIn(BaseModel):
    topicId: str
    question: str

    @field_validator("question")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Question is empty")
        if len(v) > C.MAX_QUESTION_CHARS:
            raise ValueError(f"Question is longer than {C.MAX_QUESTION_CHARS} characters")
        return v


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vecs, meta = _load_topic(body.topicId)
    if meta.get("embed_model") and meta["embed_model"] != llm.embed_model_name():
        raise HTTPException(409, "This PDF was indexed with a different embedding model. Upload it again.")
    res = rag.answer(body.question, chunks, vecs)
    img = images.pick_image(body.question, res["answer"], IMAGES, _image_vectors(), grounded=res["grounded"])
    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3), "reason": res["reason"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    _load_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES]
