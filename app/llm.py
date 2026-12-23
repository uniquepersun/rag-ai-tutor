"""Thin wrappers over the two hosted model APIs.

Everything else in the app calls only embed() and chat().
- embed(): Google's Gemini API (gemini-embedding-001). Search is asymmetric: chapter text is
  embedded with task type RETRIEVAL_DOCUMENT and questions with RETRIEVAL_QUERY.
- chat():  NVIDIA's hosted API (OpenAI-compatible), a Nemotron model by default.
"""

import re
import time

import httpx
import numpy as np

from . import config as C


class LLMUnavailable(RuntimeError):
    """Raised when the API is unreachable, rejects the key, or keeps failing (API turns it into 503)."""


def _reason(e: Exception) -> str:
    """Short, readable reason; for an HTTP error include the provider's own message."""
    r = getattr(e, "response", None)
    if r is None:
        return str(e)
    try:
        j = r.json()
        err = j.get("error")
        detail = j.get("detail") or j.get("message") or (err.get("message") if isinstance(err, dict) else err) or j
    except Exception:
        detail = (getattr(r, "text", "") or "").strip()
    return f"HTTP {r.status_code}: {str(detail)[:300]}"


def embed_model_name() -> str:
    # part of the topicId: a PDF indexed with another model or size must be indexed again
    return f"{C.EMBED_MODEL}@{C.EMBED_DIM}"


def _missing(key: str) -> bool:
    return not key or "REPLACE" in key


def _headers():
    """NVIDIA (chat) headers."""
    if _missing(C.NVIDIA_API_KEY):
        raise LLMUnavailable("NVIDIA_API_KEY is not set. Put NVIDIA_API_KEY=nvapi-... in .env")
    return {"Authorization": f"Bearer {C.NVIDIA_API_KEY}", "Accept": "application/json"}


def _gemini_headers():
    if _missing(C.GEMINI_API_KEY):
        raise LLMUnavailable("GEMINI_API_KEY is not set. Put GEMINI_API_KEY=... in .env (free key at aistudio.google.com)")
    return {"x-goog-api-key": C.GEMINI_API_KEY, "Content-Type": "application/json"}


def _post(path: str, payload: dict, base: str | None = None, headers=None) -> dict:
    """POST with a short retry on rate limits (429) and server errors (5xx)."""
    for attempt in range(4):
        r = httpx.post(f"{base or C.NVIDIA_BASE_URL}{path}", json=payload, headers=headers or _headers(),
                       timeout=C.LLM_TIMEOUT_S)
        if r.status_code == 429 or r.status_code >= 500:
            if attempt < 3:
                time.sleep(float(r.headers.get("retry-after", 2 ** (attempt + 1))))
                continue
        r.raise_for_status()
        return r.json()


TASK = {"passage": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}


def _api_embed(texts: list[str], kind: str) -> list[list[float]]:
    """One batchEmbedContents call: one vector per text, in order."""
    model = f"models/{C.EMBED_MODEL}"
    j = _post(f"/{model}:batchEmbedContents",
              {"requests": [{"model": model, "content": {"parts": [{"text": t}]},
                             "taskType": TASK[kind], "outputDimensionality": C.EMBED_DIM} for t in texts]},
              base=C.GEMINI_BASE_URL, headers=_gemini_headers())
    return [e["values"] for e in j["embeddings"]]


def _api_chat(system: str, user: str) -> str:
    payload = {
        "model": C.CHAT_MODEL,
        "temperature": 0.2,  # a tutor should be consistent and stick to the text
        "max_tokens": 400,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if C.CHAT_MODEL.startswith("nvidia/nemotron"):
        # Nemotron models think out loud by default; a tutor answer needs no hidden reasoning.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        j = _post("/chat/completions", payload)
    except httpx.HTTPStatusError as e:
        # Some models (e.g. Gemma) have no system role and answer 400; send the rules inside the user turn instead.
        if e.response is None or e.response.status_code != 400:
            raise
        payload["messages"] = [{"role": "user", "content": f"{system}\n\n{user}"}]
        j = _post("/chat/completions", payload)
    text = j["choices"][0]["message"].get("content") or ""
    return re.sub(r"(?s)<think>.*?</think>", "", text).strip()


def embed(texts: list[str], kind: str) -> np.ndarray:
    """kind is "passage" (chapter text, image descriptions) or "query" (questions, answers to match).

    Returns an L2-normalised float32 matrix (n, d). Normalised => dot product == cosine similarity.
    (gemini-embedding-001 only normalises its full 3072-number vectors, so smaller sizes are normalised here.)
    """
    if kind not in ("passage", "query"):
        raise ValueError(f"kind must be 'passage' or 'query', not {kind!r}")
    try:
        m = np.array(_api_embed(texts, kind), dtype="float32")
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as e:
        raise LLMUnavailable(f"Embedding model unavailable: {_reason(e)}") from e
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def chat(system: str, user: str) -> str:
    try:
        return _api_chat(system, user)
    except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError) as e:
        raise LLMUnavailable(f"Chat model unavailable: {_reason(e)}") from e
