"""All settings in one place. Every value can be overridden with an environment variable (or .env)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load .env (KEY=value lines) without overriding variables already set in the shell
if (ROOT / ".env").exists():
    for _line in (ROOT / ".env").read_text().splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# Embeddings (search): Google's Gemini API. Free key at aistudio.google.com.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))  # 768 / 1536 / 3072 are the sizes Google recommends
# Gemini's free tier counts every text in a batch toward a per-minute limit; stay under it
EMBED_TEXTS_PER_MIN = int(os.getenv("EMBED_TEXTS_PER_MIN", "90"))
# Re-use embeddings of text already seen (same model, size and kind): saves quota on repeat runs
EMBED_CACHE = os.getenv("EMBED_CACHE", "1") == "1"

# Answers (chat): NVIDIA's hosted API (OpenAI-compatible). Free key at build.nvidia.com.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

# Retrieval
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.60"))  # below this => "not in this chapter" (calibrate!)
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.60"))  # below this => no image (calibrate!)

# Limits
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
IMAGES_JSON = Path(os.getenv("IMAGES_JSON", str(ROOT / "data" / "images.json")))
IMAGES_DIR = Path(os.getenv("IMAGES_DIR", str(ROOT / "static" / "images")))
STATIC_DIR = ROOT / "static"
