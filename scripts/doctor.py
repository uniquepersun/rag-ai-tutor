"""Setup checker. Run:  python -m scripts.doctor        (add --full to also test one real answer)

Prints a tick or a cross for every requirement, with the exact fix for anything missing.
"""

import importlib
import json
import os
import sys
import time

ok_all = True


def check(name, ok, fix=""):
    global ok_all
    print(f"  {'✓' if ok else '✗'} {name}" + ("" if ok else f"\n      fix: {fix}"))
    ok_all &= bool(ok)
    return ok


print("\nAI Tutor setup check\n")

check(f"Python {sys.version.split()[0]} (need 3.11+)", sys.version_info >= (3, 11),
      "install Python 3.11 or newer from python.org, then re-run setup")
missing = []
for mod in ["fastapi", "uvicorn", "multipart", "pymupdf", "numpy", "httpx"]:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(mod)
check("Python packages installed", not missing,
      f"missing {', '.join(missing)}: activate the venv and run  pip install -r requirements.txt")

from app import config as C  # noqa: E402

imgs = json.load(open(C.IMAGES_JSON))
absent = [i["filename"] for i in imgs if not (C.IMAGES_DIR / i["filename"]).exists()]
check(f"{len(imgs) - len(absent)}/{len(imgs)} diagrams in static/images", not absent, f"missing: {', '.join(absent)}")
check("sample_data/Sound.pdf present", (C.ROOT / "sample_data" / "Sound.pdf").exists(),
      "put the chapter PDF at sample_data/Sound.pdf (only needed for the demo and eval scripts)")

from app import llm  # noqa: E402

def fix_for(e: Exception, what: str, key: str, where: str) -> str:
    msg = str(e)[:400]
    if any(c in msg for c in ("HTTP 401", "HTTP 403", "API_KEY_INVALID", "API key not valid")):
        return f"{msg}\n      The {key} is wrong or expired: create a new one at {where} and paste it into .env."
    if "HTTP 404" in msg:
        hint = ("Run  python -m scripts.probe_models  to see which NVIDIA chat models your key can call."
                if key == "NVIDIA_API_KEY" else "Check EMBED_MODEL in .env (default: gemini-embedding-001).")
        return f"{msg}\n      Your key can't call this {what} model. {hint}"
    if "HTTP 429" in msg:
        return f"{msg}\n      Rate limit or daily quota reached on the free tier: wait a minute and try again."
    return f"{msg}\n      Check your internet connection and the {what} model id in .env."


gem_ok = check("GEMINI_API_KEY set (in .env)", not llm._missing(C.GEMINI_API_KEY),
               "open .env and set GEMINI_API_KEY to your free key from aistudio.google.com (Get API key)")
nv_ok = check("NVIDIA_API_KEY set (in .env)", not llm._missing(C.NVIDIA_API_KEY),
              "open .env and set NVIDIA_API_KEY to your key from build.nvidia.com (Get API Key)")
if gem_ok:
    try:
        t0 = time.time()
        v = llm.embed(["What is sound?"], "query")
        check(f"embedding model {C.EMBED_MODEL} works ({v.shape[1]} numbers, {time.time() - t0:.1f}s)", v.shape[1] > 0)
    except Exception as e:
        check(f"embedding model {C.EMBED_MODEL} works", False, fix_for(e, "embedding", "GEMINI_API_KEY", "aistudio.google.com"))
if nv_ok:
    try:
        t0 = time.time()
        out = llm.chat("Reply with one short sentence.", "Say hello to a student.")
        check(f"chat model {C.CHAT_MODEL} works ({time.time() - t0:.1f}s): {out[:50]!r}", bool(out))
    except Exception as e:
        check(f"chat model {C.CHAT_MODEL} works", False, fix_for(e, "chat", "NVIDIA_API_KEY", "build.nvidia.com"))

print("\n" + ("All good. Start it with: bash run.sh (Windows: .\\run.ps1) and open http://127.0.0.1:8000\n" if ok_all
              else "Fix the items marked ✗ above, then run this check again.\n"))
sys.exit(0 if ok_all else 1)
