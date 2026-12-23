"""Find which NVIDIA chat models your account can actually call.

    python -m scripts.probe_models                      # every model, 45 s each
    python -m scripts.probe_models --only embed --timeout 180 --tries 2   # slow-starting embedders

NVIDIA's model list shows every hosted model, but some accounts can only call some of them
(they get 404 "Not found for account" for the rest). This sends one tiny request to each
model and prints which ones work. Put a working chat model in .env as CHAT_MODEL.
(Embeddings come from Gemini, not NVIDIA, so the embedding rows are only for information.)
"""

import argparse
import time

import httpx

from app import config as C
from app import llm

SKIP = ("guard", "safety", "clip", "detector", "translate", "gliner", "calibration", "starcoder", "decision")


def probe(path, payload, timeout, tries):
    note = ""
    for _ in range(tries):
        t0 = time.time()
        try:
            r = httpx.post(f"{C.NVIDIA_BASE_URL}{path}", json=payload, headers=llm._headers(), timeout=timeout)
            r.raise_for_status()
            return True, f"{time.time() - t0:.1f}s"
        except httpx.HTTPStatusError as e:
            note = llm._reason(e)[:90]
            if e.response is not None and e.response.status_code in (401, 403, 404):
                break  # refused, not slow: retrying won't help
        except Exception as e:
            note = str(e)[:90]
    return False, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["embed", "chat"])
    ap.add_argument("--timeout", type=float, default=45)
    ap.add_argument("--tries", type=int, default=1)
    a = ap.parse_args()
    r = httpx.get(f"{C.NVIDIA_BASE_URL}/models", headers=llm._headers(), timeout=30)
    r.raise_for_status()
    ids = sorted(m["id"] for m in r.json()["data"])
    good = {"embed": [], "chat": []}
    print(f"\nTrying {len(ids)} models listed for your key...\n")
    for mid in ids:
        if any(s in mid for s in SKIP):
            continue
        is_embed = "embed" in mid
        if a.only and a.only != ("embed" if is_embed else "chat"):
            continue
        if is_embed:
            ok, note = probe("/embeddings", {"model": mid, "input": ["What is sound?"], "input_type": "query",
                                             "encoding_format": "float", "truncate": "END"}, a.timeout, a.tries)
            kind = "embed"
        else:
            payload = {"model": mid, "max_tokens": 16, "messages": [{"role": "user", "content": "Say hi."}]}
            if mid.startswith("nvidia/nemotron"):
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            ok, note = probe("/chat/completions", payload, a.timeout, a.tries)
            kind = "chat"
        print(f"  {'✓' if ok else '✗'} {kind:5} {mid}  ({note})")
        if ok:
            good[kind].append(mid)
    print()
    if a.only:
        for k in good:
            for mid in good[k]:
                print(f"  {'EMBED_MODEL' if k == 'embed' else 'CHAT_MODEL'}={mid}")
    elif good["chat"]:
        print("Your key can call these chat models. Put one in .env, then run  python -m scripts.doctor :")
        for mid in good["chat"]:
            print(f"  CHAT_MODEL={mid}")
    else:
        print("Your key can't call any NVIDIA chat model yet. Ask NVIDIA (help@build.nvidia.com) with the messages above.")


if __name__ == "__main__":
    main()
