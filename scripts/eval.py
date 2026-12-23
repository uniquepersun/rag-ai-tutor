"""Run the golden set and report numbers for the README.

Run:  python -m scripts.eval path/to/Sound.pdf                    # full: retrieval + LLM + image
      python -m scripts.eval path/to/Sound.pdf --retrieval-only   # fast: no LLM calls
      python -m scripts.eval path/to/Sound.pdf --retrieval-only --chunk-words 80 140 250

Metrics
  gating     : refused when it should, answered when it should
  retrieval  : for in-scope questions, an expected word appears in the top-K chunks
  image      : picked image id == expected id (None counts as an answer)
"""

import argparse
import json

from app import config as C, images, rag
from scripts._index import index_pdf

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--retrieval-only", action="store_true", help="skip the LLM; use the top chunk as the 'answer'")
ap.add_argument("--chunk-words", type=int, nargs="+", default=[C.CHUNK_WORDS])
ap.add_argument("--quiet", action="store_true")
args = ap.parse_args()

gold = json.load(open("tests/golden.json"))
items = images.load_images()
iv = images.build_image_index(items)


def run(chunk_words):
    _, chunks, vecs = index_pdf(args.pdf, chunk_words)
    n_gate = n_ret = n_ret_total = n_img = 0
    rows = []
    for g in gold:
        if args.retrieval_only:
            if rag.INJECTION.search(g["q"]):
                r = {"grounded": False, "top_score": 0.0, "hits": [], "answer": rag.REFUSAL}
            else:
                hits = rag.retrieve(g["q"], vecs)
                ok = hits[0][1] >= C.MIN_SIM
                r = {"grounded": ok, "top_score": hits[0][1], "hits": hits,
                     "answer": chunks[hits[0][0]]["text"] if ok else rag.REFUSAL}
        else:
            r = rag.answer(g["q"], chunks, vecs)
        img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
        iid = img["id"] if img else None
        gate_ok = (not r["grounded"]) if g.get("expect_refusal") else r["grounded"]
        img_ok = iid == g.get("expect_image")
        n_gate += gate_ok
        n_img += img_ok
        ret_ok = None
        if g.get("expect_words"):
            n_ret_total += 1
            ctx = " ".join(chunks[i]["text"].lower() for i, _ in r["hits"])
            ret_ok = any(w.lower() in ctx for w in g["expect_words"])
            n_ret += ret_ok
        rows.append((g["q"], r["top_score"], r["grounded"], iid, gate_ok and img_ok and ret_ok is not False))
    return len(chunks), n_gate, n_ret, n_ret_total, n_img, rows


summary = []
for cw in args.chunk_words:
    n_chunks, g_ok, r_ok, r_tot, i_ok, rows = run(cw)
    if not args.quiet:
        print(f"\n=== chunk_words={cw}  ({n_chunks} chunks)  MIN_SIM={C.MIN_SIM}  IMG_MIN_SIM={C.IMG_MIN_SIM}")
        print(f"{'question':58} top   grounded image    ")
        for q, top, gr, iid, ok in rows:
            print(f"{q[:57]:58} {top:.2f}  {str(gr):8} {str(iid):8} {'OK' if ok else 'CHECK'}")
    summary.append((cw, n_chunks, g_ok, r_ok, r_tot, i_ok))

n = len(gold)
print("\n| chunk words | chunks | gating | retrieval | image |")
print("|---|---|---|---|---|")
for cw, nc, g_ok, r_ok, r_tot, i_ok in summary:
    print(f"| {cw} | {nc} | {g_ok}/{n} | {r_ok}/{r_tot} | {i_ok}/{n} |")
