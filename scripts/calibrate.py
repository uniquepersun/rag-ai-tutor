"""Choose MIN_SIM from data, not guesswork.

Run:  python -m scripts.calibrate path/to/Sound.pdf
Prints the top-1 cosine score for in-scope vs out-of-scope questions and suggests a threshold
halfway between the lowest in-scope and the highest out-of-scope score.
"""

import json
import sys

from app import llm
from scripts._index import index_pdf

_, chunks, vecs = index_pdf(sys.argv[1])
gold = json.load(open("tests/golden.json"))
IN = [g["q"] for g in gold if not g.get("expect_refusal")]
OUT = [g["q"] for g in gold if g.get("expect_refusal")]


def top(q):
    return float((vecs @ llm.embed([q], "query")[0]).max())


i = sorted((round(top(q), 3), q) for q in IN)
o = sorted(((round(top(q), 3), q) for q in OUT), reverse=True)
print(f"{len(chunks)} chunks\n")
print("lowest in-scope scores:")
for s, q in i[:5]:
    print(f"  {s:.3f}  {q}")
print("highest out-of-scope scores:")
for s, q in o[:5]:
    print(f"  {s:.3f}  {q}")
lo_in, hi_out = i[0][0], o[0][0]
print(f"\nmin(in)={lo_in:.3f}  max(out)={hi_out:.3f}  gap={lo_in - hi_out:+.3f}")
if lo_in <= hi_out:
    print("WARNING: the ranges overlap. Fix extraction/chunking before tuning the threshold.")
print(f"suggested MIN_SIM ~ {round((lo_in + hi_out) / 2, 2)}")
