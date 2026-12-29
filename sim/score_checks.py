"""How far the simulator itself moves at half the timestep and in MuJoCo, on the fresh shapes.

score_checks.py FRESH.jsonl CHECKS.jsonl: total variation distance between the check and the base run,
between the corner-turning model and each, and what sampling noise alone would give.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce_walk as bw
import pivot
from ladder import norm


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


base = {(r["family"], r["seed"]): r for r in bw.load(sys.argv[1:2])}
rows = {}
for r in bw.load(sys.argv[2:3]):
    b = base[r["family"], r["seed"]]
    if "pivot" not in b:
        b["pivot"] = pivot.odds(b["die"], 3.0, n=40_000, threads=4)
    for e in r["n"]:
        p, q = norm(b["n"][e]), norm(r["n"][e])
        n = 1 / b["n"][e].sum() + 1 / r["n"][e].sum()
        noise = 0.5 * np.sqrt(2 / np.pi) * np.sqrt(p * (1 - p) * n).sum()
        rows.setdefault((r["family"], r["check"], e), []).append(
            (tv(p, q), noise, tv(b["pivot"], p), tv(b["pivot"], q))
        )
print("family check bounce dice   check-base  noise   model-base  model-check")
for k, v in sorted(rows.items()):
    print(*k, len(v), *np.mean(v, 0).round(3), sep="\t")
