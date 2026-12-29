"""Search for a die whose corner-turning odds are 2d6. design.py START SEED MINUTES -> one JSON line.

Six pairs of parallel faces carry 2/12, 3/11, 4/10, 5/9, 6/8 and 7/7. START is flat, printed or random.
The loss is averaged over launch energies 1, 3 and 10, so the shape should not lean on one of them.
"""

import json
import sys
import time
from pathlib import Path

import cma
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice
import pivot
import survey

TARGET = np.array([2, 4, 6, 8, 10, 6]) / 36
ENERGY = (1.0, 3.0, 10.0)


def build(x):
    return dice.Die(*dice.slabs(x[:18].reshape(6, 3), np.exp(x[18:])))


def pairs(d, p):
    return np.bincount(d.labels[d.stable], weights=p, minlength=6)


def odds(d, n, seed, threads=1):
    return np.array([pairs(d, pivot.odds(d, K, n, seed, threads=threads)) for K in ENERGY])


def loss(x, seed, n=2000):
    try:
        d = build(x)
        if len(d.N) != 12 or d.stable.sum() < 12:
            return 5.0 + 0.1 * (12 - d.stable.sum())
        p = odds(d, n, seed)
    except ValueError:
        return 9.0
    return float((TARGET * np.log(TARGET / np.maximum(p, 1e-4))).sum(1).mean())


def main():
    start, seed, minutes = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    rng = np.random.default_rng(seed)
    if start == "random":
        n, off = survey.spread(rng, 6), 1 + 0.05 * rng.normal(size=6)
    else:
        name = {"printed": "top_reading_2d6_result", "flat": "flatter_candidate"}[start]
        j = json.loads((Path(__file__).parents[1] / "examples" / f"{name}.json").read_text())
        n, off = np.array(j["normals"]), np.array(j["offsets"])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    x0 = np.r_[n.ravel(), np.log(off)]
    es = cma.CMAEvolutionStrategy(x0, 0.05, {"seed": seed + 1, "verbose": -9, "popsize": 14})
    t, k = time.time(), 0
    while time.time() - t < 60 * minutes and not es.stop():
        X = es.ask()
        es.tell(X, [loss(x, k) for x in X])  # new rolls every generation, shared within it
        k += 1
    x = es.result.xfavorite
    p = odds(build(x), 40_000, 10**6)
    n = x[:18].reshape(6, 3)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    row = {"start": start, "seed": seed, "generations": k, "loss": loss(x, 10**6, 40_000)}
    row |= {"wrong": 0.5 * np.abs(p - TARGET).sum(1), "normals": n, "offsets": np.exp(x[18:])}
    print(json.dumps(row, default=lambda a: a.tolist()), flush=True)


if __name__ == "__main__":
    main()
