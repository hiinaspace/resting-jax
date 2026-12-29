"""Resting odds with momentum from shape alone: the ladder formula and its rivals. See
results/momentum-design/plan.md. ladder.py fit FILES... scores them on survey output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def ladder(p0, barrier, K):
    """Odds when the die is re-rolled K times per e-fold of energy and face f keeps it below barrier f."""
    o = np.argsort(-barrier, kind="stable")
    p, s = p0[o], barrier[o]
    W = np.cumsum(p)
    drop = np.r_[(s[1:] / s[:-1]) ** (K * W[:-1]), 0.0]  # chance of surviving each interval
    alive = np.r_[1.0, np.cumprod(drop[:-1])]
    caught = alive * (1 - drop) / W  # per unit of p0, in each interval
    out = np.empty_like(p)
    out[o] = p * np.cumsum(caught[::-1])[::-1]
    return out


def norm(x):
    return x / x.sum()


MODELS = {  # name: (function of row and parameters, start)
    "momentum-free": (lambda r, _: r["p0"], []),
    "power of odds": (lambda r, a: norm(r["p0"] ** a[0]), [2.0]),
    "Gibbs, height only": (lambda r, a: norm(np.exp(-a[0] * (r["h"] - r["h"].min()))), [10.0]),
    "odds x Gibbs": (lambda r, a: norm(r["p0"] * np.exp(-a[0] * (r["h"] - r["h"].min()))), [5.0]),
    "odds x barrier^k": (lambda r, a: norm(r["p0"] * r["s"] ** a[0]), [0.7]),
    "odds^g x barrier^k": (lambda r, a: norm(r["p0"] ** a[0] * r["s"] ** a[1]), [1.0, 0.7]),
    "ladder": (lambda r, a: ladder(r["p0"], r["s"], abs(a[0]) + 1e-6), [2.0]),
}


def rows(files):
    out = []
    for f in files:
        for line in Path(f).read_text().splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                r["p0"], r["h"], r["s"] = (np.array(r[k]) for k in ("p0", "height", "barrier"))
                r["p0"] = r["p0"] / r["p0"].sum()
                r["n"] = {float(e): np.array(c, float) for e, c in r["sim"].items()}
                out.append(r)
    return out


def score(rs, e, f, a):
    """Weighted rms error of log odds with counting noise removed, and the noise itself."""
    num = noise = 0.0
    for r in rs:
        n = r["n"][e]
        q, m = np.maximum(n, 0.5) / n.sum(), f(r, a)
        num += (r["p0"] * np.log(q / m) ** 2).sum()
        noise += (r["p0"] / np.maximum(n, 1)).sum()
    return np.sqrt(max(num - noise, 0) / len(rs)), np.sqrt(noise / len(rs))


def fit(rs, e, f, start):
    return minimize(lambda a: score(rs, e, f, a)[0] ** 2, start, method="Nelder-Mead").x


def main():
    rs = rows(sys.argv[2:])
    fams = sorted({r["family"] for r in rs})
    print("shapes:", {f: sum(r["family"] == f for r in rs) for f in fams})
    for e in (0.39, 0.57, 0.74):
        print(f"\nbounce {e}: rms error of log odds   " + "  ".join(f"{f:>7}" for f in fams))
        train = [r for r in rs if r["family"] == "slab6"]
        for name, (f, start) in MODELS.items():
            a = start
            if start:
                a = fit(train, e, f, start)
            s = [score([r for r in rs if r["family"] == g], e, f, a)[0] for g in fams]
            print(f"  {name:20s} {np.round(a, 2)!s:14s}  " + "  ".join(f"{x:7.3f}" for x in s))
        s = [
            score([r for r in rs if r["family"] == g], e, lambda r, _: r["p0"], [])[1] for g in fams
        ]
        print(f"  {'counting noise':20s} {'':14s}  " + "  ".join(f"{x:7.3f}" for x in s))


if __name__ == "__main__":
    main()
