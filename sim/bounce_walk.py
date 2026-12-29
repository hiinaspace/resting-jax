"""Resting odds from a walk over orientations: no contact dynamics, only the support height h(n).

State: down direction n and total energy E per (m g), heights in units of SIZE. Each bounce:
  1. kinetic energy K = E - h(n) turns the body by an angle turn * K / rho about a random horizontal
     axis (rho: mean radius of gyration; longer flights turn it further);
  2. if E is below the new height the move cannot happen and the body stays where it is;
  3. landing keeps the share keep of the kinetic energy.
When K is negligible the body rolls down without momentum. keep = 0 is the momentum-free model.
"""

from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice
import survey
from ladder import rows


def walk(d, keep, turn, n=4000, E0=20.0, seed=0, floor=2e-4):
    rng = np.random.default_rng(seed)
    V = d.V / dice.SIZE
    rho = np.sqrt(d.inertia.mean()) / dice.SIZE
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    h = (x @ V.T).max(1)
    K = np.full(n, E0)
    for _ in range(int(np.ceil(np.log(floor / E0) / np.log(keep))) if keep > 0 else 0):
        t = rng.normal(size=(n, 3))
        t -= (t * x).sum(1, keepdims=True) * x
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        a = turn * K / rho
        y = x * np.cos(a)[:, None] + t * np.sin(a)[:, None]
        g = (y @ V.T).max(1)
        ok = h + K >= g
        K = keep * np.where(ok, h + K - g, K)
        x[ok], h[ok] = y[ok], g[ok]
    p, steps = np.zeros((n, 3)), np.zeros(n, np.int32)
    VV = np.ascontiguousarray(d.V)
    ptr = lambda a: C.c_void_p(a.ctypes.data)
    f = dice.lm.library().settle
    f.argtypes = [C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_double, C.c_void_p, C.c_void_p]
    f.restype = None
    f(n, ptr(np.ascontiguousarray(x)), len(VV), ptr(VV), dice.SIZE, ptr(p), ptr(steps))
    q = p / np.linalg.norm(p, axis=1, keepdims=True)
    c = np.bincount((q @ d.N.T).argmax(1), minlength=len(d.N))[d.stable]
    return (c + 0.5) / (c + 0.5).sum()


def load(files):
    """Survey rows with their dice rebuilt. Hull code orders faces differently from machine to machine,
    so the stored columns are matched to the rebuilt faces by height, odds and barrier."""
    rs = rows(files)
    for r in rs:
        d, p = survey.shape(r["family"], r["seed"])
        s = d.stable
        new = np.c_[d.d[s], (d.esc - d.d)[s]] / dice.SIZE, p[s] / p[s].sum()
        cost = np.abs(new[0][:, None] - np.c_[r["h"], r["s"]][None]).sum(2)
        i, j = linear_sum_assignment(cost + np.abs(new[1][:, None] - r["p0"][None]))
        if cost[i, j].max() > 1e-6:
            raise ValueError(
                f"{r['family']} {r['seed']}: rebuilt die does not match the stored one"
            )
        for k in ("p0", "h", "s"):
            r[k] = r[k][j]
        r["n"] = {e: c[j] for e, c in r["n"].items()}
        r["die"] = d
    return rs
