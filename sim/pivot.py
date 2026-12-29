"""Resting odds from corner-to-corner turning alone (pivot_core.cpp): no contact solver, no fitted number.

The 3D form of the rolling law in rolling.py and lean/. A body turns about its lowest corner; when
the contact moves to another corner the impact is plastic. Released from rest (K0 = 0) it still gathers
speed as it falls, so this is not the momentum-free model at any K0. One contact is tracked at a time.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import subprocess
from pathlib import Path

import dice
import numpy as np
from heavy_roll import settle

HERE = Path(__file__).resolve().parent


def library():
    src = HERE / "pivot_core.cpp"
    so = HERE / "build" / f"pivot_{hashlib.sha1(src.read_bytes()).hexdigest()[:10]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}")
        flags = ["-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", "-pthread"]
        subprocess.run(["g++", *flags, str(src), "-o", str(tmp)], check=True)
        tmp.rename(so)
    return C.CDLL(str(so))


def run(d, x, w, step=0.02, steps=20_000, threads=1):
    """Follow rolls from down directions x and turning rates w (body frame). Final n, w, landings."""
    V = np.ascontiguousarray(d.V / dice.SIZE)
    I = np.ascontiguousarray(d.inertia / dice.SIZE**2)
    s = d.stable
    N, esc = np.ascontiguousarray(d.N[s]), np.ascontiguousarray(d.esc[s] / dice.SIZE)
    x, w = np.array(x, float, order="C"), np.array(w, float, order="C")
    lands = np.zeros(len(x), np.int32)
    p = lambda a: C.c_void_p(a.ctypes.data)
    library().pivot(
        len(x),
        len(V),
        p(V),
        p(I),
        p(x),
        p(w),
        C.c_double(step),
        steps,
        len(N),
        p(N),
        p(esc),
        p(lands),
        threads,
    )
    return x, w, lands


def odds(d, K0=1.0, n=20_000, seed=0, **kw):
    """Odds over the stable faces from uniform directions, random spin axis and kinetic energy K0.

    K0 may be a pair (low, high): each roll then draws its own energy, uniform in the logarithm.
    """
    rng = np.random.default_rng(seed)
    if np.ndim(K0):
        K0 = np.exp(np.random.default_rng([seed, 1]).uniform(*np.log(K0), n))
    V, I = d.V / dice.SIZE, d.inertia / dice.SIZE**2
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    v = V[(x @ V.T).argmax(1)]
    w = rng.normal(size=(n, 3))
    ke = 0.5 * ((w * w) @ I + (np.cross(w, v) ** 2).sum(1))
    w *= np.sqrt(K0 / ke)[:, None]
    x, w, _ = run(d, x, w, **kw)
    c = np.bincount(settle(d, x), minlength=len(d.N))[d.stable]
    return (c + 0.5) / (c + 0.5).sum()
