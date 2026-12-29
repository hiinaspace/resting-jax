"""The momentum-free roll with inertia: resting odds from a two-dimensional system, no contact solver.

The down direction n moves on the sphere like a heavy particle in the height landscape h(n): straight
on when nothing pulls, downhill otherwise. The body turns about its contact corner v, so its
kinetic energy is (I + |v|^2) w^2 / 2. When the contact moves from corner u to corner v the impact is
plastic and keeps the share proved in lean/ for a polygon,

    c = (I + u.v)^2 / ((I + |u|^2) (I + |v|^2)).

Left out: bounce, slip, spin about the vertical, unequal inertia about different axes. With no
starting energy it is the momentum-free model. Lengths in units of SIZE, energy per (m g).
"""

from __future__ import annotations

import ctypes as C

import dice
import numpy as np


def settle(d, x):
    """Share of directions x that end on each stable face, rolling on without momentum."""
    p, steps = np.zeros_like(x), np.zeros(len(x), np.int32)
    V, x = np.ascontiguousarray(d.V), np.ascontiguousarray(x)
    f = dice.lm.library().settle
    f.argtypes = [C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_double, C.c_void_p, C.c_void_p]
    f.restype = None
    ptr = [C.c_void_p(a.ctypes.data) for a in (x, V, p, steps)]
    f(len(x), ptr[0], len(V), ptr[1], dice.SIZE, *ptr[2:])
    q = p / np.linalg.norm(p, axis=1, keepdims=True)
    return (q @ d.N.T).argmax(1)


def odds(d, K0, n=4000, step=0.02, steps=2500, seed=0, bounce_keep=0.0):
    """Odds over the stable faces; launch energy K0 (scalar or one per roll), uniform direction."""
    rng = np.random.default_rng(seed)
    V = d.V / dice.SIZE
    I = d.inertia.mean() / dice.SIZE**2
    M = I + (V * V).sum(1)
    keep = (I + V @ V.T) / M[None]  # new turning rate over old, from corner row to corner column
    keep = np.maximum(keep, 0)
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    t = rng.normal(size=(n, 3))
    t -= (t * x).sum(1, keepdims=True) * x
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    k = (x @ V.T).argmax(1)
    w = t * np.sqrt(2 * np.broadcast_to(K0, n) / M[k])[:, None]
    live = np.arange(n)
    low = (d.d[d.stable] / dice.SIZE).min()
    out = np.empty_like(x)
    for _ in range(steps):
        speed = np.linalg.norm(w, axis=1)
        dt = step / np.sqrt(speed**2 + 0.02)  # turn at most `step` radians
        g = V[k] - (V[k] * x).sum(1, keepdims=True) * x
        w = w - (dt / M[k])[:, None] * g
        s = np.linalg.norm(w, axis=1)
        a = s * dt
        u = w / np.maximum(s, 1e-15)[:, None]
        ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        x, w = x * ca + u * sa, s[:, None] * (u * ca - x * sa)
        H = x @ V.T
        j = H.argmax(1)
        w *= np.where(j != k, keep[k, j], 1.0)[:, None]
        k = j
        E = H[np.arange(len(k)), k] + 0.5 * M[k] * (w * w).sum(1)
        done = 0.5 * M[k] * (w * w).sum(1) < 1e-5  # stopped, or as good as
        done |= E < low + 1e-4
        if done.any():
            out[live[done]] = x[done]
            m = ~done
            x, w, k, live = x[m], w[m], k[m], live[m]
            if len(live) == 0:
                break
    out[live] = x
    c = np.bincount(settle(d, out), minlength=len(d.N))[d.stable]
    return (c + 0.5) / (c + 0.5).sum()
