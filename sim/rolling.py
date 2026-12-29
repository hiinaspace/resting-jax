"""Exact resting odds of a rolling prism: a polygon that pivots corner to corner, no slip, no bounce.

Corners v_0..v_{n-1} counter-clockwise round the centre of mass, inertia I (per unit mass) about
it. Face j joins v_{j-1} to v_j and the body rolls so that faces 0, 1, 2, ... land in turn. Units:
kinetic energy per unit mass over g, so energies are lengths.

Let x be the kinetic energy left as the centre passes over the pivot. Landing on the next face j
keeps the fraction c_j of the energy (angular momentum about the new corner is conserved):

    x' = f_j(x) = c_j (x + R_{j-1} - d_j) - (R_j - d_j),
    c_j = (I + v_{j-1}.v_j)^2 / ((I + R_{j-1}^2)(I + R_j^2)),

R corner radius, d face distance. Face j catches the body when x' <= 0. One whole turn is the
affine map F(x) = A x - C with A = c_0 c_1 ..., so in the variable log(x - x*), x* = -C/(1-A), a turn
is a shift by log(1/A). Consequences, exact for this model:

* the resting face is periodic in log(x - x*);
* so a launch of fixed relative precision keeps its say however large the energy (odds that spread
  over log-energy approach a periodic function of its middle, flat only for special spreads);
* averaged over whole periods the odds are limit_odds(), a ratio of logarithms.

Limits: the body turns one way only; a free body lifts off near x = (I + 1)/2 or sooner, under half a
period for a seven-sided die, so whole periods need something holding it down; and "caught" assumes it
does not rock back over the previous corner, true for corners on a circle, unchecked otherwise.
"""

from __future__ import annotations

import numpy as np


def cyclic(odds):
    """Corners on the unit circle with momentum-free odds `odds` (each below 1/2)."""
    p = np.asarray(odds, float) / np.sum(odds)
    a = 2 * np.pi * np.cumsum(p)  # corner j ends face j
    return np.c_[np.cos(a), np.sin(a)]


def inertia(V):
    """Inertia per unit mass of the uniform polygon about the origin."""
    W = np.roll(V, -1, 0)
    cr = V[:, 0] * W[:, 1] - V[:, 1] * W[:, 0]
    return float((cr * ((V * V).sum(1) + (V * W).sum(1) + (W * W).sum(1))).sum() / (6 * cr.sum()))


def maps(V, I):
    """Slopes and intercepts of f_j(x) = c_j x + b_j."""
    U = np.roll(V, 1, 0)  # v_{j-1}
    R, Q = np.linalg.norm(V, axis=1), np.linalg.norm(U, axis=1)
    e = V - U
    d = np.abs(U[:, 0] * V[:, 1] - U[:, 1] * V[:, 0]) / np.linalg.norm(e, axis=1)
    s = I + (U * V).sum(1)
    if (s <= 0).any():
        raise ValueError("a corner is so sharp that the body stops dead or rocks back")
    c = s**2 / ((I + Q**2) * (I + R**2))
    return c, c * (Q - d) - (R - d)


def thresholds(c, b):
    """(t, A, xstar): the body starting at surplus x > 0 passes faces 0..j iff x > t[j]."""
    A, B, t, m = 1.0, 0.0, [], 0.0
    for cj, bj in zip(c, b, strict=True):  # B, A: composed map so far
        A, B = A * cj, cj * B + bj
        m = max(m, -B / A)
        t.append(m)
    return np.array(t), A, B / (1 - A)


def limit_odds(c, b):
    """Odds averaged over log(x - x*): the only launch-free limit of this model."""
    t, A, xs = thresholds(c, b)
    return np.diff(np.log(np.r_[0.0, t] - xs)) / -np.log(A)


def resting_face(x, c, b):
    """Closed form: strip whole turns, then look the remainder up in the thresholds."""
    t, A, xs = thresholds(c, b)
    x = np.asarray(x, float)
    k = np.maximum(np.ceil(np.log((x - xs) / (t[-1] - xs)) / -np.log(A)), 0)
    return np.searchsorted(t, xs + (x - xs) * A**k, side="left") % len(t)


def resting_face_by_steps(x, c, b):
    """The same by following every landing."""
    x = np.array(x, float)
    out, live, j = np.full(len(x), -1), np.ones(len(x), bool), 0
    while live.any():
        x[live] = c[j] * x[live] + b[j]
        out[live & (x <= 0)] = j
        live &= x > 0
        j = (j + 1) % len(c)
    return out
