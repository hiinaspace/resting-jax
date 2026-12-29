"""The corner-turning model: its momentum-free limit, and the rolling law on a prism."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
if not shutil.which("g++"):
    pytest.skip("needs g++", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import pivot
import rolling as r
import rolling_check as rc
import survey


def test_cube_is_fair():
    V = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    assert pivot.odds(pivot.dice.Die(V), 3.0, n=40_000) == pytest.approx(
        np.full(6, 1 / 6), abs=0.01
    )


def test_energy_never_rises():
    d, _ = survey.shape("tet", 5)
    V, I = d.V / pivot.dice.SIZE, d.inertia / pivot.dice.SIZE**2

    def energy(x, w):
        v = V[(x @ V.T).argmax(1)]
        return (x * v).sum(1) + 0.5 * ((w * w) @ I + (np.cross(w, v) ** 2).sum(1))

    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(2, 500, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    E = energy(x, w)
    for steps in range(10, 610, 10):
        a, b, _ = pivot.run(d, x, w, step=0.005, steps=steps)
        assert (
            energy(a, b) < E + 6e-4
        ).all()  # what the integration may add at this step; falls as its square
        E = energy(a, b)


def test_planar_rolling_law():
    """A double pyramid spinning about its axis rolls on its waist, corner by corner, like the
    polygon of the closed form, so it must stop on the side that formula names."""
    P = r.cyclic(rc.ODDS)
    V = np.r_[np.c_[P, 0 * P[:, 0]], [[0, 0, 0.8], [0, 0, -0.8]]]
    d = pivot.dice.Die(V, com=[0, 0, 0], scale=False)
    d.V, d.d, d.esc = (a * pivot.dice.SIZE for a in (d.V, d.d, d.esc))
    d.inertia = d.inertia * pivot.dice.SIZE**2
    I = d.inertia[np.abs(d.R[2]).argmax()] / pivot.dice.SIZE**2
    c, b = r.maps(P, I)
    x = np.linspace(0.01, 3, 300)
    good = []
    for j in range(len(P)):  # corner j-1 straight down, turning towards corner j
        n = np.tile(np.r_[P[j - 1], 0.0] @ d.R, (len(x), 1))
        side = np.sign(P[j - 1][0] * P[j][1] - P[j - 1][1] * P[j][0])
        w = np.outer(np.sqrt(2 * x / (I + 1)), [0, 0, -side] @ d.R)
        got, _, _ = pivot.run(d, n, w, step=0.002)
        N = d.N[pivot.settle(d, got)] @ d.R.T
        mid = P + np.roll(P, 1, 0)
        near = (N[:, :2] @ (mid / np.linalg.norm(mid, axis=1)[:, None]).T).argmax(1)
        good.append(near == (r.resting_face(x, np.roll(c, -j), np.roll(b, -j)) + j) % len(P))
    assert np.mean(good) > 0.97
