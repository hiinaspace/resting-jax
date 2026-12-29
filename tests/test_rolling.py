"""Closed-form rolling odds against following every landing."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import rolling as r


def random_polygon(rng):
    n = rng.integers(5, 10)
    while True:
        a = np.sort(rng.uniform(0, 2 * np.pi, n))
        if np.diff(np.r_[a, a[0] + 2 * np.pi]).max() < 1.4:
            return np.c_[np.cos(a), np.sin(a)] * rng.uniform(0.97, 1.03, n)[:, None]


@pytest.mark.parametrize("seed", range(8))
def test_closed_form_matches_steps(seed):
    rng = np.random.default_rng(seed)
    V = random_polygon(rng)
    c, b = r.maps(V, 0.4)
    x = np.exp(rng.uniform(-6, 20, 20_000))
    slow, fast = r.resting_face_by_steps(x, c, b), r.resting_face(x, c, b)
    assert np.mean(slow != fast) < 1e-4  # rounding exactly at a threshold


def test_limit_odds():
    V = r.cyclic([1, 5, 3, 4, 2, 6])
    c, b = r.maps(V, r.inertia(V))
    P, A = r.limit_odds(c, b), np.prod(c)
    assert P.sum() == pytest.approx(1)
    _, _, xs = r.thresholds(c, b)
    x = xs + np.exp(np.random.default_rng(0).uniform(15, 15 - 3 * np.log(A), 400_000))
    got = np.bincount(r.resting_face_by_steps(x, c, b), minlength=6) / len(x)
    assert got == pytest.approx(P, abs=3e-3)


def test_regular_polygon_is_fair():
    V = r.cyclic(np.ones(7))
    assert r.limit_odds(*r.maps(V, 0.4)) == pytest.approx(np.full(7, 1 / 7))


def test_rare_face_window_is_fourth_power():
    P = []
    for p in (0.01, 0.005):
        V = r.cyclic([p, *[(1 - p) / 6] * 6])
        P.append(r.limit_odds(*r.maps(V, 0.45))[0])
    assert np.log2(P[0] / P[1]) == pytest.approx(4, abs=0.1)


def test_inertia_of_square():
    assert r.inertia(np.array([[1, -1], [1, 1], [-1, 1], [-1, -1]], float)) == pytest.approx(2 / 3)
