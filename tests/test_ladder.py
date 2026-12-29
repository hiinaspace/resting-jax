"""The ladder formula against rolling it out, and its two limits."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from ladder import ladder

P = np.array([0.1, 0.3, 0.2, 0.4])
S = np.array([0.02, 0.1, 0.1, 0.05])


def test_against_rolling_it_out():
    rng, K, n = np.random.default_rng(0), 1.7, 200_000
    E, out = np.full(n, 0.1), np.full(n, -1)
    while (out < 0).any():
        i = np.flatnonzero(out < 0)
        E[i] *= np.exp(-rng.exponential(1 / K, len(i)))
        f = rng.choice(4, len(i), p=P)
        ok = E[i] < S[f]
        out[i[ok]] = f[ok]
    assert np.bincount(out) / n == pytest.approx(ladder(P, S, K), abs=4e-3)


def test_limits():
    assert ladder(P, S, 1e-9) == pytest.approx(P)
    assert ladder(P, S, 1e4) == pytest.approx([0, 0.6, 0.4, 0], abs=1e-6)
