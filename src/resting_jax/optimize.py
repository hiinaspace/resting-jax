"""Black-box inverse design: CMA-ES over shape parameters, scoring each generation in one batch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cma
import jax.numpy as jnp
import numpy as np
from scipy.spatial import QhullError

from .forward import FAST_SCHEDULE, face_probs_batch, fib_sphere, pad_normals, pad_vertices
from .shapes import Body


@dataclass
class Result:
    x: np.ndarray
    loss: float
    probs: np.ndarray
    history: list[float]


def batch_probs(bodies: list[Body], g0: jnp.ndarray, schedule=FAST_SCHEDULE) -> np.ndarray:
    """Probabilities per face for a list of bodies, (B, F_max), zero-padded."""
    V = jnp.asarray(pad_vertices([b.vertices for b in bodies]))
    C = jnp.asarray(np.stack([b.com for b in bodies]))
    N = jnp.asarray(pad_normals([b.normals for b in bodies]))
    p, _ = face_probs_batch(V, C, N, g0, schedule)
    return np.asarray(p)


def cma_design(
    make_body: Callable[[np.ndarray], Body],
    loss: Callable[[np.ndarray], float],
    x0: np.ndarray,
    sigma0: float = 0.05,
    samples: int = 50_000,
    popsize: int = 32,
    max_gens: int = 300,
    target_loss: float = 1e-4,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> Result:
    """Minimise loss(face probabilities of make_body(x)) with CMA-ES.

    make_body runs on the host (it may use scipy); invalid parameters should raise ValueError or
    QhullError, and get a huge loss. All valid candidates of a generation are scored on the device in one call.
    """
    g0 = jnp.asarray(fib_sphere(samples))
    es = cma.CMAEvolutionStrategy(
        x0, sigma0, {"popsize": popsize, "seed": seed, "verbose": -9, "maxiter": max_gens}
    )
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    history = []
    gen = 0
    while not es.stop():
        xs = es.ask()
        bodies, ok = [], []
        for x in xs:
            try:
                bodies.append(make_body(np.asarray(x)))
                ok.append(True)
            except (ValueError, QhullError):  # infeasible or degenerate parameters
                ok.append(False)
        P = batch_probs(bodies, g0) if bodies else np.zeros((0, 1))
        fs, j = [], 0
        for i, x in enumerate(xs):
            if ok[i]:
                f = float(loss(P[j]))
                if best is None or f < best[0]:
                    best = (f, np.asarray(x), P[j])
                j += 1
            else:
                f = 1e9
            fs.append(f)
        es.tell(xs, fs)
        gen += 1
        assert best is not None
        history.append(best[0])
        if gen % 10 == 0:
            log(f"gen {gen}: best loss {best[0]:.6f}")
        if best[0] < target_loss:
            break
    assert best is not None
    return Result(best[1], best[0], best[2], history)
