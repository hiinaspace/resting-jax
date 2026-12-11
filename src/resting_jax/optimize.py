"""Black-box inverse design: CMA-ES over shape parameters, scoring each generation in one batch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cma
import jax.numpy as jnp
import numpy as np
from scipy.spatial import QhullError

from .forward import (
    DEFAULT_SCHEDULE,
    face_probs_batch,
    fib_sphere,
    pad_bodies,
    roll_on_map,
)
from .shapes import Body


@dataclass
class Result:
    x: np.ndarray
    loss: float
    probs: np.ndarray
    unsettled: float
    history: list[float]


def batch_probs(
    bodies: list[Body],
    g0: jnp.ndarray,
    schedule=DEFAULT_SCHEDULE,
    size: int | None = None,
    settle_tol_deg: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-face probabilities (B, F_max, zero-padded) and unsettled fractions (B,) for bodies."""
    dests = [roll_on_map(b) for b in bodies]
    V, C, N, D = pad_bodies(bodies, dests, size)
    p, u = face_probs_batch(
        jnp.asarray(V), jnp.asarray(C), jnp.asarray(N), jnp.asarray(D), g0, schedule, settle_tol_deg
    )
    n = len(bodies)
    return np.asarray(p, dtype=np.float64)[:n], np.asarray(u, dtype=np.float64)[:n]


def cma_design(
    make_body: Callable[[np.ndarray], Body],
    loss: Callable[[np.ndarray], float],
    x0: np.ndarray,
    sigma0: float = 0.05,
    samples: int = 50_000,
    popsize: int = 32,
    max_gens: int = 300,
    target_loss: float = 1e-4,
    schedule=DEFAULT_SCHEDULE,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> Result:
    """Minimise loss(face probabilities of make_body(x)) with CMA-ES.

    make_body runs on the host (it may use scipy). Parameters it cannot build should raise
    ValueError or QhullError; they are scored as infeasible. All feasible candidates of a
    generation are scored on the device in one call, padded to popsize so it compiles once.
    Unstable faces always score 0: their mass is forwarded to where they roll (roll_on_map).
    """
    g0 = jnp.asarray(fib_sphere(samples))
    es = cma.CMAEvolutionStrategy(
        x0, sigma0, {"popsize": popsize, "seed": seed, "verbose": -9, "maxiter": max_gens}
    )
    best: tuple[float, np.ndarray, np.ndarray, float] | None = None
    history: list[float] = []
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
        if not bodies:
            if best is None:
                raise ValueError(
                    "no candidate in the first generation is feasible; check x0/sigma0"
                )
            es.tell(xs, [1e9] * len(xs))
            continue
        P, U = batch_probs(bodies, g0, schedule, size=len(xs))
        fs, j = [], 0
        for i, x in enumerate(xs):
            if ok[i]:
                f = float(loss(P[j]))
                if best is None or f < best[0]:
                    best = (f, np.asarray(x), P[j], float(U[j]))
                j += 1
            else:
                f = 1e9
            fs.append(f)
        es.tell(xs, fs)
        gen += 1
        assert best is not None
        history.append(best[0])
        if gen % 10 == 0:
            log(
                f"gen {gen}: best loss {best[0]:.6f}, infeasible {ok.count(False)}/{len(xs)}, "
                f"mean unsettled {U.mean():.2%}"
            )
        if best[0] < target_loss:
            break
    if best is None:
        raise ValueError("no feasible candidate was found")
    return Result(best[1], best[0], best[2], best[3], history)
