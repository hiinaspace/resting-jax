"""Quasi-static resting probabilities of convex rigid bodies, batched in JAX.

Model (Baktash, Sharp, Zhou, Crane, Jacobson, "Putting Rigid Bodies to Rest", SIGGRAPH 2025):
the initial down-direction g is uniform on the unit sphere, and the body rolls without momentum
by steepest descent of the centre-of-mass height

    h(g) = max_v (v - c) . g

over the sphere until it settles at a minimum, which is the normal of a stable face. Only the
convex hull vertices v and the centre of mass c matter.

The authors trace basin boundaries exactly. Here the flow is integrated directly for a
stratified (Fibonacci) set of start directions: inside a vertex's normal cone g follows a great
circle; on an edge arc the fixed-angle steps chatter between the two vertices, which averages to
sliding along the arc (pivoting about the edge). Each sample is independent, so the whole thing
vectorises over samples and over shapes, which is what makes it fast on a GPU.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

# (step angle in radians, number of steps): coarse to fine
DEFAULT_SCHEDULE: tuple[tuple[float, int], ...] = ((3e-3, 2500), (5e-4, 1500), (5e-5, 800))
FAST_SCHEDULE: tuple[tuple[float, int], ...] = ((1e-2, 400), (2e-3, 300), (3e-4, 200))


def fib_sphere(n: int) -> np.ndarray:
    """n nearly uniform unit vectors (Fibonacci lattice), shape (n, 3)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def _step(g: jax.Array, V: jax.Array, eta: float) -> jax.Array:
    a = V[jnp.argmax(g @ V.T, axis=1)]  # supporting vertex (contact point) for each g
    t = a - jnp.sum(a * g, axis=1, keepdims=True) * g  # spherical gradient of h
    d = -t / jnp.maximum(jnp.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    g = g * jnp.cos(eta) + d * jnp.sin(eta)
    return g / jnp.linalg.norm(g, axis=1, keepdims=True)


@partial(jax.jit, static_argnames=("schedule",))
def settle(V: jax.Array, com: jax.Array, g0: jax.Array, schedule=DEFAULT_SCHEDULE) -> jax.Array:
    """Final down-directions after rolling from g0. V: (K, 3) hull vertices, com: (3,)."""
    Vc = V - com
    g = g0
    for eta, steps in schedule:
        g = jax.lax.fori_loop(0, steps, lambda _, x, eta=eta: _step(x, Vc, eta), g)
    return g


@partial(jax.jit, static_argnames=("schedule",))
def face_probs(
    V: jax.Array, com: jax.Array, normals: jax.Array, g0: jax.Array, schedule=DEFAULT_SCHEDULE
) -> tuple[jax.Array, jax.Array]:
    """Probability of resting on each face, and the fraction of samples that did not settle.

    normals: (F, 3) unit outward face normals. Padding rows of zeros get probability 0.
    A sample counts as settled when its final direction is within 5 degrees of a face normal
    (merged faces of slightly bent meshes settle on one triangle, off the mean normal).
    """
    g = settle(V, com, g0, schedule)
    c = g @ normals.T
    face = jnp.argmax(c, axis=1)
    p = jnp.zeros(normals.shape[0]).at[face].add(1.0) / g.shape[0]
    unsettled = jnp.mean(jnp.max(c, axis=1) < jnp.cos(jnp.deg2rad(5.0)))
    return p, unsettled


@partial(jax.jit, static_argnames=("schedule",))
def face_probs_batch(
    V: jax.Array, com: jax.Array, normals: jax.Array, g0: jax.Array, schedule=DEFAULT_SCHEDULE
) -> tuple[jax.Array, jax.Array]:
    """face_probs over a batch of shapes: V (B, K, 3), com (B, 3), normals (B, F, 3).

    Pad vertex lists by repeating a real vertex (harmless for the max) and normal lists with
    zero rows, so every shape in the batch has the same K and F.
    """
    return jax.vmap(lambda v, c, n: face_probs(v, c, n, g0, schedule))(V, com, normals)


def pad_vertices(vs: list[np.ndarray]) -> np.ndarray:
    k = max(len(v) for v in vs)
    return np.stack([np.concatenate([v, np.repeat(v[:1], k - len(v), 0)]) for v in vs])


def pad_normals(ns: list[np.ndarray]) -> np.ndarray:
    f = max(len(n) for n in ns)
    return np.stack([np.concatenate([n, np.zeros((f - len(n), 3))]) for n in ns])
