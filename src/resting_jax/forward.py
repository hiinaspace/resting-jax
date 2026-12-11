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

Fixed-angle chatter among the vertices of a barely-unstable face makes little net progress, so
samples can run out of steps there. Faces are therefore classified on the host (stable when the
centre of mass projects inside them), and mass that ends on an unstable face is forwarded to the
stable face that face rolls onto (roll_on_map).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .shapes import Body

# (step angle in radians, number of steps): coarse to fine
# near a stable face normal a step is at most this fraction of the angle to it (see _step)
APPROACH = 0.05
# stable faces whose tipping margin is below this (radians) are resolved only approximately
MIN_RELIABLE_MARGIN = 0.02
DEFAULT_SCHEDULE: tuple[tuple[float, int], ...] = ((3e-3, 2500), (5e-4, 1500), (5e-5, 800))
FAST_SCHEDULE: tuple[tuple[float, int], ...] = ((1e-2, 400), (2e-3, 300), (3e-4, 200))


def fib_sphere(n: int) -> np.ndarray:
    """n nearly uniform unit vectors (Fibonacci lattice), shape (n, 3)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def _step(g: jax.Array, V: jax.Array, S: jax.Array, eta: float) -> jax.Array:
    a = V[jnp.argmax(g @ V.T, axis=1)]  # supporting vertex (contact point) for each g
    t = a - jnp.sum(a * g, axis=1, keepdims=True) * g  # spherical gradient of h
    d = -t / jnp.maximum(jnp.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    # Near a stable face normal the basin boundaries are rays from the normal, so steps are
    # capped at a fraction of the angle to it: the error is then the same at every distance.
    # S holds stable normals, zero rows elsewhere.
    nk = S[jnp.argmax(g @ S.T, axis=1)]
    theta = 2 * jnp.arcsin(jnp.clip(jnp.linalg.norm(g - nk, axis=1, keepdims=True) / 2, 0, 1))
    step = jnp.minimum(eta, APPROACH * theta)
    g = g * jnp.cos(step) + d * jnp.sin(step)
    return g / jnp.linalg.norm(g, axis=1, keepdims=True)


@partial(jax.jit, static_argnames=("schedule",))
def settle(
    V: jax.Array, com: jax.Array, S: jax.Array, g0: jax.Array, schedule=DEFAULT_SCHEDULE
) -> jax.Array:
    """Final down-directions after rolling from g0.

    V: (K, 3) hull vertices, com: (3,), S: (F, 3) stable face normals with zero rows for
    unstable or padding faces (see stable_normals).
    """
    Vc = V - com
    g = g0
    for eta, steps in schedule:
        g = jax.lax.fori_loop(0, steps, lambda _, x, eta=eta: _step(x, Vc, S, eta), g)
    return g


def stable_normals(body: Body) -> np.ndarray:
    """body.normals with the rows of unstable faces zeroed, for settle and face_probs."""
    return body.normals * body.stable[:, None]


# long coarse stage for the few starts that begin on a barely-unstable face
ROLL_ON_SCHEDULE: tuple[tuple[float, int], ...] = ((3e-3, 10000), (5e-4, 1500), (5e-5, 800))


@partial(jax.jit, static_argnames=("schedule", "settle_tol_deg"))
def face_probs(
    V: jax.Array,
    com: jax.Array,
    normals: jax.Array,
    dest: jax.Array,
    g0: jax.Array,
    schedule=DEFAULT_SCHEDULE,
    settle_tol_deg: float = 5.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Probability of resting on each face, plus two convergence diagnostics.

    normals: (F, 3) unit outward face normals; padding rows of zeros get probability 0.
    dest: (F,) int, the stable face each face's mass ends on (itself if stable), from
    roll_on_map; padding rows map to themselves.

    Returns (p, far, forwarded):
    - far: fraction of samples not within settle_tol_deg of any face normal when the steps ran
      out. Their mass goes to the nearest face (and on through dest). A large value means the
      schedule is too short for the shape.
    - forwarded: fraction whose nearest face was unstable, so their mass was moved on through
      dest. Expected for shapes with unstable faces; it is not an error by itself.
    """
    S = normals * (dest == jnp.arange(normals.shape[0]))[:, None]
    g = settle(V, com, S, g0, schedule)
    c = g @ normals.T
    face = jnp.argmax(c, axis=1)
    p = jnp.zeros(normals.shape[0]).at[dest[face]].add(1.0) / g.shape[0]
    far = jnp.mean(jnp.max(c, axis=1) < jnp.cos(jnp.deg2rad(settle_tol_deg)))
    forwarded = jnp.mean(dest[face] != face)
    return p, far, forwarded


@partial(jax.jit, static_argnames=("schedule", "settle_tol_deg"))
def face_probs_batch(
    V: jax.Array,
    com: jax.Array,
    normals: jax.Array,
    dest: jax.Array,
    g0: jax.Array,
    schedule=DEFAULT_SCHEDULE,
    settle_tol_deg: float = 5.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """face_probs over a batch of shapes: V (B, K, 3), com (B, 3), normals (B, F, 3), dest (B, F).

    Use pad_bodies to bring shapes to a common K and F: vertex lists are padded by repeating a
    real vertex (harmless for the max), normals with zero rows, dest with each row's own index.
    """
    return jax.vmap(lambda v, c, n, d: face_probs(v, c, n, d, g0, schedule, settle_tol_deg))(
        V, com, normals, dest
    )


def roll_on_map(body: Body, schedule=ROLL_ON_SCHEDULE, arrive_tol_deg: float = 1.0) -> np.ndarray:
    """dest[f]: the stable face a body resting on face f ends up on (f itself if stable).

    From each unstable face the flow is started just off its normal in the tipping direction
    and run to the end; it must arrive within arrive_tol_deg of a stable face normal, which is
    the destination. Raises ValueError if the body has no stable face or a flow does not arrive.
    """
    F = len(body.normals)
    dest = np.arange(F)
    un = np.flatnonzero(~body.stable)
    if len(un) == 0:
        return dest
    if not body.stable.any():
        raise ValueError("body has no stable face")
    g0 = body.normals[un] + 1e-3 * body.tip[un]
    g0 /= np.linalg.norm(g0, axis=1, keepdims=True)
    S = stable_normals(body)
    g = np.asarray(
        settle(
            jnp.asarray(body.vertices),
            jnp.asarray(body.com),
            jnp.asarray(S),
            jnp.asarray(g0),
            schedule,
        ),
        dtype=np.float64,
    )
    c = g @ body.normals.T
    c[:, ~body.stable] = -np.inf
    k = np.argmax(c, axis=1)
    if np.any(c[np.arange(len(un)), k] < np.cos(np.radians(arrive_tol_deg))):
        raise ValueError("roll-on flow from an unstable face did not reach a stable face")
    dest[un] = k
    return dest


def resting_probs(
    body: Body, samples: int = 200_000, schedule=DEFAULT_SCHEDULE, settle_tol_deg: float = 5.0
) -> tuple[np.ndarray, float, float]:
    """Per-face resting probabilities of body (unstable faces get 0), far, forwarded.

    See face_probs for the two diagnostics. Faces with a tipping margin below
    MIN_RELIABLE_MARGIN (body.margin) are resolved only approximately: check them against a
    longer, finer schedule.
    """
    p, far, fwd = face_probs(
        jnp.asarray(body.vertices),
        jnp.asarray(body.com),
        jnp.asarray(body.normals),
        jnp.asarray(roll_on_map(body)),
        jnp.asarray(fib_sphere(samples)),
        schedule,
        settle_tol_deg,
    )
    return np.asarray(p, dtype=np.float64), float(far), float(fwd)


def pad_bodies(bodies: list[Body], dests: list[np.ndarray], size: int | None = None):
    """Stack bodies (and their roll-on maps) into padded arrays for face_probs_batch.

    size pads the batch itself to a fixed length by repeating the first body, so a jitted
    caller does not recompile when the number of valid shapes changes.
    """
    if size is not None and len(bodies) < size:
        extra = size - len(bodies)
        bodies = bodies + [bodies[0]] * extra
        dests = dests + [dests[0]] * extra
    k = max(len(b.vertices) for b in bodies)
    f = max(len(b.normals) for b in bodies)
    V = np.stack(
        [
            np.concatenate([b.vertices, np.repeat(b.vertices[:1], k - len(b.vertices), 0)])
            for b in bodies
        ]
    )
    C = np.stack([b.com for b in bodies])
    N = np.stack([np.concatenate([b.normals, np.zeros((f - len(b.normals), 3))]) for b in bodies])
    D = np.stack([np.concatenate([d, np.arange(len(d), f)]) for d in dests])
    return V, C, N, D
