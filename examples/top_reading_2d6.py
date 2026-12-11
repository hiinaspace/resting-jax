"""Design a 12-face die with 2d6 odds that reads face-up.

Six parallel face pairs (a centrally symmetric "slab polytope") have equal odds within each
pair, so pair them as (2,12) (3,11) (4,10) (5,9) (6,8) (7,7) and engrave each face with its
partner's number. Target odds per face: (1, 2, 3, 4, 5, 3)/36.

Parameters: 5 log face distances (the first is fixed at 1) and 2 tangent tilts per pair
normal, starting from a rhombic dodecahedron.

usage: top_reading_2d6.py OUT.json [--gens N]
"""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from resting_jax.forward import face_probs, fib_sphere
from resting_jax.optimize import cma_design
from resting_jax.shapes import slab_polytope

TARGET = np.array([1, 2, 3, 4, 5, 3]) / 36
N0 = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float)
N0 /= np.linalg.norm(N0, axis=1, keepdims=True)
T1 = np.cross(N0, [0.3, 0.5, 0.8])
T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
T2 = np.cross(N0, T1)


def unpack(x):
    d = np.exp(np.r_[0.0, x[:5]])
    t = x[5:].reshape(6, 2)
    n = N0 + t[:, :1] * T1 + t[:, 1:] * T2
    return n / np.linalg.norm(n, axis=1, keepdims=True), d


def make_body(x):
    n, d = unpack(x)
    return slab_polytope(n, d)


def loss(p):
    pair = (p[:6] + p[6:12]) / 2  # equal by symmetry up to sampling
    return float(((pair - TARGET) ** 2).sum() * 36**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--samples", type=int, default=50_000)
    a = ap.parse_args()
    # start from the distances-only solution (rhombic dodecahedron normals)
    x0 = np.r_[np.log([0.9247, 0.8402, 0.7696, 0.7100, 0.8663]), np.zeros(12)]
    r = cma_design(make_body, loss, x0, sigma0=0.03, samples=a.samples, max_gens=a.gens)
    body = make_body(r.x)
    p, u = face_probs(
        jnp.asarray(body.vertices),
        jnp.asarray(body.com),
        jnp.asarray(body.normals),
        jnp.asarray(fib_sphere(400_000)),
    )
    p = np.asarray(p)
    n, d = unpack(r.x)
    out = {
        "search_loss": r.loss,
        "final_loss": loss(p),
        "per_face_x36_plus": (p[:6] * 36).round(3).tolist(),
        "per_face_x36_minus": (p[6:] * 36).round(3).tolist(),
        "target_x36": (TARGET * 36).tolist(),
        "unsettled": float(u),
        "normals": n.tolist(),
        "offsets": d.tolist(),
        "x": r.x.tolist(),
        "history": r.history,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("history", "x")}, indent=1))


if __name__ == "__main__":
    main()
