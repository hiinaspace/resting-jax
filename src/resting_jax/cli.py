"""resting-jax probs MESH [--com x,y,z] [--samples N] [--tol DEG] [--fast]"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import trimesh

from .forward import DEFAULT_SCHEDULE, FAST_SCHEDULE, face_probs, fib_sphere
from .shapes import body_from_mesh


def main() -> None:
    ap = argparse.ArgumentParser(prog="resting-jax")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probs", help="resting probability of each face of a closed mesh")
    p.add_argument("mesh")
    p.add_argument("--com", help="centre of mass x,y,z (default: uniform density)")
    p.add_argument("--samples", type=int, default=200_000)
    p.add_argument("--tol", type=float, default=0.5, help="face-merge angle tolerance, degrees")
    p.add_argument("--fast", action="store_true", help="coarser step schedule")
    p.add_argument("--min", type=float, default=1e-4, help="hide faces below this probability")
    a = ap.parse_args()

    mesh = trimesh.load(a.mesh, force="mesh")
    com = None if a.com is None else np.array([float(x) for x in a.com.split(",")])
    body = body_from_mesh(mesh, com, a.tol)
    sched = FAST_SCHEDULE if a.fast else DEFAULT_SCHEDULE
    t = time.perf_counter()
    prob, unsettled = face_probs(
        jnp.asarray(body.vertices),
        jnp.asarray(body.com),
        jnp.asarray(body.normals),
        jnp.asarray(fib_sphere(a.samples)),
        sched,
    )
    prob = np.asarray(prob)
    dt = time.perf_counter() - t
    print(
        f"device {jax.devices()[0]}  {len(body.vertices)} hull vertices  {len(body.normals)} faces"
    )
    print(
        f"com {np.round(body.com, 4)}  unsettled {float(unsettled):.4%}  {dt:.2f}s (incl. compile)"
    )
    for i in np.argsort(-prob):
        if prob[i] >= a.min:
            print(f"  n={np.round(body.normals[i], 3)}  p={prob[i]:.4f}")


if __name__ == "__main__":
    main()
