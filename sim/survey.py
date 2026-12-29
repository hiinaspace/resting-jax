"""Simulated against momentum-free odds over many shapes. survey.py FAMILY FIRST LAST N -> JSON lines."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice

BOUNCE = (0.39, 0.57, 0.74)


def spread(rng, n):
    """n axes pushed apart on the sphere, then shaken by a random amount."""
    x = rng.normal(size=(n, 3))
    for _ in range(300):
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = np.r_[x, -x]
        d = x[:, None] - y[None]
        r = np.linalg.norm(d, axis=2)
        r[r < 1e-9] = np.inf
        x = x + 0.02 * (d / r[..., None] ** 3).sum(1)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x += rng.uniform(0, 0.25) * rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def shape(family, seed):
    """slabK: K antipodal face pairs. prism: straight prism, corners on a circle. tet: 4 to 6
    faces, no symmetry, uniform density. hull: 7 to 11 random points in a squashed ball."""
    if family in ("printed", "flat"):
        name = {"printed": "top_reading_2d6_result", "flat": "flatter_candidate"}[family]
        j = json.loads((Path(__file__).parents[1] / "examples" / f"{name}.json").read_text())
        d = dice.Die(*dice.slabs(j["normals"], j["offsets"]))
        return d, d.momentum_free(100_000)
    rng = np.random.default_rng([seed, len(family), ord(family[-1])])
    while True:
        try:
            if family.startswith("slab"):
                k = int(family[4:])
                V, lab = dice.slabs(
                    spread(rng, k), 1 + rng.uniform(0, 0.18) * rng.uniform(-1, 1, k)
                )
            elif family == "prism":
                k = rng.integers(4, 8)
                a = 2 * np.pi * np.cumsum(rng.dirichlet(np.full(k, 6.0)))
                z = rng.uniform(0.4, 1.0)
                P = np.c_[np.cos(a), np.sin(a)]
                V, lab = np.vstack([np.c_[P, np.full(k, s * z)] for s in (1, -1)]), None
            elif family == "hull":
                x = rng.normal(size=(rng.integers(7, 12), 3))
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                V, lab = x * rng.uniform(0.6, 1.0, 3), None
            else:
                x = rng.normal(size=(rng.integers(4, 6), 3))
                V, lab = x / np.linalg.norm(x, axis=1, keepdims=True), None
            d = dice.Die(V, lab)
            p = d.momentum_free(100_000)
        except ValueError:
            continue
        q = p[d.stable]
        if d.unsettled == 0 and q.min() > 0.002 and d.stable.sum() >= 3:
            return d, p


def main():
    fam, lo, hi, n = sys.argv[1], *map(int, sys.argv[2:5])
    check = sys.argv[5] if len(sys.argv) > 5 else ""  # "half" step, or "mujoco"
    how = {"half": {"dt": 5e-5, "cfl": 0.005}, "mujoco": {"engine": "mujoco", "dt": 1.25e-4}}
    how = how.get(check, {"cfl": 0.01})
    for seed in range(lo, hi):
        d, p = shape(fam, seed)
        s = d.stable
        row = {
            "family": fam,
            "check": check,
            "seed": seed,
            "size": dice.SIZE,
            "p0": p[s],
            "height": d.d[s] / dice.SIZE,
            "barrier": (d.esc - d.d)[s] / dice.SIZE,
            "inertia": d.inertia / dice.SIZE**2,
            "label": d.labels[s],
            "sim": {},
        }
        for e in BOUNCE:
            face, _ = d.simulate(*dice.launch(d, "tabletop", n, seed=seed + 1), e=e, mu=0.5, **how)
            row["sim"][e] = np.bincount(face[face >= 0], minlength=len(s))[s]
        print(json.dumps(row, default=lambda a: a.tolist()), flush=True)


if __name__ == "__main__":
    main()
