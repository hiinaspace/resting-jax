"""Compare resting-jax against the paper's own predictions and timings.

usage: validate_paper.py DICE_STL_DIR EXPERIMENT_CSV_DIR

DICE_STL_DIR: Dice_stl_files/ from https://hbaktash.github.io/files/Dice_stl_files.zip
EXPERIMENT_CSV_DIR: Experiment_Data/ from https://hbaktash.github.io/files/RigidBodies_supp_files.zip
(Not redistributed here.) The CSVs hold the authors' model ("Ours"), simulators and real rolls.
"""

import csv
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import trimesh

from resting_jax.forward import face_probs, fib_sphere
from resting_jax.shapes import body_from_mesh

CASES = {
    # stl stem: (csv stem, merge tolerance in degrees)
    "3Prism_binomial2": ("binom2", 0.5),
    "4Prism_binomial3": ("binom3", 0.5),
    "5Prism_binomial4": ("binom4", 0.5),
    "hendecahedron_2d6": ("hendecahedron_2d6", 3.0),  # one quad is bent by ~2.4 degrees
}


def main(stl_dir: str, csv_dir: str) -> None:
    print("device", jax.devices()[0])
    G = jnp.asarray(fib_sphere(200_000))
    for stem, (cstem, tol) in CASES.items():
        body = body_from_mesh(trimesh.load(Path(stl_dir) / f"{stem}.stl"), tol_deg=tol)
        args = (jnp.asarray(body.vertices), jnp.asarray(body.com), jnp.asarray(body.normals), G)
        p, u = face_probs(*args)
        p.block_until_ready()
        t = time.perf_counter()
        p, u = face_probs(*args)
        p.block_until_ready()
        dt = time.perf_counter() - t
        ours = sorted(np.asarray(p)[np.asarray(p) > 0.005], reverse=True)
        with open(Path(csv_dir) / f"{cstem}.csv") as f:
            paper = sorted((float(r["Ours"]) for r in csv.DictReader(f)), reverse=True)
        k = min(len(ours), len(paper))
        err = np.abs(np.array(ours[:k]) - np.array(paper[:k]))
        print(f"\n{stem}: {dt * 1000:.0f} ms for 200k samples, unsettled {float(u):.3%}")
        print("  resting-jax:", np.round(ours, 4).tolist())
        print("  paper model:", np.round(paper, 4).tolist())
        print(f"  max |diff| {err.max():.4f} (sorted, faces matched by rank)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
