"""Run the authors' code and resting-jax on the same shapes and compare them face by face.

usage: compare_authors.py DROP_PROBS AUTHORS_REPO DICE_STL_DIR EXPERIMENT_CSV_DIR [--samples N]

DROP_PROBS: the drop_probs binary built from AUTHORS_REPO, a checkout of
https://github.com/hbaktash/resting-rigid-bodies (659006d was used for the README):
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRESTING_RIGID_BODIES_USE_POLYSCOPE=OFF \
        -DRESTING_RIGID_BODIES_ENABLE_INVERSE_DESIGN=OFF
  cmake --build build --target drop_probs
DICE_STL_DIR, EXPERIMENT_CSV_DIR: as for validate_paper.py. Nothing is downloaded here.

The authors' code gives a probability to every stable hull triangle. Each triangle is matched to
the resting-jax face with the nearest normal, and triangles of one face are summed. The binary
does not print its centre of mass, but the matrices it writes hold the height of the centre of
mass over each stable face. They are compared with the heights resting-jax uses, up to one common
scale per shape, because the authors' code resizes the mesh first.

The published CSVs name outcomes, not normals, so the "paper" differences are matched by rank.
final_normal_probs.json in the authors' examples holds the design targets (k/36), not
predictions. They are printed as "target" next to the faces they belong to.
"""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from resting_jax import body_from_mesh, resting_probs

STLS = {
    # stl stem: (csv stem, merge tolerance in degrees), as in validate_paper.py
    "3Prism_binomial2": ("binom2", 0.5),
    "4Prism_binomial3": ("binom3", 0.5),
    "5Prism_binomial4": ("binom4", 0.5),
    "hendecahedron_2d6": ("hendecahedron_2d6", 3.0),
}


def run_authors(binary: Path, mesh_path: Path, tmp: Path):
    """Normals, probabilities and centre-of-mass heights of the authors' stable triangles."""
    subprocess.run(
        [binary, "--mesh", mesh_path, "--probs", "--out", tmp / "out.json"],
        check=True,
        capture_output=True,
    )
    out = tmp / "out_probs.json"  # the binary adds the suffix
    faces = json.loads(out.read_text())["stable_faces"]
    out.unlink()
    return (
        np.array([f["face_normal"] for f in faces]),
        np.array([f["probability"] for f in faces]),
        # "down" is -y and the ground is y = 0, so the y translation is the height
        np.array([f["transformation_matrix"][1][3] for f in faces]),
    )


def rank_diff(p: np.ndarray, q: np.ndarray) -> float:
    k = max(len(p), len(q))
    a, b = (np.pad(np.sort(x)[::-1], (0, k - len(x))) for x in (p, q))
    return float(np.abs(a - b).max())


def compare(name, mesh_path, tol, args, tmp, paper=None, target=None):
    mesh = trimesh.load(mesh_path, force="mesh")
    body = body_from_mesh(mesh, tol_deg=tol)
    ours, far, _ = resting_probs(body, args.samples)

    normals, probs, heights = run_authors(args.binary, mesh_path, tmp)
    face = np.argmax(normals @ body.normals.T, axis=1)
    angle = np.degrees(np.arccos(np.clip((normals * body.normals[face]).sum(1), -1, 1)))
    assert angle.max() < max(tol, 0.5), f"{name}: no face within {tol} deg of a stable triangle"
    theirs = np.zeros(len(ours))
    np.add.at(theirs, face, probs)
    same_stable = set(face) == set(np.flatnonzero(body.stable))

    # each stable triangle's own plane, so that a bent face does not blur the comparison
    our_heights = np.max((body.vertices - body.com) @ normals.T, axis=0)
    scale = (our_heights @ heights) / (heights @ heights)
    size = np.ptp(body.vertices, axis=0).max()
    com_err = np.abs(our_heights - scale * heights).max() / size

    print(f"\n{name}: far {far:.3%}, merged {len(probs)} stable triangles into {len(set(face))}")
    print(f"  {'face normal':>26} {'resting-jax':>12} {'authors':>9} {'diff':>9}  target")
    for i in np.argsort(-theirs):
        if ours[i] == 0 and theirs[i] == 0:
            continue
        t = ""
        if target is not None:
            tn, tp = target
            j = int(np.argmax(tn @ body.normals[i]))
            off = np.degrees(np.arccos(min(tn[j] @ body.normals[i], 1.0)))
            t = f"{tp[j] * 36:.0f}/36 ({off:.1f} deg off)"
        n = " ".join(f"{x:8.4f}" for x in body.normals[i])
        print(f"  {n} {ours[i]:12.5f} {theirs[i]:9.5f} {ours[i] - theirs[i]:9.5f}  {t}")
    row = [name, np.abs(ours - theirs).max(), None, None, com_err, same_stable]
    if paper is not None:
        row[2:4] = rank_diff(ours, paper), rank_diff(theirs, paper)
        print("  paper (by rank):", np.round(np.sort(paper)[::-1], 5).tolist())
    return row


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("binary", type=lambda s: Path(s).resolve(), metavar="DROP_PROBS")
    ap.add_argument("repo", type=Path, metavar="AUTHORS_REPO")
    ap.add_argument("stl_dir", type=Path, metavar="DICE_STL_DIR")
    ap.add_argument("csv_dir", type=Path, metavar="EXPERIMENT_CSV_DIR")
    ap.add_argument("--samples", type=int, default=50_000, help="resting-jax samples per shape")
    args = ap.parse_args()

    def predictions(stem):
        with open(args.csv_dir / f"{stem}.csv") as f:
            return np.array([float(r["Ours"]) for r in csv.DictReader(f)])

    def targets(version):
        path = args.repo / f"examples/2D6_hendecahedron_{version}/final_normal_probs.json"
        pairs = json.loads(path.read_text())["pairs"]
        return np.array([p["normal"] for p in pairs]), np.array([p["probability"] for p in pairs])

    rows = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cube = tmp / "cube.obj"
        trimesh.creation.box((1, 1, 1)).export(cube)
        rows.append(compare("cube", cube, 0.5, args, tmp, paper=np.full(6, 1 / 6)))
        for stem, (cstem, tol) in STLS.items():
            # the published die sits in the same pose as V2, so V2's targets label its faces
            t = targets("V2") if cstem == "hendecahedron_2d6" else None
            path = args.stl_dir / f"{stem}.stl"
            rows.append(compare(f"{stem}.stl", path, tol, args, tmp, predictions(cstem), t))
        paper = predictions("hendecahedron_2d6")
        # hendecahedron.obj is the same starting shape in V1 and V2
        path = args.repo / "examples/2D6_hendecahedron_V1/hendecahedron.obj"
        rows.append(compare("hendecahedron.obj", path, 3.0, args, tmp))
        for v in ("V1", "V2"):
            path = args.repo / f"examples/2D6_hendecahedron_{v}/opt_test.obj"
            rows.append(compare(f"{v}/opt_test.obj", path, 3.0, args, tmp, paper, targets(v)))

    print("\nLargest difference per shape (for the cube, 'paper' is the exact answer, 1/6)")
    print(
        "| Shape | jax - authors | jax - paper | authors - paper | COM height error / size | Stable |"
    )
    print("|---|---|---|---|---|---|")
    for name, ja, jp, ap_, com, same in rows:
        cells = ["-" if x is None else f"{x:.4f}" for x in (ja, jp, ap_)]
        print(f"| {name} | {' | '.join(cells)} | {com:.0e} | {'same' if same else 'DIFFERENT'} |")


if __name__ == "__main__":
    main()
