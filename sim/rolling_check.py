"""The rolling law against the 3D rigid-impact simulator: a prism pushed along a high-friction floor.

rolling_check.py [bounce ...]    share of launches that end on the face the closed form names
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice
import rolling as r

ODDS = [2, 4, 3, 5, 3, 4, 3]


def prism(P, half_length=2.0):
    V = np.vstack([np.c_[P, np.full(len(P), s * half_length)] for s in (1, -1)])
    d = dice.Die(V, com=[0, 0, 0], scale=False)
    d.V, d.d = d.V * 0.012, d.d * 0.012  # corner radius 12 mm
    d.inertia = d.inertia * 0.012**2
    d.esc = d.esc * 0.012
    return d


def push(d, P, start, x):
    """Rest on face `start`, turning about its leading corner with energy x left at the top."""
    a, b = P[start - 1], P[start]  # face start joins these; the body rolls over b
    e = (b - a) / np.linalg.norm(b - a)
    down = np.array([e[1], -e[0]])  # outward normal
    # world axes: x = travel, y = prism axis, z = up. Body (P0, P1, axis) -> world
    B = np.array([[*e, 0], [0, 0, -1], [*(-down), 0]])
    if np.linalg.det(B) < 0:
        B[1] *= -1
    M = B @ d.R  # body principal frame -> world
    h = down @ b
    K = x + (1 - h)  # kinetic energy / (m g R) on the face, corner radius 1
    I = d.inertia_axis
    w = np.sqrt(2 * K * dice.G * 0.012 / ((I + 1) * 0.012**2))
    arm = np.array([e @ b, 0, -h]) * 0.012  # centre to pivot
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(M).as_quat()[[3, 0, 1, 2]]
    W = np.outer(w, [0, 1, 0])  # rolling towards +x
    v = -np.cross(W, arm)
    m = len(x)
    return np.c_[np.zeros((m, 2)), np.full(m, h * 0.012 + 1e-9), np.tile(q, (m, 1))], np.c_[
        v, W @ M
    ]


def main():
    P = r.cyclic(ODDS)
    d = prism(P)
    axis = np.abs(d.R[2]).argmax()
    d.inertia_axis = d.inertia[axis] / 0.012**2
    c, b = r.maps(P, d.inertia_axis)
    lift = (d.inertia_axis + 1) / 2  # kinetic energy at which the body leaves the floor at the top
    mids = np.array([(P[k - 1] + P[k]) / 2 for k in range(len(P))])
    x = np.linspace(0.002, 0.9 * lift, 400)
    print(
        f"I = {d.inertia_axis:.3f}, share kept per landing {c.round(2)}, lift-off at x = {lift:.2f}"
    )
    for bounce in [float(s) for s in sys.argv[1:]] or [0.0]:
        hit = same = 0
        for start in range(len(P)):
            q0, v0 = push(d, P, start, x)
            face, _ = d.simulate(q0, v0, e=bounce, mu=5.0, dt=2e-5, threads=2)
            N = d.N[face] @ d.R.T
            side = (N[:, :2] @ (mids / np.linalg.norm(mids, axis=1)[:, None]).T).argmax(1)
            k = (start + 1) % len(P)
            want = (r.resting_face(x, np.roll(c, -k), np.roll(b, -k)) + k) % len(P)
            hit += (side == want).sum()
            same += len(x)
        print(
            f"bounce {bounce}: {hit / same:.3f} of {same} pushes end on the predicted face",
            flush=True,
        )


if __name__ == "__main__":
    main()
