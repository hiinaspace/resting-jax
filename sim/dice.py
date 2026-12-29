"""Any convex die: exact momentum-free odds, and simulated odds with rigid impacts or MuJoCo.

    die = Die(vertices, labels=...)      # hull of vertices, uniform density, any units
    die.momentum_free(n)                 # odds per face, exact flow from n directions
    die.simulate(launch(die, ...), e=0.57, mu=0.5)

Every die is scaled to the same mass-equivalent size, SIZE = cube root of the volume.
"""

from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch_memory as lm

G = lm.G
SIZE = 0.0177  # m, cube root of the volume of the printed die at 28 mm across


def hull_faces(V, tol=1e-7):
    """Merged planar faces of the hull: (normals, offsets, vertex index lists)."""
    H = ConvexHull(V)
    eq = H.equations
    size = np.ptp(V, axis=0).max()
    out = []
    for q in eq:
        if not any(q[:3] @ n > 1 - 1e-10 and abs(-q[3] - d) < 1e-7 * size for n, d in out):
            out.append((q[:3], -q[3]))
    N, d = np.array([n for n, _ in out]), np.array([d for _, d in out])
    return N, d, [np.flatnonzero(V @ n > h - tol * size) for n, h in out]


def mass_properties(V):
    """Volume, centroid and inertia about the centroid per unit mass."""
    H = ConvexHull(V)
    o = V.mean(0)
    vol, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for t in H.simplices:
        P = V[t] - o
        v = abs(np.linalg.det(P)) / 6
        s = P.sum(0)
        vol += v
        first += v * s / 4
        second += v / 20 * (P.T @ P + np.outer(s, s))
    c = first / vol
    S = second / vol - np.outer(c, c)
    return vol, c + o, np.trace(S) * np.eye(3) - S


class Die:
    """Uniform-density hull of the vertices in its principal frame, scaled to SIZE.

    round: edge radius as a fraction of SIZE. The hull is swept by a sphere of that radius and
    rescaled; mass properties are those of the sharp hull (error of order round squared).
    com: centre of mass in the input frame, if ballasted.
    """

    def __init__(self, V, labels=None, round=0.0, com=None, scale=True):
        V = np.asarray(V, float)
        V = V[ConvexHull(V).vertices]
        vol, c, I = mass_properties(V)
        if com is not None:
            c = np.asarray(com, float)
        k = SIZE / np.cbrt(vol) if scale else 1.0
        w, R = np.linalg.eigh(I * k * k)
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        self.R = R
        self.inertia = w
        self.V = (V - c) @ R * k
        self.radius = round * SIZE
        if round:  # keep the overall size: shrink the core so the sweep restores it
            self.V *= 1 - self.radius / np.linalg.norm(self.V, axis=1).max()
        self.N, self.d, self.faces = hull_faces(self.V)
        nf = len(self.N)
        self.labels = np.arange(nf) if labels is None else np.asarray(labels(self.N @ R.T))
        self.saddles = []  # (height, f, g)
        self.stable = np.zeros(nf, bool)
        edge = {}
        for f, on in enumerate(self.faces):
            for i in on:
                for j in on:
                    if i < j:
                        edge.setdefault((i, j), []).append(f)
        self.nbr = [[] for _ in range(nf)]
        for (i, j), fs in edge.items():
            if len(fs) != 2:
                continue
            a, b = self.V[i], self.V[j]
            t = -(a @ (b - a)) / ((b - a) @ (b - a))
            p = a + np.clip(t, 0, 1) * (b - a)
            f, g = fs
            self.nbr[f].append(g)
            self.nbr[g].append(f)
            if 0 < t < 1:
                self.saddles.append((float(np.linalg.norm(p)), f, g))
        self.saddles.sort()
        feet = self.N * self.d[:, None]
        for f in range(nf):  # foot inside the face
            self.stable[f] = all(
                feet[f] @ self.N[g] < self.d[g] - 1e-9 * SIZE for g in range(nf) if g != f
            )
        # lowest height at which a stable face's well meets another
        self.esc = self._escape()

    def _escape(self):
        """Lowest pass out of each stable face's well: over an edge, saddle or not."""
        esc = np.full(len(self.N), np.inf)
        for f in np.flatnonzero(self.stable):
            for v in self._passes(f):
                esc[f] = min(esc[f], v)
        return esc

    def _passes(self, f):
        on = self.faces[f]
        for g in self.nbr[f]:
            e = [i for i in on if i in self.faces[g]]
            if len(e) < 2:
                continue
            a, b = self.V[e[0]], self.V[e[1]]
            t = np.clip(-(a @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            yield float(np.linalg.norm(a + t * (b - a)))

    def momentum_free(self, n=200_000):
        """Odds per face from the exact momentum-free roll of n nearly uniform directions."""
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        r = np.sqrt(1 - z * z)
        phi = i * np.pi * (3 - np.sqrt(5))
        u = np.ascontiguousarray(np.c_[r * np.cos(phi), r * np.sin(phi), z])
        p, steps = np.zeros((n, 3)), np.zeros(n, np.int32)
        V = np.ascontiguousarray(self.V)
        ptr = lambda a: C.c_void_p(a.ctypes.data)
        f = lm.library().settle
        f.argtypes = [C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_double, C.c_void_p, C.c_void_p]
        f.restype = None
        f(n, ptr(u), len(V), ptr(V), SIZE, ptr(p), ptr(steps))
        q = p / np.linalg.norm(p, axis=1, keepdims=True)
        c = q @ self.N.T
        face = c.argmax(1)
        self.unsettled = float(np.mean(c.max(1) < 1 - 1e-9))
        return np.bincount(face, minlength=len(self.N)) / n

    def by_label(self, p, k=None):
        return np.bincount(self.labels, weights=p, minlength=k or self.labels.max() + 1)

    def params(self, engine, mu, e, dt, tmax=10.0, zeta=None, timeconst=None, cfl=0.0):
        s = np.flatnonzero(self.stable)
        rad = self.radius
        esc = np.r_[self.esc[s], self.esc[s].max()] + rad
        arr = (self.V, self.N[s], self.d[s] + rad, esc * G, np.zeros(1))
        keep = [np.ascontiguousarray(x, float) for x in arr]
        p = lm.Params(len(self.V), len(s), 0, int(engine == "mujoco"), 1)
        for k, a in zip(("verts", "normals", "offs", "esc", "levels"), keep, strict=True):
            setattr(p, k, a.ctypes.data)
        p.inertia[:] = self.inertia
        p.mu, p.e, p.dt, p.tmax, p.radius, p.cfl = mu, e, dt, tmax, rad, cfl
        if engine == "mujoco":
            m = self._mujoco(mu, dt, lm.ZETA[e] if zeta is None else zeta, timeconst)
            keep.append(m)
            p.model = m._address
        return p, keep, s

    def _mujoco(self, mu, dt, zeta, timeconst=None):
        tc = timeconst or lm.roll_sim.TIMECONST
        c = f'condim="3" friction="{mu} 0.005 0.0001" solref="{tc} {zeta}" solimp="0.9 0.95 0.0005"'
        mass = 1240 * SIZE**3
        I = " ".join(f"{x:.15g}" for x in self.inertia * mass)
        r = self.radius or lm.roll_sim.VERTEX_RADIUS
        balls = "".join(
            f'<geom type="sphere" size="{r}" mass="0" pos="{x:.15g} {y:.15g} {z:.15g}" {c}/>'
            for x, y, z in self.V
        )
        return mujoco.MjModel.from_xml_string(f"""<mujoco>
          <compiler inertiafromgeom="false" balanceinertia="true"/>
          <option timestep="{dt}" gravity="0 0 -{G}" integrator="implicitfast" cone="elliptic"
            iterations="40" ls_iterations="50" tolerance="1e-10"/>
          <worldbody><geom type="plane" size="5 5 .1" {c}/><body><freejoint/>
          <inertial pos="0 0 0" mass="{mass:.15g}" diaginertia="{I}"/>{balls}</body>
          </worldbody></mujoco>""")

    def simulate(self, q0, v0, e, mu, dt=1e-4, engine="rigid", threads=4, **kw):
        """Final face of each throw (-1 if undecided after 10 s), time and impact count."""
        p, keep, s = self.params(engine, mu, e, dt, **kw)
        n = len(q0)
        face, final = np.zeros(n, np.int32), np.zeros(n, np.int32)
        info, rec = np.zeros((n, 4), np.float32), np.zeros(1, np.float32)
        q0, v0 = np.ascontiguousarray(q0), np.ascontiguousarray(v0)
        ptr = [C.c_void_p(a.ctypes.data) for a in (q0, v0, face, final, info, rec)]
        lm.library().run(n, *ptr[:2], C.byref(p), threads, *ptr[2:])
        del keep
        return np.where(face >= 0, s[face], -1), info


# lowest point (m), horizontal speed (m/s), spin (rad/s): uniform ranges; spin axis
THROWS = {
    "tabletop": {"h": (0.10, 0.20), "v": (0.5, 1.5), "w": (10, 40)},
    "energetic": {"h": (0.25, 0.50), "v": (1.25, 3.75), "w": (25, 100)},
    "drop": {"h": (0.05, 0.10), "v": (0, 0), "w": (0, 0)},
    "top": {"h": (0.10, 0.20), "v": (0.2, 0.4), "w": (90, 120), "axis": "vertical"},
    "roll": {"h": (0.02, 0.05), "v": (0.5, 1.5), "w": (10, 60), "axis": "rolling"},
    "release": {"h": (0.0005, 0.0005), "v": (0, 0), "w": (0, 0)},
}


def launch(die, kind, n, seed=1):
    """Uniform random orientation. The same seed gives the same throws for every die."""
    t = THROWS[kind]
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    h, v, w = (rng.uniform(*t[k], n) for k in "hvw")
    phi = rng.uniform(0, 2 * np.pi, n)
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    R = lm.roll_sim.quat_to_mat(q)
    low = (R[:, 2] @ die.V.T).min(1) - die.radius
    if t.get("axis") == "vertical":
        ax = np.einsum("nji,nj->ni", R, np.c_[np.zeros((n, 2)), np.sign(ax[:, 2])])
    elif t.get("axis") == "horizontal":
        ax = np.einsum("nji,nj->ni", R, np.c_[np.cos(phi + 1), np.sin(phi + 1), np.zeros(n)])
    elif t.get("axis") == "rolling":  # forward roll: axis horizontal, across the motion
        ax = np.einsum("nji,nj->ni", R, np.c_[-np.sin(phi), np.cos(phi), np.zeros(n)])
    q0 = np.c_[np.zeros((n, 2)), h - low, q]
    v0 = np.c_[v * np.cos(phi), v * np.sin(phi), np.zeros(n), w[:, None] * ax]
    return q0, v0


def slabs(normals, offsets):
    """Vertices of {x : |n_i x| <= d_i}, and a labeller giving the slab index of a face."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "resting_jax"))
    from shapes import slab_polytope  # not through the package, which imports jax

    n = np.asarray(normals, float)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    V = slab_polytope(n, np.asarray(offsets, float)).vertices
    return V, lambda N: np.abs(N @ n.T).argmax(1)


def bipyramid(odds, height=1.0):
    """The exact construction in lean/: 4 faces per outcome, momentum-free odds exactly odds."""
    P = np.asarray(odds, float) / np.sum(odds)
    a = np.pi * np.r_[0, np.cumsum(P)][:-1]
    a = np.r_[a, a + np.pi]
    V = np.r_[np.c_[np.cos(a), np.sin(a), 0 * a], [[0, 0, height], [0, 0, -height]]]
    mid = np.pi * (np.cumsum(P) - P / 2)

    def lab(N):
        d = (np.arctan2(N[:, 1], N[:, 0])[:, None] - mid) % np.pi
        return np.minimum(d, np.pi - d).argmin(1)

    return V, lab
