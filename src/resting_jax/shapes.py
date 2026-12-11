"""Turning meshes and parameters into Bodies: hull vertices, centre of mass, faces, stability."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection


@dataclass
class Body:
    vertices: np.ndarray  # (K, 3) convex hull vertices
    com: np.ndarray  # (3,)
    normals: np.ndarray  # (F, 3) unit outward normals of the hull's planar faces
    stable: np.ndarray = field(init=False)  # (F,) bool: projected COM lies inside the face
    tip: np.ndarray = field(init=False)  # (F, 3) unit tipping direction (zero for stable faces)
    face_tol: float = 1e-6  # plane distance under which a vertex belongs to a face

    def __post_init__(self):
        self.stable, self.tip = face_stability(self.vertices, self.com, self.normals, self.face_tol)


def _closest_on_polygon(poly: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Closest point to q on the boundary of a convex polygon (rows of poly, in order)."""
    best, best_d = poly[0], np.inf
    for a, b in zip(poly, np.roll(poly, -1, 0), strict=True):
        ab = b - a
        t = np.clip((q - a) @ ab / max(ab @ ab, 1e-300), 0.0, 1.0)
        p = a + t * ab
        d = np.sum((q - p) ** 2)
        if d < best_d:
            best, best_d = p, d
    return best


def face_stability(
    V: np.ndarray, com: np.ndarray, normals: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Which faces the body can rest on, and which way it tips off the others.

    A face is stable when the centre of mass projects inside it. Off an unstable face the body
    tips toward the projected COM, away from the closest point of the face: that is the
    min-norm subgradient direction of the height function at the face normal.
    """
    stable = np.zeros(len(normals), bool)
    tip = np.zeros_like(normals)
    for k, n in enumerate(normals):
        h = V @ n
        on = h >= h.max() - tol
        t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        P = np.c_[V[on] @ t1, V[on] @ t2]
        q = np.array([com @ t1, com @ t2])
        if len(P) >= 3:
            hull = ConvexHull(P)
            poly = P[hull.vertices]
            inside = bool(np.all(hull.equations[:, :2] @ q + hull.equations[:, 2] < 0))
        else:  # an edge or a vertex, not a face
            poly, inside = P, False
        stable[k] = inside
        if not inside:
            u = q - _closest_on_polygon(poly, q)
            u3 = u[0] * t1 + u[1] * t2
            tip[k] = u3 / max(np.linalg.norm(u3), 1e-300)
    return stable, tip


def merge_normals(normals: np.ndarray, weights: np.ndarray, tol_deg: float) -> np.ndarray:
    """Greedy clustering of triangle normals into planar faces (area-weighted mean normals)."""
    cos_tol = np.cos(np.radians(tol_deg))
    groups: list[list[int]] = []
    reps: list[np.ndarray] = []
    for i in np.argsort(-weights):
        for gi, r in enumerate(reps):
            if normals[i] @ r > cos_tol:
                groups[gi].append(i)
                w = weights[groups[gi]][:, None]
                m = (normals[groups[gi]] * w).sum(0)
                reps[gi] = m / np.linalg.norm(m)
                break
        else:
            groups.append([i])
            reps.append(normals[i].copy())
    return np.array(reps)


def body_from_mesh(mesh, com: np.ndarray | None = None, tol_deg: float = 0.5) -> Body:
    """A closed trimesh.Trimesh -> Body, with uniform-density COM unless one is given.

    tol_deg merges hull triangles whose normals differ by less than this into one face; raise
    it for meshes with slightly bent quads.
    """
    if com is None and not mesh.is_volume:
        raise ValueError(
            "mesh is not a closed volume, so its centre of mass is undefined; pass com"
        )
    hull = mesh.convex_hull
    c = np.asarray(mesh.center_mass if com is None else com, float)
    normals = merge_normals(hull.face_normals, hull.area_faces, tol_deg)
    size = float(np.max(hull.vertices.max(axis=0) - hull.vertices.min(axis=0)))
    # vertices of a bent merged face sit up to ~size*sin(tol) off its mean plane
    face_tol = max(1e-9 * size, size * np.sin(np.radians(tol_deg)))
    return Body(np.asarray(hull.vertices, float), c, normals, face_tol=face_tol)


def slab_polytope(normals: np.ndarray, offsets: np.ndarray) -> Body:
    """Centrally symmetric polytope {x : |n_i . x| <= d_i}, centred at the origin.

    Uniform density puts the COM at the origin, and central symmetry makes the faces +n_i and
    -n_i equally likely. Raises ValueError if a slab is redundant (it would have no face).
    """
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    A = np.vstack([n, -n])
    b = np.concatenate([offsets, offsets])
    hs = HalfspaceIntersection(np.c_[A, -b], np.zeros(3))
    pts = hs.intersections
    V = np.asarray(pts[ConvexHull(pts).vertices], dtype=np.float64)
    size = float(np.max(V.max(axis=0) - V.min(axis=0)))
    for a, d in zip(A, b, strict=True):
        if np.sum(V @ a >= d - 1e-7 * size) < 3:
            raise ValueError("redundant slab: a face has collapsed")
    return Body(V, np.zeros(3), A, face_tol=1e-7 * size)
