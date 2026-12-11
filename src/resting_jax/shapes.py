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
    # vertex indices of each face; if None, a face is the vertices within face_tol of its plane
    faces: list[np.ndarray] | None = None
    face_tol: float | None = None  # default: 1e-7 of the body size
    stable: np.ndarray = field(init=False)  # (F,) bool: projected COM lies inside the face
    tip: np.ndarray = field(init=False)  # (F, 3) unit tipping direction (zero for stable faces)
    # (F,) radians a stable face can tilt over its nearest edge before tipping (0 if unstable)
    margin: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.faces is None:
            size = float(np.max(self.vertices.max(axis=0) - self.vertices.min(axis=0)))
            tol = 1e-7 * size if self.face_tol is None else self.face_tol
            self.faces = []
            for n in self.normals:
                h = self.vertices @ n
                self.faces.append(np.flatnonzero(h >= h.max() - tol))
        self.stable, self.tip, self.margin = face_stability(
            self.vertices, self.com, self.normals, self.faces
        )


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
    V: np.ndarray, com: np.ndarray, normals: np.ndarray, faces: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which faces the body can rest on, which way it tips off the others, and stable margins.

    A face is stable when the centre of mass projects inside it. Off an unstable face the body
    tips toward the projected COM, away from the closest point of the face: that is the
    min-norm subgradient direction of the height function at the face normal. The margin of a
    stable face is atan(distance from the projected COM to the nearest edge / COM height).
    """
    stable = np.zeros(len(normals), bool)
    tip = np.zeros_like(normals)
    margin = np.zeros(len(normals))
    for k, n in enumerate(normals):
        on = faces[k]
        t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        P = np.c_[V[on] @ t1, V[on] @ t2]
        q = np.array([com @ t1, com @ t2])
        if len(P) >= 3:
            hull = ConvexHull(P)
            poly = P[hull.vertices]
            sd = hull.equations[:, :2] @ q + hull.equations[:, 2]  # < 0 inside
            inside = bool(np.all(sd < 0))
            if inside:
                height = float(np.max(V[on] @ n) - com @ n)
                margin[k] = np.arctan2(-sd.max(), height)
        else:  # an edge or a vertex, not a face
            poly, inside = P, False
        stable[k] = inside
        if not inside:
            u = q - _closest_on_polygon(poly, q)
            if np.linalg.norm(u) < 1e-12 * (1 + np.abs(poly).max()):  # COM exactly over the edge
                u = q - poly.mean(axis=0)
            u3 = u[0] * t1 + u[1] * t2
            tip[k] = u3 / max(np.linalg.norm(u3), 1e-300)
    return stable, tip, margin


def merge_normals(
    normals: np.ndarray, weights: np.ndarray, tol_deg: float
) -> tuple[np.ndarray, list[list[int]]]:
    """Greedy clustering of triangle normals into planar faces.

    Returns the area-weighted mean normal of each face and the triangle indices merged into it.
    """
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
    return np.array(reps), groups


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
    normals, groups = merge_normals(hull.face_normals, hull.area_faces, tol_deg)
    # each face polygon is made of exactly the hull triangles merged into it
    faces = [np.unique(hull.faces[g]) for g in groups]
    return Body(np.asarray(hull.vertices, float), c, normals, faces=faces)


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
