"""Turning meshes and parameters into (hull vertices, centre of mass, face normals)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection


@dataclass
class Body:
    vertices: np.ndarray  # (K, 3) convex hull vertices
    com: np.ndarray  # (3,)
    normals: np.ndarray  # (F, 3) unit normals of the hull's planar faces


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
    """A trimesh.Trimesh (closed) -> Body, with uniform-density COM unless one is given.

    tol_deg merges hull triangles whose normals differ by less than this into one face; raise
    it for meshes with slightly bent quads.
    """
    hull = mesh.convex_hull
    c = np.asarray(mesh.center_mass if com is None else com, float)
    normals = merge_normals(hull.face_normals, hull.area_faces, tol_deg)
    return Body(np.asarray(hull.vertices, float), c, normals)


def slab_polytope(normals: np.ndarray, offsets: np.ndarray) -> Body:
    """Centrally symmetric polytope {x : |n_i . x| <= d_i}, centred at the origin.

    Uniform density puts the COM at the origin, and central symmetry makes the faces +n_i and
    -n_i equally likely. Faces of slabs that end up redundant simply never win.
    """
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    A = np.vstack([n, -n])
    b = np.concatenate([offsets, offsets])
    hs = HalfspaceIntersection(np.c_[A, -b], np.zeros(3))
    pts = hs.intersections
    hull = ConvexHull(pts)
    return Body(pts[hull.vertices], np.zeros(3), A)
