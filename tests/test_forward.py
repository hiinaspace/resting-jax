import jax.numpy as jnp
import numpy as np
import pytest
import trimesh

from resting_jax.forward import (
    FAST_SCHEDULE,
    face_probs_batch,
    fib_sphere,
    pad_bodies,
    resting_probs,
    roll_on_map,
)
from resting_jax.optimize import cma_design
from resting_jax.shapes import body_from_mesh, slab_polytope

RHOMBIC = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float)


def probs(body, schedule=FAST_SCHEDULE):
    return resting_probs(body, 20_000, schedule)


def obtuse_prism():
    """Triangular prism whose sloped long face is unstable (COM projects past its edge)."""
    tri = np.array([[0, 0], [4, 0], [5, 1]], float)
    v = np.array([[x, y, z] for z in (-1.0, 1.0) for x, y in tri])
    return trimesh.convex.convex_hull(v)


def test_cube_is_fair():
    p, u = probs(body_from_mesh(trimesh.creation.box((1, 1, 1))))
    assert len(p) == 6
    np.testing.assert_allclose(p, 1 / 6, atol=0.003)
    assert u < 0.01


def test_rhombic_dodecahedron_is_fair():
    p, _ = probs(slab_polytope(RHOMBIC, np.ones(6)))
    np.testing.assert_allclose(p, 1 / 12, atol=0.003)


def test_slab_pairs_are_equal():
    rng = np.random.default_rng(1)
    n = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
    p, _ = probs(slab_polytope(n, np.array([1.0, 1.3, 0.8])))
    np.testing.assert_allclose(p[:3], p[3:], atol=0.003)


def test_redundant_slab_raises():
    with pytest.raises(ValueError):
        slab_polytope(np.eye(3)[[0, 1, 2, 0]], np.array([1.0, 1.0, 1.0, 3.0]))


def test_tall_box_prefers_big_faces():
    body = body_from_mesh(trimesh.creation.box((1, 1, 3)))
    p, _ = probs(body)
    assert all(abs(body.normals[i][2]) < 0.5 for i in np.argsort(-p)[:4])


def test_com_shift_moves_odds_toward_nearer_face():
    body = body_from_mesh(trimesh.creation.box((1, 1, 1)), com=np.array([0, 0, -0.2]))
    p, _ = probs(body)
    assert p[int(np.argmin(body.normals[:, 2]))] > 0.22  # fair would be 1/6


def test_unstable_face_gets_no_mass_and_rolls_on():
    body = body_from_mesh(obtuse_prism())
    slope = int(np.argmax(body.normals @ np.array([1, -1, 0]) / np.sqrt(2)))  # short sloped face
    assert not body.stable[slope]
    assert body.stable.sum() == len(body.normals) - 1
    dest = roll_on_map(body)
    assert body.stable[dest[slope]]
    for schedule in (FAST_SCHEDULE, None):
        p, _ = resting_probs(body, 20_000, schedule) if schedule else resting_probs(body, 20_000)
        assert p[slope] == 0
        assert abs(p.sum() - 1) < 1e-6  # float32 accumulation


def test_open_mesh_needs_com():
    m = trimesh.creation.box((1, 1, 1))
    m.update_faces(np.arange(len(m.faces)) != 0)
    with pytest.raises(ValueError):
        body_from_mesh(m)


def test_batch_with_padding_matches_single():
    bodies = [
        body_from_mesh(trimesh.creation.box((1, 1, 1))),
        slab_polytope(RHOMBIC, np.array([1, 0.9, 1, 1.1, 1, 0.95])),
        body_from_mesh(trimesh.creation.icosahedron()),
        body_from_mesh(obtuse_prism()),
    ]
    assert len({len(b.vertices) for b in bodies}) > 1 and len({len(b.normals) for b in bodies}) > 1
    g = jnp.asarray(fib_sphere(20_000))
    V, C, N, D = pad_bodies(bodies, [roll_on_map(b) for b in bodies], size=6)
    pb, _ = face_probs_batch(*map(jnp.asarray, (V, C, N, D)), g, FAST_SCHEDULE)
    pb = np.asarray(pb)
    for i, b in enumerate(bodies):
        f = len(b.normals)
        np.testing.assert_allclose(pb[i, :f], probs(b)[0], atol=1e-6)
        assert pb[i, f:].sum() == 0  # no mass on padding


def test_cma_design_improves_loss():
    target = np.array([0.25, 0.15])  # per-face odds of the first two slab pairs of a box

    def make(x):
        return slab_polytope(np.eye(3), np.exp(np.r_[0.0, x]))

    def loss(p):
        return float(((p[:2] - target) ** 2).sum())

    x0 = np.zeros(2)
    start = loss(probs(make(x0))[0])
    r = cma_design(
        make,
        loss,
        x0,
        sigma0=0.2,
        samples=4000,
        popsize=8,
        max_gens=15,
        schedule=FAST_SCHEDULE,
        log=lambda s: None,
    )
    assert r.loss < start / 4
