import jax.numpy as jnp
import numpy as np
import trimesh

from resting_jax.forward import (
    FAST_SCHEDULE,
    face_probs,
    face_probs_batch,
    fib_sphere,
    pad_normals,
    pad_vertices,
)
from resting_jax.shapes import body_from_mesh, slab_polytope

G = jnp.asarray(fib_sphere(20_000))


def probs(body, schedule=FAST_SCHEDULE):
    p, u = face_probs(
        jnp.asarray(body.vertices), jnp.asarray(body.com), jnp.asarray(body.normals), G, schedule
    )
    return np.asarray(p), float(u)


def test_cube_is_fair():
    p, u = probs(body_from_mesh(trimesh.creation.box((1, 1, 1))))
    assert len(p) == 6
    np.testing.assert_allclose(p, 1 / 6, atol=0.003)
    assert u < 0.01  # a few samples sit on saddles with the fast schedule


def test_rhombic_dodecahedron_is_fair():
    n = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float)
    p, _ = probs(slab_polytope(n, np.ones(6)))
    np.testing.assert_allclose(p, 1 / 12, atol=0.003)


def test_slab_pairs_are_equal():
    rng = np.random.default_rng(1)
    n = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
    p, _ = probs(slab_polytope(n, np.array([1.0, 1.3, 0.8])))
    np.testing.assert_allclose(p[:3], p[3:], atol=0.003)


def test_tall_box_prefers_big_faces():
    p, _ = probs(body_from_mesh(trimesh.creation.box((1, 1, 3))))
    order = np.argsort(-p)
    body = body_from_mesh(trimesh.creation.box((1, 1, 3)))
    # the four long side faces (normals with zero z) beat the two square ends
    assert all(abs(body.normals[i][2]) < 0.5 for i in order[:4])


def test_com_shift_moves_odds_toward_nearer_face():
    box = trimesh.creation.box((1, 1, 1))
    body = body_from_mesh(box, com=np.array([0, 0, -0.2]))
    p, _ = probs(body)
    bottom = int(np.argmin(body.normals[:, 2]))
    assert p[bottom] > 0.22  # fair would be 1/6


def test_batch_matches_single():
    a = body_from_mesh(trimesh.creation.box((1, 1, 1)))
    b = body_from_mesh(trimesh.creation.box((1, 1, 3)))
    V = jnp.asarray(pad_vertices([a.vertices, b.vertices]))
    C = jnp.asarray(np.stack([a.com, b.com]))
    N = jnp.asarray(pad_normals([a.normals, b.normals]))
    pb, _ = face_probs_batch(V, C, N, G, FAST_SCHEDULE)
    np.testing.assert_allclose(np.asarray(pb[1])[: len(b.normals)], probs(b)[0], atol=1e-6)
