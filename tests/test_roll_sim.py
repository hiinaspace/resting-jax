"""Checks on the MuJoCo contact model used by scripts/roll_sim.py (needs the "sim" extra)."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import roll_sim

N_POSES = 500


def mirror(q):
    """Orientation of the die reflected in the plane x = 0.

    A reflection M is not a rotation, but the die is centrally symmetric, so -M R is one and
    puts the vertices in the same places: (0,1,0,0) * q, a half turn about x.
    """
    w, x, y, z = q
    return np.array([-x, w, -z, y])


def contacts(m, d, pos, q):
    d.qpos[:3], d.qpos[3:] = pos, q
    mujoco.mj_forward(m, d)
    c = np.array([[*d.contact[i].pos, d.contact[i].dist] for i in range(d.ncon)]).reshape(-1, 4)
    return c[np.lexsort(c.round(7).T)]


def mismatches(shape):
    """Out of N_POSES nearly flat poses: (lists that are not mirror images, lists that miss a
    penetrating vertex)."""
    V, normals, _ = roll_sim.get_shape("die")
    m = mujoco.MjModel.from_xml_string(roll_sim.mjcf(V, 1.25e-4, 0.5, 0.2, shape=shape))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    broken = missed = 0
    for _ in range(N_POSES):
        n = normals[rng.integers(len(normals))]
        flat = np.r_[1 - n[2], np.cross(n, [0, 0, -1.0])]  # turns n to point down
        tilt = np.r_[1, rng.normal(size=3) * 0.005]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, tilt / np.linalg.norm(tilt), flat / np.linalg.norm(flat))
        z = (V @ roll_sim.quat_to_mat(q[None])[0].T)[:, 2]
        pos = np.array([0, 0, -z.min() - 1e-4])  # lowest vertex 0.1 mm deep
        a, b = contacts(m, d, pos, q), contacts(m, d, pos, mirror(q)) * [-1, 1, 1, 1]
        b = b[np.lexsort(b.round(7).T)]
        broken += a.shape != b.shape or not np.allclose(a, b, atol=1e-7)
        missed += len(a) < (z + pos[2] < 0).sum()
    return broken, missed


def test_vertex_contacts_are_mirror_symmetric_and_complete():
    assert mismatches("vertex") == (0, 0)


def test_mesh_contacts_break_mirror_symmetry():
    """The fault that vertex contact replaces. If MuJoCo fixes it, "mesh" is usable again."""
    broken, missed = mismatches("mesh")
    assert broken > N_POSES // 10
    assert missed > N_POSES // 10


def test_vertex_contact_keeps_mass_and_inertia():
    V = roll_sim.get_shape("die")[0]
    a, b = (
        mujoco.MjModel.from_xml_string(roll_sim.mjcf(V, 1e-4, 0.5, 0.2, shape=s))
        for s in ("vertex", "mesh")
    )
    np.testing.assert_allclose(a.body_mass, b.body_mass, rtol=1e-9)
    np.testing.assert_allclose(a.body_inertia, b.body_inertia, rtol=1e-6)


@pytest.mark.parametrize(("name", "e"), [("low", 0.39), ("mid", 0.57), ("high", 0.74)])
def test_drop_restitution(name, e):
    got = roll_sim.drop_restitution(roll_sim.REST_ZETA[name], 1.25e-4)
    np.testing.assert_allclose(got[0], e, atol=0.01)
    np.testing.assert_allclose(got[1], e, atol=0.04)  # not a different bounce number
