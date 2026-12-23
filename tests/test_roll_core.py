"""The rigid-impact kernel in sim/roll_core.cpp (needs the "sim" extra and g++)."""

import ctypes as C
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
if not shutil.which("g++"):
    pytest.skip("needs g++", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import launch_memory as lm

DT = 1e-6  # short enough that gravity and rotation during the step do not matter
DIE = lm.Die()


def random_impact(rng, mu, e):
    """One vertex hits the floor. Returns its velocity before and after, the impulse, energies."""
    p, _keep = lm.make_params(DIE, "rigid", mu, e, DT)
    while True:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = lm.roll_sim.quat_to_mat(q[None])[0]
        z = DIE.V @ R[2]
        if np.diff(np.sort(z)[:2]) > 1e-5:  # no second vertex within reach
            break
    k = z.argmin()
    pos = np.r_[0, 0, -z.min() - 1e-9, q]
    v, w = rng.normal(size=3) * 0.5, rng.normal(size=3) * 50

    def at(v, w, R):
        return v + R @ np.cross(w, DIE.V[k])

    if at(v, w, R)[2] > -0.05:
        v[2] -= 1.5 + at(v, w, R)[2]
    vel = np.r_[v, w]
    before = at(v, w, R)
    ke0 = 0.5 * (v @ v + w @ (DIE.inertia * w))
    n = lm.library().rigid_step_once(
        C.byref(p), C.c_void_p(pos.ctypes.data), C.c_void_p(vel.ctypes.data)
    )
    assert n == 1
    R1 = lm.roll_sim.quat_to_mat(pos[None, 3:])[0]
    ke1 = 0.5 * (vel[:3] @ vel[:3] + vel[3:] @ (DIE.inertia * vel[3:]))
    return before, at(vel[:3], vel[3:], R1), vel[:3] - v, ke0, ke1


@pytest.mark.parametrize("e", [0.0, 0.39, 0.74])
def test_impact_law(e):
    """Newton restitution, the friction cone, and sliding friction against the sliding."""
    rng = np.random.default_rng(0)
    mu, stuck, slid = 0.5, 0, 0
    for _ in range(300):
        before, after, imp, ke0, ke1 = random_impact(rng, mu, e)
        assert after[2] == pytest.approx(-e * before[2], abs=2e-3)
        ft, fn = np.hypot(*imp[:2]), imp[2]
        assert ft <= mu * fn * (1 + 1e-3)
        speed = np.hypot(*after[:2])
        if speed > 0.02:
            slid += 1
            assert ft == pytest.approx(mu * fn, rel=1e-2)
            assert imp[:2] @ after[:2] == pytest.approx(-ft * speed, rel=1e-2)
        else:
            stuck += 1
        assert ke1 <= ke0 * (1 + 1e-6)
    assert stuck > 20 and slid > 20


def test_flight_conserves_energy_and_angular_momentum():
    p, _keep = lm.make_params(DIE, "rigid", 0.5, 0.5, 1e-3)
    pos = np.r_[0, 0, 1.0, 1, 0, 0, 0]
    vel = np.r_[1.0, 0, 0, 80, -60, 70]

    def invariants():
        R = lm.roll_sim.quat_to_mat(pos[None, 3:])[0]
        E = 0.5 * (vel[:3] @ vel[:3] + vel[3:] @ (DIE.inertia * vel[3:])) + lm.G * pos[2]
        return E, R @ (DIE.inertia * vel[3:])

    E0, L0 = invariants()
    for _ in range(100):
        lm.library().rigid_step_once(
            C.byref(p), C.c_void_p(pos.ctypes.data), C.c_void_p(vel.ctypes.data)
        )
    E1, L1 = invariants()
    assert E1 == pytest.approx(E0, rel=1e-6)
    np.testing.assert_allclose(L1, L0, atol=1e-5 * np.linalg.norm(L0))


@pytest.mark.parametrize("engine", ["rigid", "mujoco"])
def test_trap_rule_names_the_resting_face(engine):
    q0, v0 = lm.launches(DIE, "slide", 200, seed=5)
    r = lm.simulate(DIE, q0, v0, engine, 0.5, 0.57, 1.25e-4, stop=False)
    assert (r["face"] >= 0).all()
    ok = r["final"] >= 0
    assert ok.mean() > 0.95
    assert (r["face"][ok] == r["final"][ok]).mean() > 0.99
