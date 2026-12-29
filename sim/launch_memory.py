"""Does a throw forget how it was launched before its outcome is fixed?

  launch_memory.py run --engine rigid|mujoco --arm spin|slide|drop|top|tumble --e 0.57 --dt 2e-5 --n 200000
  launch_memory.py trapcheck       the trap rule against rolls simulated to rest

Results go to results/launch-memory/runs/<name>.npz: outcomes and the state at each downward
energy crossing. The kernel is roll_core.cpp, compiled on first use. See plan.md.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import roll_sim

OUT = HERE.parent / "results" / "launch-memory"
G = roll_sim.G
ZETA = {0.39: 0.35, 0.57: 0.2, 0.74: 0.1}  # MuJoCo damping ratio giving each restitution
LABELS = ["2/12", "3/11", "4/10", "5/9", "6/8", "7"]
FIELDS = ["nx", "ny", "nz", "ke_h", "ke_v", "ke_rot", "yaw", "clearance", "t", "impacts"]
KE = 0.5  # launch kinetic energy, J/kg
# energy levels, in multiples of g * (height of the 2/12 faces), above the 2/12 saddle
LADDER = [10, 7, 5, 3.5, 2.5, 1.75, 1.2, 0.8, 0.5, 0.3, 0.15, 0.07, 0.03]


class Die:
    """The design in its principal frame: vertices, faces, saddles, mass properties."""

    def __init__(self):
        V, N, _ = roll_sim.get_shape("die")
        V = roll_sim.dedupe(V)
        m = mujoco.MjModel.from_xml_string(roll_sim.mjcf(V, 1e-4, 0.5, 0.2))
        R = roll_sim.quat_to_mat(m.body_iquat[1][None])[0]
        self.mass = float(m.body_mass[1])
        self.inertia = m.body_inertia[1] / self.mass
        self.V, self.N = V @ R, N @ R
        self.d = (self.V @ self.N.T).max(axis=0)
        # a saddle is the foot of the perpendicular from the centre to an edge, if on the edge
        on = np.abs(self.V @ self.N.T - self.d) < 1e-9
        self.saddles = []  # (height, face, face, direction)
        for f in range(12):
            for g in range(f):
                ends = np.flatnonzero(on[:, f] & on[:, g])
                if len(ends) == 2:
                    a, b = self.V[ends]
                    t = -(a @ (b - a)) / ((b - a) @ (b - a))
                    if 0 < t < 1:
                        p = a + t * (b - a)
                        self.saddles.append((float(np.linalg.norm(p)), g, f, p / np.linalg.norm(p)))
        self.saddles.sort(key=lambda s: s[0])
        self.esc = np.array([min(s[0] for s in self.saddles if f in s[1:3]) for f in range(12)])

    def levels(self):
        top = self.esc[0]
        h = np.r_[top + np.array(LADDER) * self.d[0], np.unique(self.esc.round(12))[::-1]]
        # equal faces of a pair differ by rounding only
        h = h[np.r_[True, np.abs(np.diff(h)) > 1e-9]]
        return h * G

    def basin(self, n, steps=400):
        """Face reached by quasi-static rolling (steepest descent of the support height)."""
        n = np.array(n, float)
        step = 0.02
        for k in range(steps):
            v = self.V[(n @ self.V.T).argmax(axis=1)]
            g = v - (v * n).sum(1, keepdims=True) * n
            n -= step * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            if k > 100:
                step *= 0.985
        return (n @ self.N.T).argmax(axis=1)


class Params(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("nv", "nf", "nl", "engine", "stop_at_trap")]
    _fields_ += [(k, C.c_void_p) for k in ("verts", "normals", "offs", "esc", "levels")]
    _fields_ += [("inertia", C.c_double * 3)]
    _fields_ += [(k, C.c_double) for k in ("mu", "e", "dt", "tmax")] + [("model", C.c_void_p)]
    _fields_ += [("radius", C.c_double), ("cfl", C.c_double)]


def library():
    src = HERE / "roll_core.cpp"
    root = Path(mujoco.__file__).parent
    so = HERE / "build" / f"roll_core_{hashlib.sha1(src.read_bytes()).hexdigest()[:10]}.so"
    if not so.exists():
        so.parent.mkdir(exist_ok=True)
        lib = next(root.glob("libmujoco.so*"))
        cmd = ["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", "-pthread"]
        cmd += [str(src), f"-I{root / 'include'}", str(lib), f"-Wl,-rpath,{root}"]
        tmp = so.with_suffix(f".{os.getpid()}")  # safe when several runs start at once
        subprocess.run([*cmd, "-o", str(tmp)], check=True)
        tmp.rename(so)
    return C.CDLL(str(so))


def make_params(die, engine, mu, e, dt, stop=True, tmax=10.0, torsion=0.0):
    """(Params, objects that must stay alive while it is used)."""
    esc = np.r_[die.esc, die.esc.max()] * G
    keep = [np.ascontiguousarray(x, float) for x in (die.V, die.N, die.d, esc, die.levels())]
    model = None
    if engine == "mujoco":
        dim = 4 if torsion else 3  # 4 adds friction against spin about the contact normal
        c = f'condim="{dim}" friction="{mu} {torsion or 0.005} 0.0001" solref="{roll_sim.TIMECONST} {ZETA[e]}" solimp="0.9 0.95 0.0005"'
        I = " ".join(f"{x:.15g}" for x in die.inertia * die.mass)
        balls = "".join(
            f'<geom type="sphere" size="{roll_sim.VERTEX_RADIUS}" mass="0" pos="{x:.15g} {y:.15g} {z:.15g}" {c}/>'
            for x, y, z in die.V
        )
        model = mujoco.MjModel.from_xml_string(f"""<mujoco>
          <compiler inertiafromgeom="false"/>
          <option timestep="{dt}" gravity="0 0 -{G}" integrator="implicitfast" cone="elliptic"
            iterations="40" ls_iterations="50" tolerance="1e-10"/>
          <worldbody><geom type="plane" size="5 5 .1" {c}/><body><freejoint/>
          <inertial pos="0 0 0" mass="{die.mass:.15g}" diaginertia="{I}"/>{balls}</body>
          </worldbody></mujoco>""")
        keep.append(model)
    p = Params(len(die.V), 12, len(keep[4]), int(engine == "mujoco"), int(stop))
    for k, a in zip(("verts", "normals", "offs", "esc", "levels"), keep, strict=False):
        setattr(p, k, a.ctypes.data)
    p.inertia[:] = die.inertia
    p.mu, p.e, p.dt, p.tmax = mu, e, dt, tmax
    p.model = model._address if model is not None else None
    return p, keep


def launches(die, arm, n, seed=1, ke=KE):
    """Same orientation, height and directions for every arm at a given seed."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    height = rng.uniform(0.10, 0.20, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    share = {"slide": 0.1, "drop": 0.0}.get(arm, 0.9)  # of kinetic energy in rotation
    if arm == "drop":
        ke, height = 0.0, np.full(n, 0.001)
    low = np.concatenate(
        [(roll_sim.quat_to_mat(b)[:, 2] @ die.V.T).min(axis=1) for b in np.array_split(q, 50)]
    )
    if arm in ("top", "tumble"):  # spin axis vertical, or horizontal in a random direction
        world = np.c_[np.zeros((n, 2)), np.sign(axis[:, 2])]
        if arm == "tumble":
            world = np.c_[axis[:, :2] / np.linalg.norm(axis[:, :2], axis=1)[:, None], np.zeros(n)]
        axis = np.einsum("nji,nj->ni", roll_sim.quat_to_mat(q), world)
    speed = np.sqrt(2 * ke * (1 - share))
    omega = np.sqrt(2 * ke * share / (axis**2 @ die.inertia))
    q0 = np.c_[np.zeros((n, 2)), height - low, q]
    v0 = np.c_[speed * np.cos(phi), speed * np.sin(phi), np.zeros(n), omega[:, None] * axis]
    return q0, v0


def simulate(die, q0, v0, engine, mu, e, dt, stop=True, threads=4, torsion=0.0):
    p, keep = make_params(die, engine, mu, e, dt, stop, torsion=torsion)
    n, nl = len(q0), len(keep[4])
    face, final = np.zeros(n, np.int32), np.zeros(n, np.int32)
    info = np.zeros((n, 4), np.float32)
    rec = np.full((n, nl, len(FIELDS)), np.nan, np.float32)
    q0, v0 = np.ascontiguousarray(q0), np.ascontiguousarray(v0)
    ptr = [C.c_void_p(a.ctypes.data) for a in (q0, v0, face, final, info, rec)]
    library().run(n, *ptr[:2], C.byref(p), threads, *ptr[2:])
    return {"face": face, "final": final, "info": info, "rec": rec, "levels": keep[4]}


def pairs(face):
    return np.bincount(face[face >= 0] % 6, minlength=6)


def cmd_run(a):
    die = Die()
    if a.torsion and a.engine != "mujoco":
        raise SystemExit("--torsion needs --engine mujoco")
    tag = f"torsion{a.torsion:g}_" if a.torsion else ""
    name = f"{tag}{a.engine}_{a.arm}_e{a.e}_mu{a.mu}_dt{a.dt:g}_n{a.n}_s{a.seed}.npz"
    out = OUT / "runs" / name
    if out.exists():
        return print("exists", out.name)
    q0, v0 = launches(die, a.arm, a.n, a.seed)
    t0 = time.time()
    r = simulate(die, q0, v0, a.engine, a.mu, a.e, a.dt, torsion=a.torsion)
    wall = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {**vars(a), "wall_s": wall, "ke": KE if a.arm != "drop" else 0.0}
    np.savez_compressed(out, meta=json.dumps(meta), **{k: r[k] for k in r if k != "final"})
    p = pairs(r["face"])
    print(out.name, f"{a.n / wall:.0f}/s", "x36:", (18 * p / p.sum()).round(3), flush=True)


def cmd_trapcheck(a):
    """Roll on past the trap to rest: does the die end on the face the trap rule named?"""
    die = Die()
    q0, v0 = launches(die, "slide", a.n, seed=99)
    r = simulate(die, q0, v0, a.engine, 0.5, a.e, a.dt, stop=False, threads=a.threads)
    ok = (r["face"] >= 0) & (r["final"] >= 0)
    wrong = int((r["face"] != r["final"])[ok].sum())
    t = r["info"]
    print(
        f"{a.engine} e={a.e}: {ok.sum()} of {a.n} trapped and at rest, {wrong} on another face;",
        f"trap at {np.nanmedian(t[:, 0]):.2f} s, rest at {np.nanmedian(t[:, 2]):.2f} s (medians)",
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--engine", choices=["rigid", "mujoco"], default="rigid")
    s.add_argument("--arm", choices=["spin", "slide", "drop", "top", "tumble"], required=True)
    s.add_argument("--e", type=float, required=True)
    s.add_argument("--mu", type=float, default=0.5)
    s.add_argument("--dt", type=float, required=True)
    s.add_argument("--torsion", type=float, default=0.0, help="m: torque limit / normal force")
    s.add_argument("--n", type=int, default=200_000)
    s.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("trapcheck")
    s.add_argument("--engine", choices=["rigid", "mujoco"], default="rigid")
    s.add_argument("--e", type=float, default=0.57)
    s.add_argument("--dt", type=float, required=True)
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    {"run": cmd_run, "trapcheck": cmd_trapcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
