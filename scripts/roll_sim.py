"""Full-momentum Monte Carlo of the printed 2d6 die (MuJoCo Warp on GPU, or CPU MuJoCo).

Compares the face distribution of a tumbling roll with the quasi-static prediction of
resting_jax. Subcommands:

  roll_sim.py qs      OUT.json                   quasi-static probabilities (die and cube)
  roll_sim.py drop    OUT.json                   effective restitution per contact setting
  roll_sim.py run     --shape die --engine warp --protocol tabletop --mu 0.5 --rest mid
                      --n 200000 --seed 1 --out results/momentum-sim/<name>.json
  roll_sim.py plot    results/momentum-sim       figure from all condition JSONs

Run the GPU engine as:  uv run --extra sim python scripts/roll_sim.py run ...
and the CPU engine as:  local-job -- uv run --extra sim python scripts/roll_sim.py run --engine cpu ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DESIGN = REPO / "examples" / "top_reading_2d6_result.json"
OUT = REPO / "results" / "momentum-sim"

RHO = 1240.0  # kg/m^3, solid PLA
G = 9.81
DIE_DIAMETER = 0.028  # m, circumscribed-sphere diameter of the die
CUBE_EDGE = 0.016  # m
PAIR_LABELS = [(2, 12), (3, 11), (4, 10), (5, 9), (6, 8), (7, 7)]
TARGET36 = np.array([1, 2, 3, 4, 5, 3])  # per face, /36

# contact "bounciness": solref = (timeconst, damping ratio); measured restitution is reported
TIMECONST = 0.004
REST_ZETA = {"low": 0.35, "mid": 0.2, "high": 0.1}

PROTOCOLS = {
    # height of lowest point (m), |v_horizontal| (m/s), |omega| (rad/s): uniform ranges
    "gentle": {"h": (0.001, 0.001), "v": (0.0, 0.0), "w": (0.0, 0.0)},
    "tabletop": {"h": (0.10, 0.20), "v": (0.5, 1.5), "w": (10.0, 40.0)},
    "energetic": {"h": (0.25, 0.50), "v": (1.25, 3.75), "w": (25.0, 100.0)},
}


# ----------------------------------------------------------------------------- geometry


def die_body():
    from resting_jax.shapes import slab_polytope

    j = json.loads(DESIGN.read_text())
    n, d = np.array(j["normals"]), np.array(j["offsets"])
    body = slab_polytope(n, d)
    return body, j


def cube_body():
    from resting_jax.shapes import Body

    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    N = np.vstack([np.eye(3), -np.eye(3)])
    return Body(V, np.zeros(3), N, face_tol=1e-7)


def get_shape(name):
    """(vertices in metres, unit outward face normals, quasi-static probabilities)."""
    body = die_body()[0] if name == "die" else cube_body()
    V = body.vertices
    if name == "die":
        scale = DIE_DIAMETER / (2 * np.linalg.norm(V, axis=1).max())
    else:
        scale = CUBE_EDGE / 2
    return V * scale, body.normals, body


def dedupe(V, tol=1e-9):
    out = []
    for v in V:
        if not any(np.linalg.norm(v - u) < tol for u in out):
            out.append(v)
    return np.array(out)


VERTEX_RADIUS = 1e-6  # m; radius of the point-like spheres used for vertex contact


def mjcf(V, dt, mu, zeta, shape="vertex", sphere_r=None, damping=0.0):
    """shape "vertex": one tiny sphere per hull vertex, so every penetrating vertex is a contact.
    shape "mesh": MuJoCo's plane-mesh collider, which drops some penetrating vertices depending
    on vertex order and so breaks mirror symmetry (tests/test_roll_sim.py). Runs before
    2026-12-23 used "mesh"."""
    verts = " ".join(f"{x:.9g}" for x in dedupe(V).ravel())
    if shape == "vertex":
        contact = f'condim="3" friction="{mu:g} 0.005 0.0001" solref="{TIMECONST:g} {zeta:g}" solimp="0.9 0.95 0.0005"'
        geom = f'<geom type="mesh" mesh="die" density="{RHO:g}" contype="0" conaffinity="0"/>'
        for x, y, z in dedupe(V):
            geom += f'<geom type="sphere" size="{VERTEX_RADIUS:g}" pos="{x:.12g} {y:.12g} {z:.12g}" mass="0" {contact}/>'
        asset = f'<asset><mesh name="die" vertex="{verts}"/></asset>'
    elif shape == "mesh":
        geom = f'<geom type="mesh" mesh="die" density="{RHO:g}" condim="3" friction="{mu:g} 0.005 0.0001" solref="{TIMECONST:g} {zeta:g}" solimp="0.9 0.95 0.0005"/>'
        asset = f'<asset><mesh name="die" vertex="{verts}"/></asset>'
    else:
        geom = f'<geom type="sphere" size="{sphere_r:g}" density="{RHO:g}" condim="3" friction="{mu:g} 0.005 0.0001" solref="{TIMECONST:g} {zeta:g}" solimp="0.9 0.95 0.0005"/>'
        asset = ""
    return f"""<mujoco>
  <option timestep="{dt}" gravity="0 0 -{G}" integrator="implicitfast" cone="elliptic" iterations="40" ls_iterations="50" tolerance="1e-10"/>
  {asset}
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" condim="3" friction="{mu} 0.005 0.0001" solref="{TIMECONST} {zeta}" solimp="0.9 0.95 0.0005"/>
    <body name="die" pos="0 0 0.1">
      <joint type="free" damping="{damping}"/>
      {geom}
    </body>
  </worldbody>
</mujoco>"""


# ----------------------------------------------------------------------------- launches


def quat_to_mat(q):
    w, x, y, z = q.T
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def sample_launch(rng, n, V, protocol):
    p = PROTOCOLS[protocol]
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)  # uniform on SO(3)
    R = quat_to_mat(q)
    low = np.einsum("nij,kj->nki", R, V)[:, :, 2].min(axis=1)  # lowest vertex z
    h = rng.uniform(*p["h"], size=n)
    pos = np.zeros((n, 3))
    pos[:, 2] = h - low
    speed = rng.uniform(*p["v"], size=n)
    ang = rng.uniform(0, 2 * np.pi, size=n)
    vel = np.stack([speed * np.cos(ang), speed * np.sin(ang), np.zeros(n)], 1)
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    om = ax * rng.uniform(*p["w"], size=(n, 1))
    return np.c_[pos, q], np.c_[vel, om], h


# ----------------------------------------------------------------------------- engines


class Thresholds:
    lin = 0.01  # m/s
    ang = 0.3  # rad/s
    sustain = 0.3  # s
    check = 0.025  # s between checks


def simulate_warp(mjm, qpos0, qvel0, tmax, chunk=65536):
    import mujoco_warp as mjw
    import warp as wp

    wp.config.quiet = True
    n = len(qpos0)
    dt = mjm.opt.timestep
    ksteps = round(Thresholds.check / dt)
    need = round(Thresholds.sustain / Thresholds.check)
    final = np.zeros((n, 7))
    t_rest = np.full(n, np.nan)
    m = mjw.put_model(mjm)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        nw = e - s
        d = mjw.make_data(mjm, nworld=nw, nconmax=24, njmax=96)
        d.qpos.assign(qpos0[s:e].astype(np.float32))
        d.qvel.assign(qvel0[s:e].astype(np.float32))
        with wp.ScopedCapture() as cap:
            for _ in range(ksteps):
                mjw.step(m, d)
        cnt = np.zeros(nw, int)
        done = np.zeros(nw, bool)
        fin = np.zeros((nw, 7))
        trest = np.full(nw, np.nan)
        nchk = round(tmax / Thresholds.check)
        for k in range(nchk):
            wp.capture_launch(cap.graph)
            qv = d.qvel.numpy()
            qp = d.qpos.numpy()
            still = (np.linalg.norm(qv[:, :3], axis=1) < Thresholds.lin) & (
                np.linalg.norm(qv[:, 3:], axis=1) < Thresholds.ang
            )
            cnt = np.where(still, cnt + 1, 0)
            newly = (cnt >= need) & ~done
            fin[newly] = qp[newly]
            trest[newly] = (k + 1) * Thresholds.check
            done |= newly
            if done.all():
                break
        fin[~done] = d.qpos.numpy()[~done]
        final[s:e], t_rest[s:e] = fin, trest
        del d
    return final, t_rest


def simulate_cpu(mjm, qpos0, qvel0, tmax, nthread=None, block=20000):
    parts = [
        _simulate_cpu_block(mjm, qpos0[s : s + block], qvel0[s : s + block], tmax, nthread)
        for s in range(0, len(qpos0), block)
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def _simulate_cpu_block(mjm, qpos0, qvel0, tmax, nthread=None):
    import mujoco
    from mujoco import rollout

    n = len(qpos0)
    dt = mjm.opt.timestep
    ksteps = round(Thresholds.check / dt)
    need = round(Thresholds.sustain / Thresholds.check)
    nthread = nthread or 12
    datas = [mujoco.MjData(mjm) for _ in range(nthread)]
    ns = mujoco.mj_stateSize(mjm, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    state = np.zeros((n, ns))
    state[:, 1:8] = qpos0
    state[:, 8:14] = qvel0
    cnt = np.zeros(n, int)
    done = np.zeros(n, bool)
    final = np.zeros((n, 7))
    t_rest = np.full(n, np.nan)
    nchk = round(tmax / Thresholds.check)
    if True:
        for k in range(nchk):
            act = np.flatnonzero(~done)
            if len(act) == 0:
                break
            out, _ = rollout.rollout(mjm, datas, state[act], nstep=ksteps, persistent_pool=True)
            last = out[:, -1, :]
            state[act] = last
            qv = last[:, 8:14]
            still = (np.linalg.norm(qv[:, :3], axis=1) < Thresholds.lin) & (
                np.linalg.norm(qv[:, 3:], axis=1) < Thresholds.ang
            )
            cnt[act] = np.where(still, cnt[act] + 1, 0)
            newly = act[cnt[act] >= need]
            final[newly] = state[newly, 1:8]
            t_rest[newly] = (k + 1) * Thresholds.check
            done[newly] = True
    final[~done] = state[~done, 1:8]
    return final, t_rest


# ----------------------------------------------------------------------------- classify


def classify(final, normals, t_rest, V, align_deg=3.0, sink_frac=0.3):
    """Resting face = the face whose outward normal best aligns with -z.

    Returns labels: face index, or -1 not at rest, -2 unresolved (alignment off, e.g. edge), -3 sunk.
    """
    R = quat_to_mat(final[:, 3:7])
    nz = np.einsum("nij,fj->nfi", R, normals)[:, :, 2]  # z component of world normal
    best = np.argmin(nz, axis=1)  # most downward
    ang = np.degrees(np.arccos(np.clip(-nz[np.arange(len(nz)), best], -1, 1)))
    low = np.einsum("nij,kj->nki", R, V)[:, :, 2].min(axis=1)
    height = final[:, 2] + low  # lowest vertex height above floor
    lab = best.copy()
    lab[ang > align_deg] = -2
    lab[height < -sink_frac * np.linalg.norm(V, axis=1).min()] = -3
    lab[np.isnan(t_rest)] = -1
    return lab, ang, height


# ----------------------------------------------------------------------------- commands


def versions():
    import mujoco

    v = {"mujoco": mujoco.__version__}
    try:
        import mujoco_warp  # noqa: F401
        import warp

        v["warp"] = warp.__version__
        from importlib.metadata import version

        v["mujoco_warp"] = version("mujoco-warp")
    except ImportError:
        v["mujoco_warp"] = "absent"
    return v


def cmd_qs(a):
    from resting_jax.forward import resting_probs

    out = {}
    for name in ("die", "cube"):
        body = get_shape(name)[2]
        p, far, fwd = resting_probs(body, 1_000_000)
        out[name] = {"p": p.tolist(), "p_x36": (p * 36).tolist(), "far": far, "forwarded": fwd}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def drop_restitution(zeta, dt, mu=0.5, height=0.15, r=0.012):
    """Restitution of each bounce of a PLA-density sphere: sqrt of successive apex heights."""
    import mujoco

    xml = f"""<mujoco><option timestep="{dt}" gravity="0 0 -{G}" cone="elliptic"/>
    <worldbody><geom type="plane" size="5 5 .1" solref="{TIMECONST} {zeta}" solimp="0.9 0.95 0.0005" friction="{mu} 0.005 0.0001"/>
    <body pos="0 0 {r + height}"><freejoint/><geom type="sphere" size="{r}" density="{RHO}" solref="{TIMECONST} {zeta}" solimp="0.9 0.95 0.0005" friction="{mu} 0.005 0.0001"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    apex, prev = [height], 0.0
    for _ in range(int(1.5 / dt)):
        mujoco.mj_step(m, d)
        if prev > 0 >= d.qvel[2] and d.qpos[2] - r > 1e-3:
            apex.append(float(d.qpos[2] - r))
        prev = d.qvel[2]
    apex = np.array(apex)
    return np.sqrt(apex[1:] / apex[:-1])


def cmd_drop(a):
    res = {}
    for name, zeta in REST_ZETA.items():
        e = drop_restitution(zeta, a.dt, a.mu)
        res[name] = {"zeta": zeta, "e": float(e[0]), "e_per_bounce": e.round(4).tolist()}
        print(name, res[name])
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


def cmd_run(a):
    import mujoco

    Thresholds.lin, Thresholds.ang = a.rest_lin, a.rest_ang
    V, normals, _body = get_shape(a.shape)
    zeta = REST_ZETA[a.rest] if a.rest in REST_ZETA else float(a.rest)
    Vm = (
        V[np.random.default_rng(a.shuffle_vertices).permutation(len(V))]
        if a.shuffle_vertices >= 0
        else V
    )
    xml = mjcf(Vm, a.dt, a.mu, zeta, shape=a.contact, damping=a.damping)
    mjm = mujoco.MjModel.from_xml_string(xml)
    mass = float(mjm.body_mass[1])
    rng = np.random.default_rng(a.seed)
    qpos0, qvel0, h = sample_launch(rng, a.n, V, a.protocol)
    inertia = float(np.mean(mjm.body_inertia[1]))
    e_launch = (
        0.5 * (qvel0[:, :3] ** 2).sum(1) + G * h + 0.5 * inertia / mass * (qvel0[:, 3:] ** 2).sum(1)
    )
    t0 = time.time()
    sim = simulate_warp if a.engine == "warp" else simulate_cpu
    final, t_rest = sim(mjm, qpos0, qvel0, a.tmax)
    wall = time.time() - t0
    lab, _ang, _height = classify(final, normals, t_rest, V)
    F = len(normals)
    counts = [int((lab == f).sum()) for f in range(F)]
    out = {
        "shape": a.shape,
        "engine": a.engine,
        "protocol": a.protocol,
        "mu": a.mu,
        "restitution_setting": a.rest,
        "zeta": zeta,
        "timeconst": TIMECONST,
        "dt": a.dt,
        "joint_damping": a.damping,
        "contact": a.contact,
        "shuffle_vertices": a.shuffle_vertices,
        "tmax": a.tmax,
        "n": a.n,
        "seed": a.seed,
        "mass_kg": mass,
        "scale_diameter_m": DIE_DIAMETER if a.shape == "die" else CUBE_EDGE,
        "counts": counts,
        "not_at_rest": int((lab == -1).sum()),
        "unresolved_alignment": int((lab == -2).sum()),
        "sunk": int((lab == -3).sum()),
        "rest_time_median_s": float(np.nanmedian(t_rest)) if np.isfinite(t_rest).any() else None,
        "rest_time_p99_s": float(np.nanpercentile(t_rest, 99))
        if np.isfinite(t_rest).any()
        else None,
        "mean_launch_energy_per_kg_J": float(e_launch.mean()),
        "wall_s": wall,
        "rolls_per_s": a.n / wall,
        "versions": versions(),
        "thresholds": {k: getattr(Thresholds, k) for k in ("lin", "ang", "sustain", "check")},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "counts",
                    "not_at_rest",
                    "unresolved_alignment",
                    "sunk",
                    "rolls_per_s",
                    "wall_s",
                    "rest_time_median_s",
                )
            }
        )
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("qs")
    s.add_argument("out")
    s = sub.add_parser("drop")
    s.add_argument("out")
    s.add_argument("--dt", type=float, default=0.000125)
    s.add_argument("--mu", type=float, default=0.5)
    s = sub.add_parser("run")
    s.add_argument("--shape", choices=["die", "cube"], default="die")
    s.add_argument("--engine", choices=["warp", "cpu"], default="warp")
    s.add_argument("--contact", choices=["vertex", "mesh"], default="vertex")
    s.add_argument("--protocol", choices=list(PROTOCOLS), default="tabletop")
    s.add_argument("--mu", type=float, default=0.5)
    s.add_argument("--rest", default="mid")
    s.add_argument("--n", type=int, default=20000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--dt", type=float, default=0.000125)
    s.add_argument(
        "--damping", type=float, default=0.0, help="free-joint viscous damping (overdamped control)"
    )
    s.add_argument(
        "--shuffle-vertices", type=int, default=-1, help="diagnostic: permute the mesh vertex order"
    )
    s.add_argument("--rest-lin", type=float, default=Thresholds.lin)
    s.add_argument("--rest-ang", type=float, default=Thresholds.ang)
    s.add_argument("--tmax", type=float, default=6.0)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"qs": cmd_qs, "drop": cmd_drop, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
