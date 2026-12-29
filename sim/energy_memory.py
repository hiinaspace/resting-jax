"""Does launch memory fade as a power of throw energy? One job: energy_memory.py E ARM SCALE N DT CFL SEED"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice

ROOT = Path(__file__).resolve().parents[1]
KE, H = 0.5, 0.05  # J/kg and m at scale 1: equal kinetic and potential energy


def printed():
    j = json.loads((ROOT / "examples/top_reading_2d6_result.json").read_text())
    return dice.Die(*dice.slabs(j["normals"], j["offsets"]))


def launches(d, arm, scale, n, seed):
    """Kinetic and potential energy both times `scale`; arms share orientation and directions."""
    share = 0.1 if arm == "slide" else 0.9
    dice.THROWS["_"] = {
        "h": (H * scale,) * 2,
        "v": (np.sqrt(2 * KE * scale * (1 - share)),) * 2,
        "w": (1.0, 1.0),
        "axis": {"top": "vertical", "tumble": "horizontal"}.get(arm),
    }
    q, v = dice.launch(d, "_", n, seed)
    v[:, 3:] *= np.sqrt(2 * KE * scale * share / (v[:, 3:] ** 2 @ d.inertia))[:, None]
    return q, v


def main():
    e, arm, scale, n, dt, cfl, seed = sys.argv[1:8]
    mu, tmax = (float(x) for x in (sys.argv[8:] or (0.5, 60)))
    d = printed()
    face, info = d.simulate(
        *launches(d, arm, float(scale), int(n), int(seed)),
        e=float(e),
        mu=mu,
        dt=float(dt),
        cfl=float(cfl),
        tmax=tmax,
    )
    ok = face >= 0
    print(
        json.dumps(
            {
                "e": float(e),
                "arm": arm,
                "mu": mu,
                "scale": float(scale),
                "dt": float(dt),
                "cfl": float(cfl),
                "seed": int(seed),
                "undecided": int((~ok).sum()),
                "impacts": float(np.nanmedian(info[:, 1])),
                "t": float(np.nanmedian(info[:, 0])),
                "counts": np.bincount(d.labels[face[ok]], minlength=6).tolist(),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
