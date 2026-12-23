"""Exploratory, not in plan.md: which part of the state carries the launch memory?

At one energy level, group throws by some of their state and ask whether the launch arm still
changes the odds of a shallow face (2, 3, 11 or 12) within the groups. The Mantel-Haenszel risk
ratio spin/slide goes to 1 when the grouped variables explain the launch effect.
"""

import json

import launch_memory as lm
import numpy as np
from analyze_launch_memory import Basins

LEVEL = 0.5  # energy above the 2/12 saddle, units of g * (2/12 height)
GROUPS = {
    "nothing": [],
    "face leaned over": ["basin"],
    "horizontal share": ["h"],
    "vertical-axis spin": ["yaw"],
    "horizontal share, vertical-axis spin": ["h", "yaw"],
    "those two and face leaned over": ["h", "yaw", "basin"],
}


def main():
    die, basins, out = lm.Die(), Basins(), {}
    for e in lm.ZETA:
        cols = {k: [] for k in ("arm", "hit", "h", "yaw", "basin")}
        for arm in ("spin", "slide"):
            for f in sorted((lm.OUT / "runs").glob(f"rigid_{arm}_e{e}_mu0.5_dt0.0001_n200000_s*")):
                z = np.load(f)
                excess = (z["levels"] / lm.G - die.esc[0]) / die.d[0]
                x = z["rec"][:, int(np.abs(excess - LEVEL).argmin())]
                cols["arm"].append(np.full(len(x), arm == "spin"))
                cols["hit"].append(np.isin(z["face"] % 6, (0, 1)))
                cols["h"].append(x[:, 3] / x[:, 3:6].sum(1))
                cols["yaw"].append(np.abs(x[:, 6]))
                cols["basin"].append(basins(x[:, :3]) % 6)
        c = {k: np.concatenate(v) for k, v in cols.items()}
        for k in ("h", "yaw"):  # 12 equal-count bins
            c[k] = np.searchsorted(np.quantile(c[k], np.arange(1, 12) / 12), c[k])
        out[str(e)] = {}
        for name, keys in GROUPS.items():
            g = np.zeros(len(c["arm"]), int)
            for k in keys:
                g = g * 12 + c[k]
            _, g = np.unique(g, return_inverse=True)
            G = g.max() + 1
            a, b = c["arm"], c["hit"]
            n1, n0 = np.bincount(g[a], minlength=G), np.bincount(g[~a], minlength=G)
            k1, k0 = np.bincount(g[a & b], minlength=G), np.bincount(g[~a & b], minlength=G)
            n = n1 + n0
            R, S = (k1 * n0 / n).sum(), (k0 * n1 / n).sum()
            var = ((n1 * n0 * (k1 + k0) - k1 * k0 * n) / n**2).sum() / (R * S)
            lo, hi = R / S * np.exp(np.array([-1.96, 1.96]) * np.sqrt(var))
            out[str(e)][name] = [R / S, lo, hi]
            print(e, f"{name:38s} {R / S:.3f} [{lo:.3f}, {hi:.3f}]")
    (lm.OUT / "carrier.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
