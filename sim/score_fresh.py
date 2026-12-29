"""The committed test in results/momentum-design/plan.md: corner-turning model and rivals on fresh shapes.

score_fresh.py FRESH.jsonl ... prints the share of rolls each model puts on the wrong face.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce_walk as bw
import pivot
from ladder import ladder, norm

POWER = {0.39: 2.65, 0.57: 2.49, 0.74: 2.38}  # fitted on slab6, first survey
LADDER = {0.39: 0.58, 0.57: 0.53, 0.74: 0.49}


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def main():
    rs = [r for r in bw.load(sys.argv[1:]) if not r.get("check")]
    for r in rs:
        r["pivot"] = pivot.odds(r["die"], 3.0, n=40_000, threads=2)
        r["spread"] = pivot.odds(r["die"], (1.0, 10.0), n=40_000, threads=2)
    rng = np.random.default_rng(0)
    for e in (0.39, 0.57, 0.74):
        print(
            f"bounce {e}   shapes  momentum-free  power law  ladder  corner-turning [95%]  noise  spread launch  closer than momentum-free"
        )
        for fam in sorted({r["family"] for r in rs}):
            T = []
            for r in (r for r in rs if r["family"] == fam):
                q = norm(r["n"][e])
                n = r["n"][e].sum()
                noise = 0.5 * np.sqrt(2 / np.pi) * np.sqrt(q * (1 - q) * (1 / n + 1 / 40_000)).sum()
                models = (r["p0"], norm(r["p0"] ** POWER[e]), ladder(r["p0"], r["s"], LADDER[e]))
                T.append(
                    [*(tv(m, q) for m in models), tv(r["pivot"], q), noise, tv(r["spread"], q)]
                )
            T = np.array(T)
            B = T[rng.integers(0, len(T), (2000, len(T))), 3].mean(1)
            m, lo, hi = T.mean(0), *np.quantile(B, [0.025, 0.975])
            print(
                f"  {fam:8s} {len(T):5d} {m[0]:12.3f} {m[1]:11.3f} {m[2]:8.3f}"
                f" {m[3]:9.3f} [{lo:.3f}, {hi:.3f}] {m[4]:9.3f} {m[5]:9.3f}"
                f" {int((T[:, 3] < T[:, 0]).sum()):6d}"
            )


if __name__ == "__main__":
    main()
