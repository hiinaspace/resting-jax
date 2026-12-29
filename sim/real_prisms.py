"""Pentagonal prisms dropped by Hurst and Hyde, against three models. real_prisms.py [SIM_THROWS]"""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice
import pivot

DATA = Path(__file__).parents[1] / "results/momentum-design/data/pentagonal-drops.csv"


def die(h, r):
    a = 2 * np.pi * np.arange(5) / 5
    V = np.vstack([np.c_[r * np.cos(a), r * np.sin(a), np.full(5, z)] for z in (-h / 2, h / 2)])
    return dice.Die(V, lambda N: (np.abs(N[:, 2]) > 0.5).astype(int))


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rows = list(csv.DictReader(x for x in DATA.open() if x[0] != "#"))
    names = ["measured", "momentum-free", "corner-turning", "spread launch"] + [
        "bounce .39",
        ".57",
        ".74",
    ] * (m > 0)

    def one(r):
        d = die(float(r["height_mm"]), float(r["circumradius_mm"]))
        s, base = d.stable, d.labels == 1
        out = [int(r["on_base"]) / int(r["rolls"]), d.momentum_free()[base].sum()]
        out.append(pivot.odds(d, 3.0, 40_000)[base[s]].sum())
        out.append(pivot.odds(d, (1.0, 10.0), 40_000)[base[s]].sum())
        for e in (0.39, 0.57, 0.74) if m else ():
            f, _ = d.simulate(*dice.launch(d, "tabletop", m), e=e, mu=0.5, cfl=0.01, threads=1)
            out.append(base[f[f >= 0]].mean())
        return out

    with ThreadPoolExecutor(4) as pool:
        T = np.array(list(pool.map(one, rows)))
    print("die   ", *(f"{n:>14s}" for n in names))
    for r, t in zip(rows, T, strict=True):
        print(f"{r['die']:6s}", *(f"{x:14.3f}" for x in t))
    print("mean error", *(f"{x:.3f}" for x in np.abs(T[:, 1:] - T[:, :1]).mean(0)))


if __name__ == "__main__":
    main()
