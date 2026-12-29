"""Figure for results/momentum-design/report.md: simulated odds against two predictions,
and the drops of real prisms measured by Hurst and Hyde (arXiv:2609.01643)."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce_walk as bw
import pivot
import real_prisms as real
from ladder import norm

OUT = Path(__file__).resolve().parents[1] / "results" / "momentum-design"
INK, SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE, GREY = "#257de0", "#8d8c86"
E = 0.39


def main():
    rs = bw.load(sys.argv[1:])
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.3), facecolor=SURFACE, width_ratios=[1, 1, 0.95])
    sim = [norm(r["n"][E]) for r in rs]
    new = [pivot.odds(r["die"], 3.0, n=40_000, threads=2) for r in rs]
    old = [r["p0"] for r in rs]
    for a, m, c, t in (
        (ax[0], old, GREY, "Ignoring momentum"),
        (ax[1], new, BLUE, "Corner-turning model"),
    ):
        x, y = np.maximum(np.concatenate(m), 1e-4), np.maximum(np.concatenate(sim), 1e-4)
        a.plot([1e-4, 1], [1e-4, 1], color=SOFT, lw=1)
        a.scatter(x, y, s=22, color=c, edgecolor=SURFACE, lw=0.5, alpha=0.85)
        a.set(
            xscale="log",
            yscale="log",
            xlim=(1e-4, 1),
            ylim=(1e-4, 1),
            xlabel="predicted odds of a face",
            ylabel="simulated odds of the same face",
        )
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(color=GRID, lw=0.6)
    rows = list(csv.DictReader(x for x in real.DATA.open() if x[0] != "#"))
    rows.sort(key=lambda r: float(r["height_mm"]) / float(r["circumradius_mm"]))
    tall = [float(r["height_mm"]) / float(r["circumradius_mm"]) for r in rows]
    D = [real.die(float(r["height_mm"]), float(r["circumradius_mm"])) for r in rows]
    base = [(d.labels == 1)[d.stable] for d in D]
    curves = (
        (
            "ignoring momentum",
            GREY,
            [d.momentum_free()[d.stable][b].sum() for d, b in zip(D, base)],
        ),
        (
            "corner-turning",
            BLUE,
            [pivot.odds(d, (1, 10), 40_000)[b].sum() for d, b in zip(D, base)],
        ),
    )
    for (name, c, y), at in zip(curves, ((-1, (4, 30)), (0, (12, 0))), strict=True):
        ax[2].plot(tall, y, color=c, lw=2)
        k, off = at
        ha = "right" if k == -1 else "left"
        ax[2].annotate(name, (tall[k], y[k]), off, textcoords="offset points", ha=ha, color=SOFT)
    y = [int(r["on_base"]) / int(r["rolls"]) for r in rows]
    ax[2].scatter(tall, y, s=46, color=INK, edgecolor=SURFACE, lw=1, zorder=3)
    ax[2].annotate("real drops", (tall[1], y[1]), (10, 4), textcoords="offset points", color=INK)
    ax[2].set(
        xlim=(0.6, 2.6), ylim=(0, 1), xlabel="prism height / radius", ylabel="chance of a pentagon"
    )
    ax[2].set_title("Real pentagonal prisms", loc="left", fontweight="bold")
    ax[2].grid(color=GRID, lw=0.6)
    for a in ax:
        a.set_facecolor(SURFACE)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fresh.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
