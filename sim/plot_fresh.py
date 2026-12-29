"""Figure for results/momentum-design/report.md: fresh shapes, simulated odds against two predictions."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounce_walk as bw
import pivot
from ladder import norm

OUT = Path(__file__).resolve().parents[1] / "results" / "momentum-design"
INK, SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE, GREY = "#257de0", "#8d8c86"
NAMES = {
    "slab7": "14 faces",
    "slab8": "16 faces",
    "prism": "prisms",
    "tet": "asymmetric",
    "printed": "printed 2d6",
    "flat": "flatter 2d6",
}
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
    fams = [f for f in NAMES if any(r["family"] == f for r in rs)]
    for i, f in enumerate(fams[::-1]):
        k = [j for j, r in enumerate(rs) if r["family"] == f]
        p = [np.mean([50 * np.abs(m[j] - sim[j]).sum() for j in k]) for m in (old, new)]
        ax[2].plot(p, [i, i], color=GRID, lw=2, zorder=1)
        for v, c in zip(p, (GREY, BLUE), strict=True):
            ax[2].scatter(v, i, s=64, color=c, edgecolor=SURFACE, lw=1.5, zorder=2)
            ax[2].annotate(
                f"{v:.0f}%",
                (v, i),
                (0, 8),
                textcoords="offset points",
                ha="center",
                color=SOFT,
                fontsize=9,
            )
    ax[2].set_yticks(range(len(fams)), [NAMES[f] for f in fams[::-1]])
    ax[2].set(
        xlim=(0, None), ylim=(-0.5, len(fams) - 0.3), xlabel="share of rolls on the wrong face, %"
    )
    ax[2].set_title("Error by kind of shape", loc="left", fontweight="bold")
    ax[2].grid(axis="x", color=GRID, lw=0.6)
    for a in ax:
        a.set_facecolor(SURFACE)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fresh.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
