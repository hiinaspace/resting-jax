"""Figure for results/momentum-design/report.md: the die designed with the corner-turning model."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dice
from design import TARGET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "momentum-design"
INK, SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE, GREY = "#257de0", "#8d8c86"
FACES = ("2 | 12", "3 | 11", "4 | 10", "5 | 9", "6 | 8", "7 | 7")


def draw(a, d, view):
    """Flat-shaded orthographic view with each face's number on it."""
    z = np.array(view, float) / np.linalg.norm(view)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    light = 0.35 * x + 0.6 * y + 0.75 * z
    seen = set()
    for f, n in enumerate(d.N):
        k = int(d.labels[f])
        first = k not in seen
        seen.add(k)
        if n @ z <= 0:
            continue
        P = d.V[d.faces[f]] / dice.SIZE
        c = P.mean(0)
        u = P[0] - c
        w = np.cross(n, u)
        P = P[np.argsort(np.arctan2((P - c) @ w, (P - c) @ u))]
        s = 0.45 + 0.5 * max(0, n @ light / np.linalg.norm(light))
        a.fill(P @ x, P @ y, color=np.array([0.80, 0.86, 0.95]) * s / 0.95, ec=INK, lw=1.2)
        name = FACES[k].split(" | ")[0 if first else 1]
        if n @ z > 0.2:
            a.text(c @ x, c @ y, name, ha="center", va="center", fontsize=8 + 8 * (n @ z))
    a.set_aspect("equal")
    a.axis("off")


def main():
    j = json.loads((ROOT / "examples" / "corner_turning_2d6.json").read_text())
    d = dice.Die(*dice.slabs(j["normals"], j["offsets"]))
    rows = [json.loads(x) for x in (OUT / "data" / "design-check.jsonl").open()]
    got = np.sum([r["pairs"] for r in rows if r["e"] == 0.39 and "seed" in r], 0)
    old = next(
        r
        for r in map(json.loads, (OUT / "data" / "fresh.jsonl").open())
        if r["family"] == "printed"
    )
    was = np.bincount(old["label"], weights=old["sim"]["0.39"], minlength=6)
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4), facecolor=SURFACE, width_ratios=[0.8, 0.8, 1.4])
    draw(ax[0], d, (1, 0.5, 0.6))
    draw(ax[1], d, (-1, -0.5, -0.6))
    ax[0].set_title("The new design, from two sides", loc="left", fontweight="bold")
    i = np.arange(6)
    for k, (p, c, n) in enumerate(((was, GREY, "printed die"), (got, BLUE, "new design"))):
        ax[2].bar(i + 0.4 * k - 0.2, 36 * p / p.sum(), 0.36, color=c, label=n)
    ax[2].hlines(36 * TARGET, i - 0.42, i + 0.42, color=INK, lw=2, label="two real d6")
    ax[2].set_xticks(i, FACES)
    ax[2].set(ylabel="rolls out of 36", xlabel="pair of opposite faces")
    ax[2].set_title("Simulated rolls, restitution 0.39", loc="left", fontweight="bold")
    ax[2].legend(frameon=False, loc="upper left")
    ax[2].grid(axis="y", color=GRID, lw=0.6)
    ax[2].set_axisbelow(True)
    ax[2].set_facecolor(SURFACE)
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "design.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
