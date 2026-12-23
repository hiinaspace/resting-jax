"""Compare the two launch arms: writes summary.json, tables.md and two figures to
results/launch-memory/. Decision rule in plan.md."""

from __future__ import annotations

import functools
import json
import sys

import launch_memory as lm
import matplotlib as mpl
import numpy as np
from scipy.spatial import cKDTree

mpl.use("Agg")
import matplotlib.pyplot as plt

TV_MAX, RATIO = 0.03, (0.80, 1.25)
BOOT = 4000
DIE = lm.Die()
rng = np.random.default_rng(12345)


class Basins:
    """Static basin of a direction, by nearest neighbour in a dense labelled cloud."""

    def __init__(self, n=200_000):
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        ph, r = i * np.pi * (3 - np.sqrt(5)), np.sqrt(1 - z * z)
        self.P = np.c_[r * np.cos(ph), r * np.sin(ph), z]
        cache = lm.HERE / "build" / f"basins_{n}.npy"
        if not cache.exists():
            np.save(cache, np.concatenate([DIE.basin(b) for b in np.array_split(self.P, 20)]))
        self.face = np.load(cache)
        self.h = (self.P @ DIE.V.T).max(axis=1)
        self.tree = cKDTree(self.P)

    def __call__(self, n):
        return self.face[self.tree.query(n)[1]]


@functools.cache
def load(engine, arm, e, dt):
    """All seeds of one condition. Of the crossings, keep the 2/12 saddle for every throw and the
    whole ladder for the first seed."""
    hits = sorted((lm.OUT / "runs").glob(f"{engine}_{arm}_e{e}_mu0.5_dt{dt:g}_n*_s*.npz"))
    if not hits:
        return None
    parts = []
    for h in hits:
        z = np.load(h)
        rec, levels = z["rec"], z["levels"]
        lev = int(np.argmin(np.abs(levels - DIE.esc[0] * lm.G)))
        parts.append(
            (
                z["face"],
                z["info"],
                rec[:, lev, :3].copy(),
                rec[:50_000].copy() if not parts else None,
            )
        )
    face, info, at = (np.concatenate([p[i] for p in parts]) for i in range(3))
    return {"face": face, "info": info, "saddle": at, "rec": parts[0][3], "levels": levels}


def tv(p, q):
    return 0.5 * np.abs(p / p.sum(-1, keepdims=True) - q / q.sum(-1, keepdims=True)).sum(-1)


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def resample(c):
    return rng.multinomial(c.sum(), c / c.sum(), BOOT)


def compare_counts(a, b):
    """TV with interval, its value if the arms were identical, and the 2/12 ratio a/b."""
    A, B = resample(a), resample(b)
    pool = (a + b) / (a + b).sum()
    null = tv(rng.multinomial(a.sum(), pool, BOOT), rng.multinomial(b.sum(), pool, BOOT))
    ratio = (A[:, 0] / a.sum()) / (B[:, 0] / b.sum())
    return {
        "tv": float(tv(a, b)),
        "tv_ci": ci(tv(A, B)),
        "tv_noise_median": float(np.median(null)),
        "tv_noise_97.5": float(np.percentile(null, 97.5)),
        "ratio_2_12": float(a[0] / a.sum() / (b[0] / b.sum())),
        "ratio_2_12_ci": ci(ratio),
    }


def capture(r, basins):
    """At the last fall through the lowest 2/12 saddle: (throws in the two basins that meet
    there, those of them inside the 2/12 well)."""
    _, f, g, _ = next(s for s in DIE.saddles if 0 in s[1:3])
    at = basins(r["saddle"])
    near = np.isin(at % 6, (f % 6, g % 6)) & (
        np.isin(at, (f, g)) | np.isin(at, ((f + 6) % 12, (g + 6) % 12))
    )
    well = np.isin(r["face"], (0, 6))
    return int(near.sum()), int((near & well).sum()), int((~near & well).sum())


def verdict(c):
    lo, hi = zip(*(c[k] for k in ("tv_ci", "ratio_2_12_ci", "capture_ratio_ci")), strict=True)
    if hi[0] < TV_MAX and all(lo[k] > RATIO[0] and hi[k] < RATIO[1] for k in (1, 2)):
        return "forgets"
    if lo[0] > TV_MAX or any(hi[k] < RATIO[0] or lo[k] > RATIO[1] for k in (1, 2)):
        return "remembers"
    return "undecided"


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    x = np.r_[a, b]
    fa, fb = (np.searchsorted(s, x, side="right") / len(s) for s in (a, b))
    return float(np.abs(fa - fb).max())


def ladder(r, basins, n=50_000):
    """Per energy level: basin occupancy, horizontal share of kinetic energy, |yaw spin|."""
    out = []
    for k in range(len(r["levels"])):
        x = r["rec"][:n, k]
        x = x[np.isfinite(x[:, 0])]
        ke = x[:, 3:6].sum(1)
        occ = np.bincount(basins(x[:, :3]) % 6, minlength=6)
        out.append({"occ": occ, "h": x[:, 3] / ke, "rot": x[:, 5] / ke, "yaw": np.abs(x[:, 6])})
    return out


def occupancy_models(basins, level_h):
    """Share of the 2/12 wells at the saddle energy if density ~ (E - g h)^k over what is open."""
    out = {}
    for k in (0, 0.5, 1, 2, 3):
        w = np.clip(level_h - basins.h, 0, None)
        w = np.where(w > 0, w**k, 0)
        esc_angle = np.arccos(DIE.d[0] / DIE.esc[0])
        well = np.zeros(len(w), bool)
        for f in (0, 6):
            well |= (basins.P @ DIE.N[f] > np.cos(esc_angle)) & (basins.face == f)
        out[str(k)] = float(w[well].sum() / w.sum())
    return out


def main():
    basins = Basins()
    static = lm.pairs(basins.face)
    unit = DIE.d[0] * lm.G
    rows, lad = [], {}
    for engine, dts in (("rigid", (1e-4, 5e-5)), ("mujoco", (1.25e-4, 6.25e-5))):
        for dt in dts:
            for e in lm.ZETA:
                a, b = load(engine, "spin", e, dt), load(engine, "slide", e, dt)
                if a is None or b is None:
                    continue
                pa, pb = lm.pairs(a["face"]), lm.pairs(b["face"])
                c = compare_counts(pa, pb)
                (na, ka, xa), (nb, kb, xb) = capture(a, basins), capture(b, basins)
                ra = rng.binomial(na, ka / na, BOOT) / na
                rb = rng.binomial(nb, kb / nb, BOOT) / nb
                c |= {
                    "capture": [ka / na, kb / nb],
                    "capture_n": [na, nb],
                    "capture_outside_pair": [xa, xb],
                    "capture_ratio": (ka / na) / (kb / nb),
                    "capture_ratio_ci": ci(ra / rb),
                }
                anti = []
                for r in (a, b):
                    m = np.bincount(r["face"][r["face"] >= 0], minlength=12)
                    anti.append(float(((m[:6] - m[6:]) ** 2 / (m[:6] + m[6:])).sum()))
                same = np.mean(a["face"] % 6 == b["face"] % 6)
                chance = float((pa / pa.sum()) @ (pb / pb.sum()))
                rows.append(
                    {
                        "engine": engine,
                        "dt": dt,
                        "e": e,
                        "n": [len(a["face"]), len(b["face"])],
                        "x36": [(18 * p / p.sum()).tolist() for p in (pa, pb)],
                        "counts": [pa.tolist(), pb.tolist()],
                        "untrapped": [int((r["face"] < 0).sum()) for r in (a, b)],
                        "antipodal_chi2_6dof": anti,
                        "same_outcome_minus_chance": float(same - chance),
                        "trap_time_median": [float(np.nanmedian(r["info"][:, 0])) for r in (a, b)],
                        **c,
                        "verdict": verdict(c),
                    }
                )
                if engine == "rigid" and dt == dts[0]:
                    lad[e] = [ladder(r, basins) for r in (a, b)]
                    lad["levels"] = a["levels"]
    drops = {}
    for e in lm.ZETA:
        d, b = load("rigid", "drop", e, 1e-4), load("rigid", "slide", e, 1e-4)
        if d is not None and b is not None:
            drops[str(e)] = compare_counts(lm.pairs(d["face"]), lm.pairs(b["face"]))
    out = {
        "static_x36": (18 * static / static.sum()).tolist(),
        "rows": rows,
        "drop_vs_slide": drops,
        "well_share_models": occupancy_models(basins, DIE.esc[0]),
    }

    out["axis"] = []  # odds of 2, 3, 11 or 12 relative to slide, rigid
    for e in lm.ZETA:
        for arm, dt in (("spin", 1e-4), ("top", 1e-4), ("tumble", 1e-4), ("top", 5e-5)):
            a, b = (load("rigid", k, e, dt) for k in (arm, "slide"))
            if a is None:
                continue
            (ka, na), (kb, nb) = (
                (np.isin(r["face"] % 6, (0, 1)).sum(), len(r["face"])) for r in (a, b)
            )
            r = float(ka / na / (kb / nb))
            half = 1.96 * np.sqrt(1 / ka - 1 / na + 1 / kb - 1 / nb)
            out["axis"].append(
                {
                    "arm": arm,
                    "dt": dt,
                    "e": e,
                    "ratio": r,
                    "ci": [r * np.exp(-half), r * np.exp(half)],
                    "x36": (18 * lm.pairs(a["face"]) / na).tolist(),
                    **compare_counts(lm.pairs(a["face"]), lm.pairs(b["face"])),
                }
            )

    def shallow_ratio(name_a, name_b):
        k, n = zip(
            *(
                (np.isin(f % 6, (0, 1)).sum(), len(f))
                for f in (
                    np.load(lm.OUT / "runs" / f"{x}_e0.39_mu0.5_dt0.000125_n50000_s1.npz")["face"]
                    for x in (name_a, name_b)
                )
            ),
            strict=True,
        )
        r = float(k[0] / n[0] / (k[1] / n[1]))
        half = 1.96 * np.sqrt(1 / k[0] - 1 / n[0] + 1 / k[1] - 1 / n[1])
        return [r, r * np.exp(-half), r * np.exp(half)]

    t = "torsion0.0002_mujoco"
    out["mujoco_axis_e0.39"] = {
        "top/slide": shallow_ratio("mujoco_top", "mujoco_slide"),
        "top/slide, torsional friction": shallow_ratio(f"{t}_top", f"{t}_slide"),
        "tumble/slide, torsional friction": shallow_ratio(f"{t}_tumble", f"{t}_slide"),
    }

    if lad:
        x = (lad["levels"] - DIE.esc[0] * lm.G) / unit
        out["ladder_excess"] = x.tolist()
        out["ladder"] = {}
        for e in lm.ZETA:
            if e not in lad:
                continue
            A, B = lad[e]
            out["ladder"][str(e)] = {
                "basin_tv": [float(tv(p["occ"], q["occ"])) for p, q in zip(A, B, strict=True)],
                **{
                    k: [ks(p[k], q[k]) for p, q in zip(A, B, strict=True)]
                    for k in ("h", "rot", "yaw")
                },
                "h_share_median": [[float(np.median(p["h"])) for p in s] for s in (A, B)],
                "occ_x36": [[(18 * p["occ"] / p["occ"].sum()).tolist() for p in s] for s in (A, B)],
            }
    (lm.OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    tables(out)
    figures(out)


def tables(o):
    t = [
        "| engine | dt (us) | e | n per arm | TV [95%] | TV if identical, median | 2/12 ratio spin/slide [95%] | capture spin, slide | capture ratio [95%] | verdict |",
        "|" + "---|" * 10,
    ]
    for r in o["rows"]:
        a, b = r["capture"]
        t.append(
            f"| {r['engine']} | {r['dt'] * 1e6:g} | {r['e']} | {r['n'][0]} | {r['tv']:.4f} [{r['tv_ci'][0]:.4f}, {r['tv_ci'][1]:.4f}] | {r['tv_noise_median']:.4f} "
            f"| {r['ratio_2_12']:.2f} [{r['ratio_2_12_ci'][0]:.2f}, {r['ratio_2_12_ci'][1]:.2f}] | {a:.4f}, {b:.4f} "
            f"| {r['capture_ratio']:.2f} [{r['capture_ratio_ci'][0]:.2f}, {r['capture_ratio_ci'][1]:.2f}] | {r['verdict']} |"
        )
    t += ["", "Outcomes, x36 per face", ""]
    t += ["| engine | dt (us) | e | arm | " + " | ".join(lm.LABELS) + " |", "|" + "---|" * 10]
    for r in o["rows"]:
        for arm, p in zip(("spin", "slide"), r["x36"], strict=True):
            t.append(
                f"| {r['engine']} | {r['dt'] * 1e6:g} | {r['e']} | {arm} | "
                + " | ".join(f"{v:.3f}" for v in p)
                + " |"
            )
    (lm.OUT / "tables.md").write_text("\n".join(t) + "\n")
    print("\n".join(t))


INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"


BELOW = {
    "frameon": False,
    "fontsize": 8,
    "labelcolor": MUTED,
    "loc": "upper center",
    "bbox_to_anchor": (0.5, -0.1),
    "ncol": 2,
}


def point(ax, x, y, ci, col, hollow, label=None):
    ax.plot([x, x], ci, color=col, lw=2, solid_capstyle="round")
    ax.plot(x, y, "o", ms=7, color=col, mfc="white" if hollow else col, mew=1.6, label=label)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def figures(o):
    plt.rcParams["font.family"] = "DejaVu Sans"
    rows = o["rows"]
    # 1: effect sizes against the decision limits, and the spin-axis test
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    names = {
        ("rigid", 0): "rigid impacts",
        ("rigid", 1): "rigid impacts, half step",
        ("mujoco", 0): "MuJoCo",
        ("mujoco", 1): "MuJoCo, half step",
    }
    dts = {k: sorted({r["dt"] for r in rows if r["engine"] == k}, reverse=True) for k, _ in names}
    spec = [
        ("tv", "tv_ci", "Total variation, spin vs slide"),
        ("ratio_2_12", "ratio_2_12_ci", "2/12 probability, spin / slide"),
    ]
    for p, (k, kc, title) in enumerate(spec):
        style(ax[p], title)
        for r in rows:
            half = dts[r["engine"]].index(r["dt"])
            j = list(names).index((r["engine"], half))
            i = list(lm.ZETA).index(r["e"])
            point(ax[p], i + (j - 1.5) * 0.16, r[k], r[kc], BLUE if j < 2 else ORANGE, half)
        for y in [TV_MAX] if k == "tv" else RATIO:
            ax[p].axhline(y, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=0)
            ax[p].text(2.75, y, f"limit {y:.2f}", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax[0].set_ylim(0, 0.034)
    ax[1].axhline(1, color=MUTED, lw=0.8, zorder=0)
    ax[1].set_ylim(0.7, None)
    handles = [
        plt.Line2D([], [], marker="o", ms=7, mew=1.6, lw=2, color=c, mfc="white" if h else c)
        for c, h in ((BLUE, 0), (BLUE, 1), (ORANGE, 0), (ORANGE, 1))
    ]
    ax[0].legend(handles, names.values(), **BELOW)
    style(ax[2], "2, 3, 11 or 12, relative to slide")
    arms = [
        ("top", AQUA, "spin axis vertical"),
        ("spin", BLUE, "spin axis random"),
        ("tumble", YELLOW, "spin axis horizontal"),
    ]
    for j, (arm, col, name) in enumerate(arms):
        for i, e in enumerate(lm.ZETA):
            if [arm, e] in [[x["arm"], x["e"]] for x in o["axis"]]:
                r = next(
                    x for x in o["axis"] if x["arm"] == arm and x["e"] == e and x["dt"] == 1e-4
                )
                point(
                    ax[2], i + (j - 1) * 0.2, r["ratio"], r["ci"], col, 0, name if i == 0 else None
                )
    ax[2].axhline(1, color=MUTED, lw=0.8, zorder=0)
    if o["axis"]:
        ax[2].legend(**BELOW)
    for a in ax:
        a.set_xticks(range(3), [f"e = {e}" for e in lm.ZETA])
        a.set_xlim(-0.5, 2.8)
    fig.savefig(lm.OUT / "effect.png", dpi=160)
    # 2: what is remembered as energy falls
    if "ladder" not in o:
        return
    x = np.array(o["ladder_excess"])
    keep = x > 0.02
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True, sharey=True)
    for p, (e, r) in enumerate(o["ladder"].items()):
        style(ax[p], f"e = {e}")
        for key, col, name in (
            ("h", ORANGE, "horizontal share of motion"),
            ("yaw", AQUA, "spin about the vertical"),
            ("basin_tv", BLUE, "which face it leans over"),
        ):
            y = np.array(r[key])[keep]
            ax[p].plot(x[keep], y, color=col, lw=2, marker="o", ms=5, label=name)
        ax[p].set_xscale("log")
        ax[p].invert_xaxis()
        ax[p].set_xticks([10, 1, 0.1], ["10", "1", "0.1"])
        ax[p].minorticks_off()
        ax[p].set_xlabel(
            "energy left above the 2/12 saddle (units of m g d)", fontsize=8, color=MUTED
        )
    ax[0].set_ylabel("difference between the arms (0 to 1)", fontsize=8, color=MUTED)
    ax[0].set_ylim(0, None)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        frameon=False,
        fontsize=8,
        labelcolor=MUTED,
        loc="outside lower center",
        ncol=3,
    )
    fig.savefig(lm.OUT / "memory.png", dpi=160)


if __name__ == "__main__":
    sys.exit(main())
