"""Summarise results/momentum-sim/*.json: tables and one figure.

usage: analyze.py [RESULTS_DIR]   (writes tables.md and momentum_sim.png into RESULTS_DIR)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / "results" / "momentum-sim"
)
LABELS = ["2/12", "3/11", "4/10", "5/9", "6/8", "7/7"]


def wilson(c, n, z=1.96):
    p = c / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def load():
    qs = json.loads((D / "quasistatic.json").read_text())
    runs = []
    for f in sorted(D.glob("*_n*.json")):
        r = json.loads(f.read_text())
        r["file"] = f.name
        runs.append(r)
    rest = json.loads((D / "restitution_dt1.25e-4.json").read_text())
    return qs, runs, {v["zeta"]: v["e_height"] for v in rest.values()}


def resolved(r):
    return sum(r["counts"])


def ratio_2_12(r, qs):
    c = np.array(r["counts"])
    n = resolved(r)
    k = c[0] + c[6]
    q = qs["die"]["p"][0] + qs["die"]["p"][6]
    lo, hi = wilson(k, n)
    return (k / n) / q, lo / q, hi / q


def antipodal_chi2(r):
    c = np.array(r["counts"])
    a, b = c[: len(c) // 2], c[len(c) // 2 :]
    s = a + b
    ok = s > 0
    return float((((a - b) ** 2) / np.where(ok, s, 1))[ok].sum()), int(ok.sum())


def main():
    qs, runs, e_of = load()
    out = ["## All conditions\n"]
    out.append(
        "| engine | shape | protocol | mu | e | dt | n | seed | at rest | not at rest | unresolved | sunk | 2/12 ratio (95% CI) | antipodal chi2 (dof) | rolls/s | launch E (J/kg) |"
    )
    out.append("|" + "---|" * 16)
    for r in runs:
        chi2, dof = antipodal_chi2(r)
        if r["shape"] == "die":
            rr, lo, hi = ratio_2_12(r, qs)
            rat = f"{rr:.3f} ({lo:.3f} to {hi:.3f})"
        else:
            rat = "-"
        out.append(
            f"| {r['engine']} | {r['shape']} | {r['protocol']} | {r['mu']} | {e_of.get(r['zeta'], float('nan')):.2f} | {r['dt']:g} | {r['n']} | {r['seed']} | {resolved(r)} | {r['not_at_rest']} | {r['unresolved_alignment']} | {r['sunk']} | {rat} | {chi2:.1f} ({dof}) | {r['rolls_per_s']:.0f} | {r['mean_launch_energy_per_kg_J']:.2f} |"
        )
    out.append(
        "\n## 2/12 ratio across the sweep (simulated / quasi-static, 50k rolls each, 95% CI)\n"
    )
    out.append("| protocol | mu | restitution | e | warp | cpu |")
    out.append("|---|---|---|---|---|---|")
    sw = [
        r
        for r in runs
        if r["shape"] == "die"
        and r["dt"] == 1.25e-4
        and r["n"] == 50000
        and r["seed"] >= 100
        and not r.get("joint_damping", 0)
    ]
    keys = sorted(
        {(r["protocol"], r["mu"], r["restitution_setting"]) for r in sw},
        key=lambda k: (
            ["gentle", "tabletop", "energetic"].index(k[0]),
            k[1],
            ["low", "mid", "high"].index(k[2]),
        ),
    )
    for pr, mu, rs_ in keys:
        cell = {}
        for r in sw:
            if (r["protocol"], r["mu"], r["restitution_setting"]) == (pr, mu, rs_):
                rr, lo, hi = ratio_2_12(r, qs)
                cell[r["engine"]] = f"{rr:.3f} ({lo:.3f}-{hi:.3f})"
                e = e_of.get(r["zeta"], float("nan"))
        out.append(
            f"| {pr} | {mu} | {rs_} | {e:.2f} | {cell.get('warp', '-')} | {cell.get('cpu', '-')} |"
        )
    (D / "tables.md").write_text("\n".join(out) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    main_runs = [
        r
        for r in runs
        if r["shape"] == "die"
        and r["protocol"] == "tabletop"
        and r["mu"] == 0.5
        and r["restitution_setting"] == "mid"
        and r["n"] >= 100000
        and r["dt"] == 1.25e-4
        and r.get("shuffle_vertices", -1) < 0
    ]
    a = ax[0, 0]
    x = np.arange(6)
    q = np.array(qs["die"]["p_x36"])
    a.bar(x - 0.27, (q[:6] + q[6:]) / 2, 0.27, label="quasi-static", color="0.6")
    for i, r in enumerate(sorted(main_runs, key=lambda r: r["engine"])):
        c = np.array(r["counts"])
        n = resolved(r)
        p = 36 * (c[:6] + c[6:]) / 2 / n
        lh = [wilson((c[j] + c[j + 6]) / 2, n) for j in range(6)]
        err = np.array(
            [p - 36 * np.array([l for l, _ in lh]), 36 * np.array([h for _, h in lh]) - p]
        )
        a.bar(
            x + 0.27 * i,
            p,
            0.27,
            yerr=err,
            capsize=2,
            label=f"simulated, {r['engine']} (n={r['n']})",
        )
    a.set_xticks(x, LABELS)
    a.set_ylabel("probability per face x 36")
    a.set_title("Main condition: tabletop, mu 0.5, e about 0.3")
    a.legend(fontsize=7)
    sweep = [
        r
        for r in runs
        if r["shape"] == "die"
        and r["dt"] == 1.25e-4
        and r["n"] == 50000
        and r["seed"] >= 100
        and not r.get("joint_damping", 0)
    ]
    cols = {0.3: "tab:blue", 0.6: "tab:green", 1.0: "tab:red"}
    for ai, proto in zip(
        (ax[0, 1], ax[1, 0], ax[1, 1]), ("gentle", "tabletop", "energetic"), strict=True
    ):
        for eng, mk, ls in (("warp", "o", "-"), ("cpu", "x", "--")):
            rs = [r for r in sweep if r["protocol"] == proto and r["engine"] == eng]
            for mu in sorted({r["mu"] for r in rs}):
                pts = sorted(
                    [(e_of.get(r["zeta"], np.nan), *ratio_2_12(r, qs)) for r in rs if r["mu"] == mu]
                )
                e, m, lo, hi = zip(*pts, strict=True)
                ai.errorbar(
                    np.array(e) + (0.008 if eng == "cpu" else 0),
                    m,
                    yerr=[np.array(m) - lo, np.array(hi) - m],
                    marker=mk,
                    ls=ls,
                    capsize=3,
                    label=f"mu {mu} {eng}",
                    color=cols.get(mu),
                    alpha=0.9 if eng == "warp" else 0.6,
                )
        ai.axhline(1, color="k", lw=0.8, ls=":")
        ai.set_xlabel("measured restitution of the contact setting")
        ai.set_ylabel("simulated / quasi-static, 2 and 12 faces")
        rs = [r for r in sweep if r["protocol"] == proto]
        E = np.mean([r["mean_launch_energy_per_kg_J"] for r in rs]) if rs else float("nan")
        ai.set_title(f"{proto} (mean launch energy {E:.1f} J/kg)")
        ai.set_yscale("log")
        ai.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(D / "momentum_sim.png", dpi=130)
    print((D / "tables.md").read_text())


if __name__ == "__main__":
    main()
