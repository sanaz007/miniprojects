#!/usr/bin/env python3
"""plot.py -- Project 6 figures from results/matrix.csv:
  figures/decomposition.png   stacked R_HBM,in / R'_cross / R_HBM,sys per scenario (paper Fig. 5 layout), model vs paper Table I
  figures/basedie_sweep.png   crosstalk vs base-die multiplier: fixed-sensor (Eq. 3), max-sensor, and the crosstalk share (paper Fig. 6)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "matrix.csv"))))
for r in rows:
    for k, v in r.items():
        try:
            r[k] = float(v)
        except (ValueError, TypeError):
            pass
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

PAPER = {("air", "tcb"): (0.271, 0.365, 0.363), ("air", "hcb"): (0.238, 0.357, 0.370),
         ("liquid", "tcb"): (0.279, 0.041, 0.149), ("liquid", "hcb"): (0.243, 0.037, 0.153)}   # R_in, R'cross, R_sys (Table I)
ORDER = [("air", "tcb"), ("air", "hcb"), ("liquid", "tcb"), ("liquid", "hcb")]
LIQ = "p6_liqt"      # headline liquid set: 2 mm Cu plate, h 50 000 (p6_liq = 4 mm plate, h 25 000)
base = [r for r in rows if r["base_mult"] == 1.0 and r["group"] in ("p6_air", LIQ)]
if base:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for i, (src, title) in enumerate((("model", "Fluent model (this work)"), ("paper", "Park et al. Table I (measured)"))):
        xs, labels = [], []
        for j, (cool, bond) in enumerate(ORDER):
            if src == "model":
                m = next((r for r in base if r["cool"] == cool and r["bond"] == bond), None)
                if not m:
                    continue
                v = (m["n_R_hbm_in"], m["n_Rp_cross"], m["n_R_hbm_sys"])
            else:
                v = PAPER[(cool, bond)]
            bot = 0.0
            for val, col, lab in zip(v, ("#5b8def", "#f28e2b", "#1f3a93"), ("R_HBM,in", "R'_GPU→HBM,cross", "R_HBM,sys")):
                ax[i].bar(j, val, bottom=bot, color=col, label=lab if j == 0 else None, width=0.6)
                ax[i].text(j, bot + val / 2, "%.3f" % val, ha="center", va="center", fontsize=8, color="white")
                bot += val
            ax[i].text(j, bot + 0.02, "%.3f" % bot, ha="center", fontsize=9)
            labels.append("%s+%s" % ("Air" if cool == "air" else "Liq", bond.upper()))
            xs.append(j)
        ax[i].set_xticks(xs)
        ax[i].set_xticklabels(labels)
        ax[i].set_title(title)
        ax[i].grid(axis="y", alpha=0.3)
    ax[0].set_ylabel("HBM thermal resistance, normalised to Air+TCB total")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "decomposition.png"), dpi=160)
    print("figures/decomposition.png")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for cool, ls in (("liquid", "-"), ("air", "--")):
    for bond, col in (("tcb", "#1f77b4"), ("hcb", "#ff7f0e")):
        rs = sorted([r for r in rows if r["cool"] == cool and r["bond"] == bond and r["group"] in ("p6_air", LIQ)], key=lambda r: r["base_mult"])
        if not rs:
            continue
        ref = next((r for r in rows if r["cool"] == cool and r["bond"] == "tcb" and r["base_mult"] == 1.0 and r["group"] in ("p6_air", LIQ)), rs[0])
        x = [r["base_mult"] for r in rs]
        ax[0].plot(x, [r["R_cross"] / ref["R_cross"] for r in rs], ls, color=col, marker="o", label="%s %s fixed sensor (Eq. 3)" % (cool, bond.upper()))
        ax[0].plot(x, [r["R_cross_max"] / ref["R_cross_max"] for r in rs], ls, color=col, marker="s", alpha=0.5, label="%s %s hottest sensor" % (cool, bond.upper()))
        if cool == "liquid":
            ax[0].plot(x, [r["Rp_cross"] / ref["Rp_cross"] for r in rs], ls, color=col, marker="D", lw=2.5, alpha=0.8, label="%s %s R' per P_HBM (Eq. 4)" % (cool, bond.upper()))
        ax[1].plot(x, [r["share_cross_pct"] for r in rs], ls, color=col, marker="o", label="%s %s" % (cool, bond.upper()))
ax[0].plot([1, 2, 3], [1.0, 0.79, 0.65], ":", color="k", marker="^", label="paper Fig. 6 TCB (liquid)")
ax[0].plot([1, 2, 3], [0.90, 0.73, 0.61], ":", color="gray", marker="v", label="paper Fig. 6 HCB (liquid)")
ax[0].set_xlabel("HBM base-die power multiplier")
ax[0].set_ylabel("R_GPU→HBM,cross / (TCB, 1x)")
ax[0].set_title("Crosstalk vs base-die power: GPU-normalised R (Eq. 3) is flat,\nHBM-normalised R' (Eq. 4) falls as P_HBM(1x)/P_HBM(m)", fontsize=9)
ax[0].grid(alpha=0.3)
ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("HBM base-die power multiplier")
ax[1].set_ylabel("crosstalk share of (R_HBM,in + R'_cross), %")
ax[1].set_title("Crosstalk share of the package-internal HBM budget\n(paper: ~13 % at 1x → ~5 % at 3x)")
ax[1].grid(alpha=0.3)
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "basedie_sweep.png"), dpi=160)
print("figures/basedie_sweep.png")
