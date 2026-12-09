#!/usr/bin/env python3
"""plot.py -- Project 5 figures.  python3 plot.py results/results.csv results/apdl_results.csv --outdir figures
  tim_k_blt.png       Tj vs TIM1 conductivity (per BLT) and vs BLT (per k), plus R_TIM1 model line
  contact_res.png     Tj vs interface contact resistance
  voids.png           Tj rise vs void fraction per pattern; delamination gap
  warpage.png         die/lid warpage and gap change per APDL case at 25 degC and at the operating field
  tim_shear.png       TIM shear strain range per cycle per APDL case"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("apdl", nargs="?"); ap.add_argument("--outdir", default="figures")
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
df = pd.read_csv(a.csv)
A = df[df.tag.str.startswith("A_")]
B = df[df.tag.str.startswith("B_")]
base = df[df.tag == "A_k3_t100"]
Tj0 = float(base["Tj_max_C"].iloc[0]) if len(base) else np.nan

if len(A):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a0 = A[(A["rc_tim1"] == 0) & (~A["hotspot"])]
    for t, g in a0.groupby("tim1_t_mm"):
        g = g.sort_values("k_tim1")
        if len(g) >= 2:
            ax[0].plot(g["k_tim1"], g["Tj_max_C"], "o-", label="BLT %g um" % (t * 1000))
    ax[0].set_xscale("log"); ax[0].set_xlabel("TIM1 conductivity (W/m-K)"); ax[0].set_ylabel("Tj,max (degC)"); ax[0].grid(True, which="both", alpha=0.3); ax[0].legend()
    for k, g in a0.groupby("k_tim1"):
        g = g.sort_values("tim1_t_mm")
        if len(g) >= 2:
            ax[1].plot(g["tim1_t_mm"] * 1000, g["Tj_max_C"], "s-", label="k = %g W/m-K" % k)
    ax[1].set_xlabel("bond-line thickness (um)"); ax[1].set_ylabel("Tj,max (degC)"); ax[1].grid(True, alpha=0.3); ax[1].legend()
    fig.suptitle("TIM1 class and bond line, 65 W, 2 m/s"); fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "tim_k_blt.png"), dpi=150)
    rc = A[(A["tim1_t_mm"] == 0.1) & (~A["hotspot"])].sort_values("rc_tim1")
    if rc["rc_tim1"].nunique() >= 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, g in rc.groupby("k_tim1"):
            if g["rc_tim1"].nunique() >= 2:
                ax.plot(g["rc_tim1"] * 1e6, g["Tj_max_C"], "o-", label="k = %g" % k)
        ax.set_xlabel("contact resistance per face (mm2-K/W)"); ax.set_ylabel("Tj,max (degC)"); ax.grid(True, alpha=0.3); ax.legend(); ax.set_title("Interface contact resistance")
        fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "contact_res.png"), dpi=150)

if len(B):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for pat, mk in (("centre", "o-"), ("edge", "s-"), ("corner", "^-"), ("random", "d")):
        g = B[B["mask"].astype(str).str.startswith(pat) & (~B["hotspot"])].sort_values("void_fraction")
        if len(g):
            ax[0].plot(g["void_fraction"] * 100, g["Tj_max_C"] - Tj0, mk, label=pat)
    ax[0].set_xlabel("void fraction of die area (%)"); ax[0].set_ylabel("Tj rise vs no void (K)"); ax[0].grid(True, alpha=0.3); ax[0].legend(); ax[0].set_title("Void pattern")
    d = B[B["delam_t_mm"] > 0].sort_values("delam_t_mm")
    if len(d):
        ax[1].plot(d["delam_t_mm"] * 1000, d["Tj_max_C"] - Tj0, "o-")
    ax[1].set_xlabel("delamination air gap (um)"); ax[1].set_ylabel("Tj rise (K)"); ax[1].grid(True, alpha=0.3); ax[1].set_title("Full-area delamination")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "voids.png"), dpi=150)

if a.apdl and os.path.exists(a.apdl):
    ap_ = pd.read_csv(a.apdl)
    ap_ = ap_[~ap_["validate"].astype(bool)]
    if len(ap_):
        names = list(dict.fromkeys(ap_["name"]))
        s25 = ap_[ap_["step"] == "uniform25"].set_index("name"); sop = ap_[ap_["step"] == "operating"].set_index("name")
        x = np.arange(len(names)); w = 0.2
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.bar(x - 1.5 * w, [s25.loc[n, "die_warp_um"] for n in names], w, label="die warpage 25 C")
        ax.bar(x - 0.5 * w, [sop.loc[n, "die_warp_um"] for n in names], w, label="die warpage operating")
        ax.bar(x + 0.5 * w, [s25.loc[n, "lid_warp_um"] for n in names], w, label="lid warpage 25 C")
        ax.bar(x + 1.5 * w, [sop.loc[n, "gap_corner_um"] - s25.loc[n, "gap_corner_um"] for n in names], w, label="corner gap change 25 C -> operating")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8); ax.set_ylabel("um"); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        ax.set_title("Warpage and die-to-lid gap change per design"); fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "warpage.png"), dpi=150)
        fig, ax = plt.subplots(figsize=(11, 4))
        hi = ap_[ap_["step"] == "cyc3_hi"].set_index("name"); lo = ap_[ap_["step"] == "cyc3_lo"].set_index("name")
        ax.bar(x - 0.2, [abs(hi.loc[n, "tim_shear_max"] - lo.loc[n, "tim_shear_max"]) * 100 for n in names], 0.4, label="TIM shear strain range per cycle (%)")
        ax.bar(x + 0.2, [abs(hi.loc[n, "gap_corner_um"] - lo.loc[n, "gap_corner_um"]) for n in names], 0.4, label="corner gap swing per cycle (um)")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        ax.set_title("Pump-out drivers per thermal cycle"); fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "tim_shear.png"), dpi=150)
print("done ->", a.outdir)
