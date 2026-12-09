#!/usr/bin/env python3
"""
plot.py -- Project 1 figures from results.csv (written by collect.py).

  python3 plot.py results/results.csv --outdir figures

Makes whichever of these the data supports:
  mesh_study.png      Tj,max and dP vs cell count (same flow, coolant, width)
  rth_vs_flow.png     R_th vs flow rate, one line per channel width
  dp_vs_flow.png      dP and pumping power vs flow rate
  trade_curve.png     R_th vs pumping power with the knee marked
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def knee(x, y):
    """Index of the max-distance point from the chord between the end points (Kneedle-style),
    on log-log axes since both quantities span decades."""
    lx, ly = np.log10(x), np.log10(y)
    p0, p1 = np.array([lx[0], ly[0]]), np.array([lx[-1], ly[-1]])
    d = p1 - p0
    d /= np.linalg.norm(d)
    best, bi = -1, 0
    for i in range(len(x)):
        v = np.array([lx[i], ly[i]]) - p0
        dist = abs(v[0] * d[1] - v[1] * d[0])
        if dist > best:
            best, bi = dist, i
    return bi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--level", default=None, help="mesh level for the sweep plots (default: finest present)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df["converged"].astype(str).str.lower() != "false"] if "converged" in df else df   # keeps True and "osc"

    # ---- mesh study: rows sharing flow/coolant/width/Tin but different level
    key = ["w_mm", "coolant", "flow_lpm", "T_in_C"]
    groups = sorted(df.groupby(key), key=lambda kg: kg[1]["level"].nunique(), reverse=True)
    for k, g in groups:   # the group with the most mesh levels
        if g["level"].nunique() >= 2:
            g = g.sort_values("cells")
            fig, ax1 = plt.subplots(figsize=(6, 4))
            ax1.plot(g["cells"], g["T_die_max_C"], "o-", color="tab:red")
            ax1.set_xscale("log")
            ax1.set_xlabel("cells (half model)")
            ax1.set_ylabel("T_j,max (degC)", color="tab:red")
            ax2 = ax1.twinx()
            ax2.plot(g["cells"], g["dP_kPa"], "s--", color="tab:blue")
            ax2.set_ylabel("dP (kPa)", color="tab:blue")
            ax1.set_title("Mesh independence: w=%g mm, %s, %g L/min, Tin=%g C" % k)
            ax1.grid(True, which="both", alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(args.outdir, "mesh_study.png"), dpi=150)
            print("mesh_study.png", g[["level", "cells", "T_die_max_C", "dP_kPa", "R_th_K_W"]].to_string(index=False))
            break

    if args.level:
        level = args.level
    else:  # the level with the most flow-rate points (ties -> finer)
        cnt = df[df["coolant"] == "pg25"].groupby("level")["flow_lpm"].nunique()
        cells = df.groupby("level")["cells"].max()
        level = sorted(cnt.index, key=lambda l: (cnt[l], cells[l]))[-1]
    sw = df[(df["level"] == level) & (df["coolant"] == "pg25")]
    sw = sw[sw["T_in_C"] == sw["T_in_C"].mode().iloc[0]] if len(sw) else sw
    if sw["flow_lpm"].nunique() >= 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for w, g in sw.groupby("w_mm"):
            g = g.sort_values("flow_lpm")
            ax.plot(g["flow_lpm"], g["R_th_K_W"], "o-", label="w = %g mm" % w)
        ax.set_xlabel("flow rate (L/min)")
        ax.set_ylabel("R_th, junction-to-inlet (K/W)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("R_th vs flow, PG25, %s mesh" % level)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "rth_vs_flow.png"), dpi=150)

        fig, ax = plt.subplots(figsize=(6, 4))
        for w, g in sw.groupby("w_mm"):
            g = g.sort_values("flow_lpm")
            ax.plot(g["flow_lpm"], g["dP_kPa"], "o-", label="dP, w = %g mm" % w)
        ax.set_xlabel("flow rate (L/min)")
        ax.set_ylabel("dP (kPa)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "dp_vs_flow.png"), dpi=150)

        fig, ax = plt.subplots(figsize=(6, 4))
        for w, g in sw.groupby("w_mm"):
            g = g.sort_values("flow_lpm")
            ax.plot(g["flow_lpm"], g["T_die_max_C"], "o-", label="w = %g mm" % w)
        ax.set_xlabel("flow rate (L/min)")
        ax.set_ylabel("T_j,max (degC)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("Die peak temperature vs flow, PG25 25 C inlet, %s mesh" % level)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "tj_vs_flow.png"), dpi=150)

        fig, ax = plt.subplots(figsize=(6, 4))
        for w, g in sw.groupby("w_mm"):
            g = g.sort_values("pump_W")
            x, y = g["pump_W"].values, g["R_th_K_W"].values
            ax.plot(x, y, "o-", label="w = %g mm" % w)
            if len(x) >= 3:
                i = knee(x, y)
                ax.annotate("knee %.2g W, %.4f K/W" % (x[i], y[i]), (x[i], y[i]),
                            textcoords="offset points", xytext=(8, 8), fontsize=8)
                ax.plot(x[i], y[i], "k*", ms=12)
        ax.set_xscale("log")
        ax.set_xlabel("pumping power Q*dP (W)")
        ax.set_ylabel("R_th (K/W)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        ax.set_title("Thermal-hydraulic trade curve")
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "trade_curve.png"), dpi=150)
        print("sweep plots written for level", level)
    print("done ->", args.outdir)


if __name__ == "__main__":
    main()
