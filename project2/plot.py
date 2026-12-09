#!/usr/bin/env python3
"""
plot.py -- Project 2 figures from results.csv (collect.py output).

  python3 plot.py results/results.csv --outdir figures

  mesh_study.png        Tj,max and dP vs cell count (same pitch, velocity, models)
  tj_vs_velocity.png    Tj and theta_JA vs approach velocity (per pitch)
  fin_pitch.png         Tj and dP vs fin pitch at the baseline velocity (the optimum)
  resistance_ladder.png series resistance breakdown for the baseline case
  tim2_sensitivity.png  Tj vs TIM2 conductivity
  tool_comparison.png   Fluent vs Icepak theta_JA where both exist (tags starting with 'ice_')
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--level", default=None)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df["converged"].astype(str).str.lower() != "false"]
    flu = df[~df["tag"].str.startswith("ice_")]
    ice = df[df["tag"].str.startswith("ice_")]

    # ---- mesh study: forced, same pitch/vel/turb/rad, several levels
    key = ["bc", "pitch_mm", "vel", "turb", "rad", "k_tim2"]
    groups = sorted(flu.groupby(key), key=lambda kg: kg[1]["level"].nunique(), reverse=True)
    for k, g in groups:
        if g["level"].nunique() >= 2:
            g = g.sort_values("cells")
            fig, ax1 = plt.subplots(figsize=(6, 4))
            ax1.plot(g["cells"], g["Tj_max_C"], "o-", color="tab:red")
            ax1.set_xscale("log"); ax1.set_xlabel("cells (half model)"); ax1.set_ylabel("T_j,max (degC)", color="tab:red")
            ax2 = ax1.twinx(); ax2.plot(g["cells"], g["dP_Pa"], "s--", color="tab:blue"); ax2.set_ylabel("dP across sink section (Pa)", color="tab:blue")
            ax1.set_title("Mesh independence: %s, pitch %g mm, %s m/s, %s" % (k[0], k[1], k[2], k[3]))
            ax1.grid(True, which="both", alpha=0.3); fig.tight_layout()
            fig.savefig(os.path.join(args.outdir, "mesh_study.png"), dpi=150)
            print("mesh_study.png\n", g[["level", "cells", "Tj_max_C", "theta_JA", "dP_Pa"]].to_string(index=False))
            break

    level = args.level or (flu[flu["bc"] == "forced"].groupby("level")["vel"].nunique().idxmax() if len(flu) else None)
    base = flu[(flu["level"] == level) & (flu["bc"] == "forced") & (flu["rad"] == "none")]
    # ---- velocity sweep per pitch
    sw = base[(base["k_tim2"] == 3) & (base["turb"] == "sst")]
    if len(sw) and sw["vel"].nunique() >= 2:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for p, g in sw.groupby("pitch_mm"):
            if g["vel"].nunique() < 2:
                continue
            g = g.sort_values("vel")
            ax[0].plot(g["vel"], g["Tj_max_C"], "o-", label="pitch %g mm" % p)
            ax[1].plot(g["vel"], g["theta_JA"], "o-", label="pitch %g mm" % p)
        ax[0].set_xlabel("approach velocity (m/s)"); ax[0].set_ylabel("T_j,max (degC)")
        ax[1].set_xlabel("approach velocity (m/s)"); ax[1].set_ylabel("theta_JA (K/W)")
        for a in ax:
            a.grid(True, alpha=0.3); a.legend()
        fig.suptitle("65 W FCBGA + 60 mm extruded sink, %s mesh" % level); fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "tj_vs_velocity.png"), dpi=150)
    # ---- fin pitch at the baseline velocity
    vbase = 2.0
    fp = sw[sw["vel"] == vbase]
    if len(fp) and fp["pitch_mm"].nunique() >= 2:
        fp = fp.sort_values("pitch_mm")
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(fp["pitch_mm"], fp["Tj_max_C"], "o-", color="tab:red"); ax1.set_xlabel("fin pitch (mm), fin thickness 1 mm")
        ax1.set_ylabel("T_j,max (degC)", color="tab:red")
        ax2 = ax1.twinx(); ax2.plot(fp["pitch_mm"], fp["dP_Pa"], "s--", color="tab:blue"); ax2.set_ylabel("dP across sink section (Pa)", color="tab:blue")
        i = fp["Tj_max_C"].idxmin()
        ax1.annotate("optimum %g mm" % fp.loc[i, "pitch_mm"], (fp.loc[i, "pitch_mm"], fp.loc[i, "Tj_max_C"]), textcoords="offset points", xytext=(8, 8))
        ax1.set_title("Fin-pitch trade at %g m/s" % vbase); ax1.grid(True, alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "fin_pitch.png"), dpi=150)
        print("fin_pitch.png\n", fp[["pitch_mm", "n_fins", "Tj_max_C", "theta_JA", "dP_Pa"]].to_string(index=False))
    # ---- resistance ladder for the baseline
    b = fp[fp["pitch_mm"] == 3.0] if len(fp) else base
    if len(b):
        r = b.iloc[0]
        parts = [("die", r["R_die"]), ("TIM1", r["R_tim1"]), ("lid", r["R_lid"]), ("TIM2", r["R_tim2"]),
                 ("sink base", r["R_hs_base"]), ("sink-to-air", r["R_hs_air"])]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh([p[0] for p in parts][::-1], [p[1] for p in parts][::-1])
        ax.set_xlabel("K/W"); ax.set_title("Series resistances, %s (sum %.3f, theta_JA %.3f K/W)" % (r["tag"], sum(p[1] for p in parts), r["theta_JA"]))
        ax.grid(True, axis="x", alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "resistance_ladder.png"), dpi=150)
    # ---- TIM2 sensitivity
    t2 = base[(base["vel"] == vbase) & (base["pitch_mm"] == 3.0)]
    if len(t2) and t2["k_tim2"].nunique() >= 2:
        t2 = t2.sort_values("k_tim2")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(t2["k_tim2"], t2["Tj_max_C"], "o-"); ax.set_xlabel("TIM2 conductivity (W/m-K)"); ax.set_ylabel("T_j,max (degC)")
        ax.set_xscale("log"); ax.grid(True, which="both", alpha=0.3); ax.set_title("TIM2 sensitivity at %g m/s" % vbase); fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "tim2_sensitivity.png"), dpi=150)
    # ---- Fluent vs Icepak
    if len(ice):
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, g, mk in (("Fluent", base[base["k_tim2"] == 3], "o-"), ("Icepak", ice[ice["bc"] == "forced"], "s--")):
            g = g[g["pitch_mm"] == 3.0].sort_values("vel")
            if len(g):
                ax.plot(g["vel"], g["theta_JA"], mk, label=name)
        ax.set_xlabel("approach velocity (m/s)"); ax.set_ylabel("theta_JA (K/W)"); ax.grid(True, alpha=0.3); ax.legend()
        ax.set_title("Fluent (scripted hex mesh) vs classic Icepak"); fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "tool_comparison.png"), dpi=150)
    print("done ->", args.outdir)


if __name__ == "__main__":
    main()
