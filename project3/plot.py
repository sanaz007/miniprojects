#!/usr/bin/env python3
"""plot.py -- Project 3 figures from results/results.csv.
  operating_point.png   fan P-Q curve (per fan and 6-fan total) with the system curve from the dp-mode
                        points and the fan-mode solutions (coarse/medium/fine, failed fan, bezel variants)
  mesh_study.png        fan-mode Q, dP and Tj vs cell count
  cases.png             Tj1/Tj2, DIMM, PSU maxima per case
  flow_split.png        heatsink share and top bypass per case"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--outdir", default="figures")
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
df = pd.read_csv(a.csv)
flu = df[~df.tag.str.startswith("ice_")]
RHO = 101325 / (287.05 * 308.15)
FAN_A = 0.0036
V_FREE = 0.028 / FAN_A

# ---- operating point
fig, ax = plt.subplots(figsize=(7, 4.5))
v = np.linspace(0, V_FREE, 100)
for nfan, lab, ls in ((6, "6 fans", "-"), (5, "5 fans (one failed)", "--")):
    Q = v * FAN_A * nfan * 2118.88
    ax.plot(Q, 316 - 316 / V_FREE ** 2 * v ** 2, "k" + ls, label="fan curve, " + lab)
for bz, col in ((40, "tab:blue"), (60, "tab:green")):
    imp = flu[(flu["mode"] == "dp") & (flu["bezel"] == bz) & (flu["failed"] == 0)].sort_values("Q_cfm")
    if len(imp):
        ax.plot(imp["Q_cfm"], imp["mdot_set"].astype(float), "o-", color=col, label="system curve, bezel %d%% open" % bz)
fan = flu[flu["mode"] == "fan"]
for _, r in fan.iterrows():
    fl = json.loads(r["fan_flows"])
    n = 6 - (1 if r["failed"] else 0)
    vf = r["Q_m3s"] / (FAN_A * n)
    dp = 316 - 316 / V_FREE ** 2 * vf ** 2
    ax.plot(r["Q_cfm"], dp, "r*" if r["failed"] == 0 else "m*", ms=12)
    ax.annotate(r["tag"], (r["Q_cfm"], dp), textcoords="offset points", xytext=(6, 4), fontsize=7)
ax.set_xlabel("chassis airflow (CFM)"); ax.set_ylabel("pressure (Pa)"); ax.set_ylim(0, 330); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
ax.set_title("Fan P-Q curve vs system impedance; stars = fan-BC solutions (operating points)")
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "operating_point.png"), dpi=150)

# ---- mesh study
ms = fan[(fan["bezel"] == 40) & (fan["failed"] == 0) & (fan["T_in_C"] == 35) & (fan["turb"] == "sst") & (fan["baffle"] == True)].sort_values("cells")
if len(ms) >= 2:
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(ms["cells"], ms["Tj1_C"], "o-", color="tab:red", label="Tj1"); ax1.plot(ms["cells"], ms["Tj2_C"], "s-", color="tab:orange", label="Tj2")
    ax1.set_xscale("log"); ax1.set_xlabel("cells"); ax1.set_ylabel("Tj (degC)"); ax1.legend(loc="upper left")
    ax2 = ax1.twinx(); ax2.plot(ms["cells"], ms["Q_cfm"], "d--", color="tab:blue"); ax2.set_ylabel("airflow (CFM)", color="tab:blue")
    ax1.grid(True, which="both", alpha=0.3); ax1.set_title("Mesh independence, fan-driven baseline"); fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "mesh_study.png"), dpi=150)
    print(ms[["level", "cells", "Q_cfm", "dp_fan_Pa", "Tj1_C", "Tj2_C", "dimm_max_C"]].to_string(index=False))

# ---- cases
cs = df[df["mode"] == "fan"].copy()
if len(cs):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(cs)); w = 0.2
    for k, (col, lab) in enumerate((("Tj1_C", "CPU1 Tj"), ("Tj2_C", "CPU2 Tj"), ("dimm_max_C", "DIMM max"), ("psu_max_C", "PSU max"))):
        ax.bar(x + (k - 1.5) * w, cs[col], w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(cs["tag"], rotation=45, ha="right", fontsize=7); ax.set_ylabel("degC"); ax.legend(fontsize=8)
    ax.axhline(100, color="k", lw=0.8, ls=":"); ax.grid(True, axis="y", alpha=0.3); ax.set_title("Component maxima per case (dotted: 100 degC)")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "cases.png"), dpi=150)
    fig, ax = plt.subplots(figsize=(10, 4))
    f2 = cs[~cs.tag.str.startswith("ice_")]
    x = np.arange(len(f2))
    ax.bar(x - 0.2, f2["hs_share"] * 100, 0.4, label="through the two heatsinks"); ax.bar(x + 0.2, f2["bypass_top_share"] * 100, 0.4, label="over the top (bypass)")
    ax.set_xticks(x); ax.set_xticklabels(f2["tag"], rotation=45, ha="right", fontsize=7); ax.set_ylabel("% of chassis flow at x = 280 mm"); ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "flow_split.png"), dpi=150)
print("done ->", a.outdir)
