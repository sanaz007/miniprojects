#!/usr/bin/env python3
"""mesh_study.py -- Richardson extrapolation / GCI table from results.csv rows that share
flow, coolant, inlet T and channel width but differ in mesh level.

  python3 mesh_study.py results/results.csv [--fs 1.25]
"""
import argparse, csv, math

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--fs", type=float, default=1.25)
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(a.csv))]
groups = {}
for r in rows:
    groups.setdefault((r["w_mm"], r["coolant"], r["flow_lpm"], r["T_in_C"]), []).append(r)
for key, g in groups.items():
    if len(g) < 3: continue
    g.sort(key=lambda r: int(r["cells"]))
    print("mesh study: w=%s mm %s %s L/min Tin=%s C" % key)
    print("  %-8s %10s %10s %9s %9s %10s %s" % ("level", "cells", "Tj_max_C", "dP_kPa", "Rth", "Ebal_%", "conv"))
    for r in g:
        print("  %-8s %10s %10s %9s %9s %10s %s" % (r["level"], r["cells"], r["T_die_max_C"], r["dP_kPa"], r["R_th_K_W"], r["energy_balance_pct"], r["converged"]))
    tin = float(g[0]["T_in_C"])
    for name, f in (("Tj rise (K)", lambda r: float(r["T_die_max_C"]) - tin), ("dP (kPa)", lambda r: float(r["dP_kPa"]))):
        # use the three finest CONVERGED levels
        gg = [r for r in g if r["converged"].lower() == "true"][-3:]
        if len(gg) < 3: continue
        n1, n2, n3 = (int(r["cells"]) for r in gg)          # coarse..fine
        f1, f2, f3 = (f(r) for r in gg)
        r21 = (n2 / n1) ** (1 / 3); r32 = (n3 / n2) ** (1 / 3)
        e21, e32 = f2 - f1, f3 - f2
        if e32 == 0 or e21 / e32 <= 0:
            print("  %s: non-monotonic, no extrapolation" % name); continue
        p = math.log(abs(e21 / e32)) / math.log(r32)
        fext = f3 + e32 / (r32 ** p - 1)
        gci_fine = a.fs * abs(e32 / f3) / (r32 ** p - 1) * 100
        gci_med = a.fs * abs(e21 / f2) / (r21 ** p - 1) * 100
        print("  %s: order p=%.2f  extrapolated=%.4f  GCI(%s)=%.2f%%  GCI(%s)=%.2f%%  (%s is %+.2f%% from extrapolated)" % (
            name, p, fext, gg[2]["level"], gci_fine, gg[1]["level"], gci_med, gg[1]["level"], 100 * (f2 - fext) / fext))
