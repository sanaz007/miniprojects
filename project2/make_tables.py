#!/usr/bin/env python3
"""make_tables.py -- markdown tables of the results from results/results.csv.

  python3 make_tables.py results/results.csv > results/tables.md
"""
import math
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1])
df = df[df["converged"].astype(str).str.lower() != "false"]
flu = df[~df["tag"].str.startswith("ice_")]
ice = df[df["tag"].str.startswith("ice_")]


def md(rows, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in rows.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                cells.append(fmt[c] % v if not (isinstance(v, float) and math.isnan(v)) else "")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


F = {"Tj_max_C": "%.2f", "Tc_C": "%.2f", "theta_JA": "%.4f", "theta_JC": "%.4f", "psi_JT": "%.4f", "dP_Pa": "%.3f",
     "fan_W": "%.4f", "energy_balance_pct": "%.2f", "rad_share_pct": "%.1f", "q_board_W": "%.1f", "cells": "%d",
     "R_die": "%.4f", "R_tim1": "%.4f", "R_lid": "%.4f", "R_tim2": "%.4f", "R_hs_base": "%.4f", "R_hs_air": "%.4f",
     "T_hs_wet_C": "%.2f", "T_lidtop_C": "%.2f", "T_hsbase_C": "%.2f", "Re_gap": "%.0f"}

print("### 3.1 Mesh independence (pitch 3 mm, 2 m/s, SST, no radiation)\n")
ms = flu[(flu["bc"] == "forced") & (flu["pitch_mm"] == 3.0) & (flu["vel"] == 2.0) & (flu["turb"] == "sst") & (flu["rad"] == "none") & (flu["k_tim2"] == 3)]
ms = ms[ms["tag"].str.match(r"p3_(coarse|medium|fine|xfine)_v2$")].sort_values("cells")
print(md(ms, ["level", "cells", "Tj_max_C", "theta_JA", "theta_JC", "psi_JT", "dP_Pa", "energy_balance_pct", "converged"], F))
if len(ms) >= 3:
    g = ms.tail(3)
    n1, n2, n3 = g["cells"].values
    r21, r32 = (n2 / n1) ** (1 / 3), (n3 / n2) ** (1 / 3)
    for name, col in (("Tj rise", "Tj_max_C"), ("dP", "dP_Pa")):
        f1, f2, f3 = g[col].values
        if col == "Tj_max_C":
            f1, f2, f3 = f1 - 25, f2 - 25, f3 - 25
        e21, e32 = f2 - f1, f3 - f2
        if e32 != 0 and e21 / e32 > 0:
            p = math.log(abs(e21 / e32)) / math.log(r32)
            fext = f3 + e32 / (r32 ** p - 1)
            gci = 1.25 * abs(e32 / f3) / (r32 ** p - 1) * 100
            print("\n%s: order p = %.2f, extrapolated %.3f, GCI(finest) = %.2f %%" % (name, p, fext, gci))
        else:
            print("\n%s: non-monotonic across the three finest levels" % name)

print("\n### 3.2 Baseline ladder (all forced cases, K/W)\n")
b = flu[(flu["bc"] == "forced")].sort_values(["level", "pitch_mm", "vel"])
print(md(b, ["tag", "level", "Tj_max_C", "theta_JA", "R_die", "R_tim1", "R_lid", "R_tim2", "R_hs_base", "R_hs_air", "theta_JC", "psi_JT", "q_board_W"], F))

print("\n### 3.3 Velocity sweep (pitch 3 mm)\n")
v = flu[(flu["bc"] == "forced") & (flu["pitch_mm"] == 3.0) & (flu["turb"] == "sst") & (flu["rad"] == "none") & (flu["k_tim2"] == 3)]
v = v[v["tag"].str.match(r"p3_(medium|fine)_v[0-9.]+$")].sort_values(["level", "vel"])
print(md(v, ["level", "vel", "Re_gap", "Tj_max_C", "theta_JA", "R_hs_air", "dP_Pa", "fan_W", "q_board_W"], F))

print("\n### 3.4 Fin pitch at 2 m/s (fin thickness 1 mm)\n")
p = flu[(flu["bc"] == "forced") & (flu["vel"] == 2.0) & (flu["turb"] == "sst") & (flu["rad"] == "none") & (flu["k_tim2"] == 3)]
p = p[p["tag"].str.match(r"p[0-9.]+_medium_v2$")].sort_values("pitch_mm")
print(md(p, ["pitch_mm", "n_fins", "Tj_max_C", "theta_JA", "R_hs_air", "T_hs_wet_C", "dP_Pa", "fan_W"], F))

print("\n### 3.5 TIM2 conductivity and model choices (pitch 3 mm, 2 m/s, medium)\n")
t = flu[(flu["bc"] == "forced") & (flu["pitch_mm"] == 3.0) & (flu["vel"] == 2.0) & (flu["level"] == "medium")].sort_values(["k_tim2", "turb", "rad"])
print(md(t, ["tag", "turb", "rad", "k_tim2", "Tj_max_C", "theta_JA", "R_tim2", "R_hs_air", "rad_share_pct", "dP_Pa"], F))

print("\n### 3.6 Natural convection\n")
n = flu[flu["bc"] == "natural"].sort_values(["pitch_mm", "level", "turb", "rad"])
print(md(n, ["tag", "level", "pitch_mm", "turb", "rad", "Tj_max_C", "theta_JA", "R_hs_air", "q_board_W", "rad_share_pct", "converged"], F))

if len(ice):
    print("\n### 3.7 Icepak vs Fluent\n")
    print(md(ice.sort_values(["bc", "vel"]), ["tag", "level", "cells", "bc", "vel", "turb", "rad", "Tj_max_C", "theta_JA", "theta_JC", "psi_JT", "R_tim1", "R_hs_air", "dP_Pa"], F))
