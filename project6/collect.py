#!/usr/bin/env python3
"""
collect.py -- Project 6: gather case JSONs, assemble the 2x2 crosstalk resistance matrix per
(cooling, bonding, base-die multiplier) group the way Park et al. (ECTC 2026) define it, and write
  results/results.csv   one row per run (key temperatures, energy balance, drift QA)
  results/matrix.csv    one row per group: R_GPU,in R_GPU,sys R_HBM,in R_HBM,sys R_GPU->HBM,cross (eq. 3),
                        R'_cross (eq. 4), R_HBM,total (eq. 2), superposition error, normalised Table-I columns
Note: Eq. 4 is printed as R' = R_cross * P_HBM/P_GPU; the decomposition only sums with P_GPU/P_HBM, which is
what is used here.
Runs are grouped by tag prefix p6_<cool>_<bond>_<case> with case in g (GPU only), h<m> (HBM only, base
multiplier m), b<m> (both). Temperatures: HBM junction = max of the base-die zone of the hottest stack
(the stack is chosen in the b1 run and kept for the whole group); HBM top = area-averaged die-top face of
that stack; GPU junction = max of the hotter GPU zone; GPU top = its die-top face; inlet = T_amb.
"""
import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "results", "*.json")))
runs = {}
for f in files:
    d = json.load(open(f))
    runs[d["tag"]] = d

rows = []
for tag, d in sorted(runs.items()):
    m, dv = d["monitors"], d["derived"]
    rows.append(dict(tag=tag, cool=d["cool"], bond=d["bond"], base_mult=d["base_mult"], P_gpu=d["P_gpu_W"], P_hbm=dv["P_hbm_W"],
                     P_total=dv["P_total_W"], T_in_C=d["T_amb_K"] - 273.15,
                     T_gpu_jmax_C=(dv["T_gpu_j_max_K"] or float("nan")) - 273.15, T_hbm_jmax_C=(dv["T_hbm_j_max_K"] or float("nan")) - 273.15,
                     hot_hbm=dv["hot_hbm_stack"], hot_gpu=dv["hot_gpu"],
                     q_walls_W=dv["q_walls_full_W"], q_openings_W=dv.get("q_openings_full_W", 0.0),
                     balance_pct=100.0 * (dv["q_walls_full_W"] + dv.get("q_openings_full_W", 0.0) + dv["P_total_W"]) / max(dv["P_total_W"], 1e-9),
                     max_drift_K=dv["max_drift_K"], dP_Pa=dv.get("dP_hs_section_Pa"), cells=d["cells"], iters=d["iterations"], solve_s=d["solve_seconds"]))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "results.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["tag"])
    w.writeheader()
    w.writerows(rows)
print("results.csv: %d runs" % len(rows))

# ---------------------------------------------------------------- matrix per group
groups = {}
for tag in runs:
    mm = re.match(r"(p6_[a-z]+)_(tcb|hcb|hcbx)_(g|h\d|b\d)$", tag)
    if mm:
        groups.setdefault((mm.group(1), mm.group(2)), {})[mm.group(3)] = runs[tag]


def temps(d, stack, gpu):
    m = d["monitors"]
    core = stack.replace("hbmb_", "hbmc_")
    ps = "pt-" + stack.replace("hbmb_", "hbm").replace("_", "")          # point surfaces of that stack
    pg = "pt-" + gpu.replace("_", "")
    return dict(Tin=d["T_amb_K"], Thj=m[stack + "-tmax"], Tht=m[core + "-top"], Tgj=m[gpu + "-tmax"], Tgt=m[gpu + "-top"],
                Thj_any=d["derived"]["T_hbm_j_max_K"], Tgj_any=d["derived"]["T_gpu_j_max_K"],
                Thp=m[ps + "-mid"], Thpt=m[ps + "-top"], Tgp=m[pg + "-mid"], Tgpt=m[pg + "-top"])


mrows = []
for (pref, bond), cs in sorted(groups.items()):
    if "g" not in cs or "b1" not in cs or "h1" not in cs:
        print("group %s %s incomplete: %s" % (pref, bond, sorted(cs)))
        continue
    stack, gpu = cs["b1"]["derived"]["hot_hbm_stack"], cs["b1"]["derived"]["hot_gpu"]
    G = temps(cs["g"], stack, gpu)
    Pg = cs["g"]["P_gpu_W"]
    R_g_in, R_g_sys = (G["Tgj"] - G["Tgt"]) / Pg, (G["Tgt"] - G["Tin"]) / Pg
    R_cross = (G["Thj"] - G["Tin"]) / Pg                       # eq. 3, GPU-normalised, junction of the hot stack
    R_cross_top = (G["Tht"] - G["Tin"]) / Pg
    for k in sorted(c for c in cs if c.startswith("h")):
        mult = k[1:]
        if "b" + mult not in cs:
            continue
        H, B = temps(cs[k], stack, gpu), temps(cs["b" + mult], stack, gpu)
        Ph = cs[k]["derived"]["P_hbm_W"]
        R_h_in, R_h_sys = (H["Thj"] - H["Tht"]) / Ph, (H["Tht"] - H["Tin"]) / Ph
        R_h2g = (H["Tgj"] - H["Tin"]) / Ph                      # HBM -> GPU crosstalk
        R_total = (B["Thj"] - B["Tin"]) / Ph                     # eq. 2 under full power
        Rp_cross = R_cross * Pg / Ph                             # eq. 4 with the ratio the decomposition needs (printed as P_HBM/P_GPU)
        T_pred = B["Tin"] + Ph * (R_h_in + R_h_sys) + Pg * R_cross
        # "hottest-sensor" crosstalk: max over all stacks in both runs (what a max-reading decomposition gives)
        R_cross_max = (B["Thj_any"] - H["Thj_any"]) / Pg
        R_cross_fixed = (B["Thj"] - H["Thj"]) / Pg               # same stack, coupled minus HBM-only
        # fixed-sensor (point) decomposition: exact superposition in a linear model
        R_cross_pt = (G["Thp"] - G["Tin"]) / Pg
        R_h_in_pt, R_h_sys_pt = (H["Thp"] - H["Thpt"]) / Ph, (H["Thpt"] - H["Tin"]) / Ph
        T_pred_pt = B["Tin"] + Ph * (R_h_in_pt + R_h_sys_pt) + Pg * R_cross_pt
        sup_err_pt = B["Thp"] - T_pred_pt
        mrows.append(dict(group=pref, cool=cs["g"]["cool"], bond=bond, base_mult=float(mult), P_gpu=Pg, P_hbm=Ph,
                          R_gpu_in=R_g_in, R_gpu_sys=R_g_sys, R_hbm_in=R_h_in, R_hbm_sys=R_h_sys,
                          R_cross=R_cross, R_cross_top=R_cross_top, Rp_cross=Rp_cross, R_hbm2gpu=R_h2g,
                          R_hbm_total=R_total, R_sum=R_h_in + R_h_sys + Rp_cross,
                          superposition_err_K=B["Thj"] - T_pred, R_cross_fixed=R_cross_fixed, R_cross_max=R_cross_max,
                          R_cross_pt=R_cross_pt, Rp_cross_pt=R_cross_pt * Pg / Ph, R_hbm_in_pt=R_h_in_pt, R_hbm_sys_pt=R_h_sys_pt,
                          superposition_err_pt_K=sup_err_pt, P_hbm_ratio=Ph / cs["h1"]["derived"]["P_hbm_W"],
                          share_cross_pct=100 * Rp_cross / (R_h_in + Rp_cross), share_in_pct=100 * R_h_in / (R_h_in + Rp_cross),
                          T_hbm_j_C=B["Thj"] - 273.15, T_gpu_j_C=B["Tgj"] - 273.15, T_hbm_top_C=B["Tht"] - 273.15,
                          T_in_C=B["Tin"] - 273.15, stack=stack, gpu=gpu))

# Table-I style normalisation: everything over the Air-TCB R_HBM,total at base multiplier 1 (fallback: first group)
ref = next((r for r in mrows if r["cool"] == "air" and r["bond"] == "tcb" and r["base_mult"] == 1.0 and r["group"] == "p6_air"), None) or (mrows[0] if mrows else None)
for r in mrows:
    for k in ("R_hbm_in", "R_hbm_sys", "Rp_cross", "R_hbm_total"):
        r["n_" + k] = r[k] / ref["R_hbm_total"] if ref else float("nan")
with open(os.path.join(HERE, "results", "matrix.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()) if mrows else ["group"])
    w.writeheader()
    w.writerows(mrows)
print("matrix.csv: %d groups" % len(mrows))
print("%-8s %-4s %-4s | %-8s %-8s %-8s %-8s | %-8s %-7s %-7s %-7s | %-7s %-7s | %s" % ("group", "bond", "mult", "R_h_in", "R_h_sys", "R'cross", "R_total", "sum", "err_K", "errpt_K", "Rx_max", "Rx_pt", "1/Pratio", "Thbm_C"))
for r in mrows:
    print("%-8s %-4s %-4g | %-8.4f %-8.4f %-8.4f %-8.4f | %-8.4f %-7.2f %-7.3f %-7.4f | %-7.4f %-7.3f | %.1f" % (
        r["group"], r["bond"], r["base_mult"], r["R_hbm_in"], r["R_hbm_sys"], r["Rp_cross"], r["R_hbm_total"], r["R_sum"], r["superposition_err_K"], r["superposition_err_pt_K"], r["R_cross_max"], r["R_cross_pt"], 1 / r["P_hbm_ratio"], r["T_hbm_j_C"]))
if ref:
    print("\nnormalised to %s %s R_HBM,total (Table I style): R_in / R_sys / R'cross / total" % (ref["group"], ref["bond"]))
    for r in mrows:
        if r["base_mult"] == 1.0:
            print("  %-8s %-4s  %.3f  %.3f  %.3f  %.3f" % (r["group"], r["bond"], r["n_R_hbm_in"], r["n_R_hbm_sys"], r["n_Rp_cross"], r["n_R_hbm_total"]))
