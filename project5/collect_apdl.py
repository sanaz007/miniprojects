#!/usr/bin/env python3
"""collect_apdl.py -- parse mapdl/<name>_res.txt (one line per load step) into results/apdl_results.csv.
  python3 collect_apdl.py mapdl/c_*.json"""
import csv, json, os, sys

rows = []
for jp in sys.argv[1:]:
    meta = json.load(open(jp))
    name = meta["name"]
    rp = os.path.join(os.path.dirname(jp), name + "_res.txt")
    if not os.path.exists(rp):
        print("missing", rp); continue
    for line in open(rp):
        t = line.split()
        if len(t) < 6:
            continue
        k = int(float(t[0])); v = [float(x) for x in t[1:]]
        step = meta["steps"][k - 1] if k - 1 < len(meta["steps"]) else str(k)
        r = dict(name=name, step=step, lid_t=meta["lid_t"], lid_mat=meta["lid_mat"], adh_e=meta["adh_e"], tim=meta["tim"], blt=meta["blt"],
                 sub_cte=meta["sub_cte"], validate=meta["validate"],
                 die_warp_um=round((v[0] - v[1]) * 1e6, 3), lid_warp_um=round((v[2] - v[3]) * 1e6, 3), s1_die_MPa=round(v[4] / 1e6, 2))
        if not meta["validate"] and len(v) >= 14:
            ulc, udc, ulk, udk, gxzx, gxzn, gyzx, gyzn, epq = v[5:14]
            r.update(gap_centre_um=round((ulc - udc) * 1e6, 4), gap_corner_um=round((ulk - udk) * 1e6, 4),
                     tim_shear_max=round(max(abs(gxzx), abs(gxzn), abs(gyzx), abs(gyzn)), 5), tim_plastic_eqv=round(epq, 6))
        if meta["validate"]:
            r["timoshenko_warp_um"] = round(meta["timoshenko"].get("warpage_over_diagonal_um", meta["timoshenko"]["warpage_over_half_die_um"]), 3)
        rows.append(r)
os.makedirs("results", exist_ok=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("name", "step"), k))
with open("results/apdl_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
for r in rows:
    print("%-14s %-11s die_warp=%8.3f um lid_warp=%8.3f um S1die=%7.1f MPa %s" % (
        r["name"], r["step"], r["die_warp_um"], r["lid_warp_um"], r["s1_die_MPa"],
        ("gap_c=%.3f gap_k=%.3f um shear=%.4f epl=%.5f" % (r["gap_centre_um"], r["gap_corner_um"], r["tim_shear_max"], r["tim_plastic_eqv"])) if "gap_centre_um" in r else ("timoshenko=%.3f" % r.get("timoshenko_warp_um", 0))))
print("wrote results/apdl_results.csv")
