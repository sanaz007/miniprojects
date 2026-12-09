#!/usr/bin/env python3
"""collect.py -- Project 3: case JSONs -> results/results.csv with the monitor-flatness QA.
  python3 collect.py results/*.json --out results/results.csv"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project4"))
from collect import read_monitor  # noqa: E402


def flatness(names, rows, tin, window=50, tol=0.003):
    if not rows or len(rows) < 2 * window:
        return False, {"reason": "fewer than %d iterations" % (2 * window)}
    last, prev = rows[-window:], rows[-2 * window:-window]
    rep, ok = {}, True
    for j, name in enumerate(names):
        col = j + 1
        a = sum(r[col] for r in last) / window
        b = sum(r[col] for r in prev) / window
        if name.startswith("tj") or name.endswith("tmax") or name.startswith("t-"):
            a_, b_ = a - tin, b - tin
        else:
            a_, b_ = a, b
        scale = max(abs(a_), 1e-6)
        rel = abs(a_ - b_) / scale
        rep[name] = round(rel, 5)
        ok = ok and rel < tol
    return ok, rep


ap = argparse.ArgumentParser(); ap.add_argument("jsons", nargs="+"); ap.add_argument("--out", default="results/results.csv")
a = ap.parse_args()
rows = []
for jp in a.jsons:
    d = json.load(open(jp)); m, dv = d["monitors"], d["derived"]; tin = d["T_in_K"]
    mp = os.path.join(os.path.dirname(jp), os.path.basename(d.get("monitor_file") or "none"))
    conv, rep = (False, {"reason": "no monitor file"})
    if os.path.isfile(mp):
        names, mrows = read_monitor(mp)
        conv, rep = flatness(names, mrows, tin)
        d["iterations"] = len(mrows)
    P = dict(d["power_W"])
    if "total" not in P:
        P["total"] = 2 * P["cpu"] + 16 * P["dimm"] + 8 * P["drive"] + 2 * P["psu"]
    rows.append(dict(
        tag=d["tag"], level=d["level"], cells=d["cells"], mode=d["mode"], mdot_set=(d.get("dpfan_set") if d["mode"] == "dp" else d.get("mdot_set")) or "", T_in_C=round(tin - 273.15, 1),
        bezel=d["bezel_pct"], failed=d["failed_fan"], turb=d["turb"], baffle=d["baffle"], iters=d["iterations"],
        m_total=round(dv["m_total_kg_s"], 5), Q_m3s=round(dv["Q_total_m3_s"], 5), Q_cfm=round(dv["Q_total_cfm"], 1),
        dp_fan_Pa=round(dv["dp_fan_Pa"], 2), dp_sys_Pa=round(dv["dp_system_total_Pa"], 2), dp_fr_Pa=round(dv["dp_front_rear_Pa"], 2),
        v_fan=round(dv["v_fan_face_m_s"], 3),
        Tj1_C=round(m.get("tj1", float("nan")) - 273.15, 2), Tj2_C=round(m.get("tj2", float("nan")) - 273.15, 2),
        dimm_max_C=round(m.get("dimm-tmax", float("nan")) - 273.15, 2), drive_max_C=round(m.get("drive-tmax", float("nan")) - 273.15, 2),
        psu_max_C=round(m.get("psu-tmax", float("nan")) - 273.15, 2), board_max_C=round(m.get("board-tmax", float("nan")) - 273.15, 2),
        T_out_C=round(m.get("t-outlet", float("nan")) - 273.15, 2), T_fandn_C=round(m.get("t-fandn", float("nan")) - 273.15, 2),
        T_hs1in_C=round(m.get("t-hs1in", float("nan")) - 273.15, 2),
        theta_JA1=round(dv["theta_JA1"], 4), theta_JA2=round(dv["theta_JA2"], 4),
        hs_share=round(dv["hs_share"], 4), bypass_top_share=round(dv["bypass_top_share"], 4),
        m_hs1=round(dv["m_hs1"], 5), m_hs2=round(dv["m_hs2"], 5),
        fan_flows=json.dumps({k: round(v, 4) for k, v in dv["fan_flows"].items()}),
        energy_air_W=round(dv["energy_air_W"], 1), energy_pct=round(100 * dv["energy_air_W"] / P["total"], 1),
        converged=conv, qa=json.dumps(rep), solve_s=d.get("solve_seconds")))
rows.sort(key=lambda r: (r["mode"], r["level"], str(r["mdot_set"]), r["bezel"], r["T_in_C"], r["failed"]))
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print("%-20s %-6s %8d %-4s mdot=%-5s b=%3s T=%2s f=%s  Q=%6.1f cfm dPfan=%6.1f dPsys=%6.1f  Tj1=%6.1f Tj2=%6.1f dimm=%5.1f psu=%5.1f  hs=%.2f byp=%.2f  E=%5.1f%% conv=%s" % (
        r["tag"], r["level"], r["cells"], r["mode"], r["mdot_set"], r["bezel"], r["T_in_C"], r["failed"], r["Q_cfm"], r["dp_fan_Pa"], r["dp_sys_Pa"],
        r["Tj1_C"], r["Tj2_C"], r["dimm_max_C"], r["psu_max_C"], r["hs_share"], r["bypass_top_share"], r["energy_pct"], r["converged"]))
print("wrote", a.out)
