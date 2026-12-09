#!/usr/bin/env python3
"""
collect.py -- Project 2: gather case JSONs into results.csv with the monitor-flatness QA.

  python3 collect.py results/*.json --out results/results.csv [--window 50] [--tol 0.002]

QA: for every monitored quantity the mean of the last `window` iterations is compared with the
mean of the previous `window`; temperatures are judged as rise above ambient, pressures on the
heatsink-section dP scale. A case passes when every relative change is below `tol`. A bounded
oscillation (no drift, small amplitude) is reported as "osc" with 200-iteration means.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project4"))
from collect import read_monitor  # noqa: E402  (Project 1 monitor-file parser)


def flatness(names, rows, tamb, window, tol):
    if not rows or len(rows) < 2 * window:
        return False, {"reason": "fewer than %d iterations" % (2 * window)}
    last, prev = rows[-window:], rows[-2 * window:-window]
    idx = {n: k + 1 for k, n in enumerate(names)}
    dp_scale = None
    if "pup-p" in idx and "pdn-p" in idx:
        dp_scale = abs(sum(r[idx["pup-p"]] - r[idx["pdn-p"]] for r in last) / window)
    report, ok = {}, True
    for name, col in idx.items():
        a = sum(r[col] for r in last) / window
        b = sum(r[col] for r in prev) / window
        if name.endswith("-t") or name.endswith("-tmax") or name.endswith("-tavg") or name.endswith("-point"):
            a_, b_ = a - tamb, b - tamb
            scale = max(abs(a_), 1e-12)
        elif name.endswith("-p"):
            a_, b_ = a, b
            scale = max(dp_scale or 0.0, abs(a_), 1e-12)
        else:
            a_, b_ = a, b
            scale = max(abs(a_), 1e-12)
        rel = abs(a_ - b_) / scale
        report[name] = dict(last_mean=a, prev_mean=b, rel_change=rel, flat=rel < tol)
        ok = ok and rel < tol
    return ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.002)
    args = ap.parse_args()

    rows = []
    for jp in args.jsons:
        d = json.load(open(jp))
        base = os.path.dirname(jp)
        mon_path = os.path.join(base, os.path.basename(d.get("monitor_file") or "none"))
        conv, rep, osc_note = False, {"reason": "monitor file missing: " + mon_path}, ""
        if d.get("tool") == "icepak":
            conv, rep = "icepak", {"reason": "Icepak residual criteria (no monitor file)"}
        m, dv, P, tamb = dict(d.get("monitors", {})), dict(d.get("derived", {})), d["power_W"], d["T_amb_K"]
        if os.path.isfile(mon_path):
            names, mrows = read_monitor(mon_path)
            conv, rep = flatness(names, mrows, tamb, args.window, args.tol)
            d["iterations"] = len(mrows)
            if not conv and names and len(mrows) >= 200:
                idx = {n: k + 1 for k, n in enumerate(names)}
                tail = mrows[-200:]
                col = lambda n: [r[idx[n]] for r in tail]
                mean = lambda v: sum(v) / len(v)
                std = lambda v: (sum((x - mean(v)) ** 2 for x in v) / len(v)) ** 0.5
                tmax = col("die-tmax")
                if std(tmax) < 0.05:
                    conv = "osc"
                    for n in idx:
                        m[n] = mean(col(n))
                    dv["theta_JA_K_W"] = (m["die-tmax"] - tamb) / P
                    dv["theta_JC_K_W"] = (m["die-tmax"] - m["tc-point"]) / P
                    dv["psi_JT_K_W"] = (m["die-tmax"] - m["lidtop-t"]) / P
                    dv["dP_hs_section_Pa"] = m["pup-p"] - m["pdn-p"]
                    osc_note = "oscillating: last-200 means, Tj +-%.3f K" % std(tmax)
        rad = d.get("rad", "none")
        if d.get("tool") == "icepak":
            # Icepak's heatsink wall zones overlap; the sink/board split is only trusted when it closes
            if not (0 < dv.get("q_hs_full_W", -1) <= P):
                dv["q_hs_full_W"] = dv["q_board_side_full_W"] = float("nan")
            dv["q_air_walls_full_W"] = P
        rows.append(dict(
            tag=d["tag"], level=d["level"], cells=d["cells"], bc=d["bc"], pitch_mm=d["pitch_mm"], n_fins=d["n_fins"],
            vel=d["vel_m_s"], turb=d["turb"], rad=rad, k_tim2=d["k_tim2"], power_W=P, T_amb_C=round(tamb - 273.15, 2),
            k_tim1=d.get("k_tim1"), tim1_t_mm=d.get("tim1_t_mm"), rc_tim1=d.get("rc_tim1", 0.0), hotspot=d.get("hotspot", False),
            mask=d.get("mask", "none"), void_fraction=d.get("void_fraction", 0.0), delam_t_mm=d.get("delam_t_mm", 0.0),
            iters=d["iterations"],
            Tj_max_C=round(m.get("die-tmax", float("nan")) - 273.15, 3),
            Tj_avg_C=round(m.get("die-tavg", float("nan")) - 273.15, 3),
            Tc_C=round(m.get("tc-point", float("nan")) - 273.15, 3),
            T_lidtop_C=round(m.get("lidtop-t", float("nan")) - 273.15, 3),
            T_hsbase_C=round(m.get("hsbot-t", float("nan")) - 273.15, 3),
            T_hs_wet_C=round(m.get("hswet-t", float("nan")) - 273.15, 3),
            theta_JA=round(dv.get("theta_JA_K_W", float("nan")), 4),
            theta_JC=round(dv.get("theta_JC_K_W", float("nan")), 4),
            psi_JT=round(dv.get("psi_JT_K_W", float("nan")), 4),
            R_die=round(dv.get("R_die_K_W", float("nan")), 4), R_tim1=round(dv.get("R_tim1_K_W", float("nan")), 4),
            R_lid=round(dv.get("R_lid_K_W", float("nan")), 4), R_tim2=round(dv.get("R_tim2_K_W", float("nan")), 4),
            R_hs_base=round(dv.get("R_hs_base_K_W", float("nan")), 4), R_hs_air=round(dv.get("R_hs_air_K_W", float("nan")), 4),
            dP_Pa=round(dv.get("dP_hs_section_Pa", float("nan")), 3),
            fan_W=round(dv.get("fan_power_W", float("nan")), 5) if "fan_power_W" in dv else "",
            Re_gap=round(dv.get("Re_gap", float("nan")), 0) if "Re_gap" in dv else "",
            q_hs_W=round(dv.get("q_hs_full_W", float("nan")), 2),
            q_board_W=round(dv.get("q_board_side_full_W", float("nan")), 2),
            q_walls_W=round(dv.get("q_air_walls_full_W", float("nan")), 2),
            energy_balance_pct=round(100 * (dv.get("q_air_walls_full_W", float("nan")) / P - 1), 2),
            qrad_hs_W=round(dv.get("qrad_hs_full_W", 0.0), 2), qrad_walls_W=round(dv.get("qrad_air_walls_full_W", 0.0), 2),
            rad_share_pct=round(100 * dv.get("qrad_air_walls_full_W", 0.0) / P, 1),
            converged=conv, solve_s=d.get("solve_seconds"),
            qa=json.dumps({k: round(v["rel_change"], 5) for k, v in rep.items() if isinstance(v, dict)}),
            qa_note=rep.get("reason", "") or osc_note,
        ))
    rows.sort(key=lambda r: (r["bc"], r["pitch_mm"], r["level"], r["rad"], r["turb"], r["vel"], r["k_tim2"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("%-26s %-7s %8d  %s p=%g v=%-4s %-7s %-4s  Tj=%7.2f C  thJA=%.4f thJC=%.4f psiJT=%.4f  dP=%7.3f Pa  Ebal=%6.2f%%  rad=%4.1f%%  conv=%s %s" % (
            r["tag"], r["level"], r["cells"], r["bc"][:3], r["pitch_mm"], r["vel"], r["turb"], r["rad"], r["Tj_max_C"],
            r["theta_JA"], r["theta_JC"], r["psi_JT"], r["dP_Pa"], r["energy_balance_pct"], r["rad_share_pct"], r["converged"], r["qa_note"]))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
