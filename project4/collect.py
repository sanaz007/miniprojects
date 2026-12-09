#!/usr/bin/env python3
"""
collect.py -- gather Project 1 case results into one CSV and run the convergence QA.

  python3 collect.py results/*.json --out results/results.csv [--window 50] [--tol 0.002]

Convergence QA (monitor flatness, not residuals): for each monitored quantity, compare the mean
of the last `window` iterations with the mean of the `window` before that. A case passes when
every relative change is below `tol` (temperatures are compared as (T - T_in) so a 0.2 % change
in the temperature RISE is what is tested, not 0.2 % of 300 K).
"""
import argparse
import csv
import json
import math
import os
import sys


def read_monitor(path):
    """Fluent report-file: comment/header lines start with a quote or letters; data rows are
    iteration followed by one value per report definition. Returns (names, rows)."""
    names, rows = None, []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith('"') or s.startswith("("):
                # header forms seen: "mon" / "Iteration" "die-tmax etc.." / ("Iteration" "a" "b" ...)
                toks = [t for t in s.strip("()").split('"') if t.strip() and t.strip() != " "]
                toks = [t.strip() for t in toks if t.strip()]
                if len(toks) > 2 and toks[0].lower().startswith("iter"):
                    names = toks[1:]
                continue
            try:
                vals = [float(t) for t in s.split()]
            except ValueError:
                continue
            rows.append(vals)
    return names, rows


def flatness(names, rows, tin, window, tol):
    if not rows or len(rows) < 2 * window:
        return False, {"reason": "fewer than %d iterations" % (2 * window)}
    last = rows[-window:]
    prev = rows[-2 * window:-window]
    report = {}
    ok = True
    for j, name in enumerate(names or ["v%d" % k for k in range(len(rows[0]) - 1)]):
        col = j + 1
        a = sum(r[col] for r in last) / window
        b = sum(r[col] for r in prev) / window
        if "-t" in name or name.endswith("t") or "tmax" in name or "tavg" in name:
            a_, b_ = a - tin, b - tin
            scale = max(abs(a_), 1e-12)
        elif name.endswith("-p"):
            # gauge pressures: judge against the inlet-outlet dP scale, not against ~0 outlet gauge
            a_, b_ = a, b
            pin = [r[k + 1] for k, n in enumerate(names) if n == "inlet-p" for r in last]
            scale = max(abs(a_), abs(sum(pin) / len(pin)) if pin else 0.0, 1e-12)
        else:
            a_, b_ = a, b
            scale = max(abs(a_), 1e-12)
        rel = abs(a_ - b_) / scale
        report[name] = dict(last_mean=a, prev_mean=b, rel_change=rel, flat=rel < tol)
        if rel >= tol:
            ok = False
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
        mon = d.get("monitor_file", "")
        mon_path = mon if os.path.isabs(mon) else os.path.join(os.path.dirname(base.rstrip("/")) or ".", mon)
        if not os.path.exists(mon_path):
            mon_path = os.path.join(base, os.path.basename(mon))
        conv, rep = (False, {"reason": "monitor file missing: " + mon_path})
        m, dv = dict(d.get("monitors", {})), dict(d.get("derived", {}))
        osc_note = ""
        if os.path.exists(mon_path):
            names, mrows = read_monitor(mon_path)
            conv, rep = flatness(names, mrows, d["T_in_K"], args.window, args.tol)
            d["iterations"] = len(mrows)
            if not conv and names and len(mrows) >= 200:
                # second criterion: a bounded oscillation (no drift) around a steady mean.
                # Accept if, over the last 200 iterations, inlet-p std < 1 % of mean and
                # die-tmax std < 0.05 K; then report the 200-iteration means instead of the
                # last-iteration values.
                idx = {n: k + 1 for k, n in enumerate(names)}
                tail = mrows[-200:]
                col = lambda n: [r[idx[n]] for r in tail]
                pin, tmax = col("inlet-p"), col("die-tmax")
                mean = lambda v: sum(v) / len(v)
                std = lambda v: (sum((x - mean(v)) ** 2 for x in v) / len(v)) ** 0.5
                if std(pin) / abs(mean(pin)) < 0.01 and std(tmax) < 0.05:
                    conv = "osc"
                    for n in ("die-tmax", "die-tavg", "outlet-t", "inlet-p", "outlet-p"):
                        if n in idx:
                            m[n] = mean(col(n))
                    P, Q = d["die_power_W"], d["flow_lpm"] / 6e4
                    dv["dP_Pa"] = m["inlet-p"] - m.get("outlet-p", 0.0)
                    dv["pumping_power_W"] = Q * dv["dP_Pa"]
                    dv["R_th_jmax_in_K_W"] = (m["die-tmax"] - d["T_in_K"]) / P
                    dv["R_th_javg_in_K_W"] = (m["die-tavg"] - d["T_in_K"]) / P
                    osc_note = "oscillating: last-200 means, Pin +-%.2f%%, Tj +-%.3f K" % (
                        100 * std(pin) / abs(mean(pin)), std(tmax))
        rows.append(dict(
            tag=d["tag"], level=d["level"], cells=d["cells"], w_mm=d["channel_width_mm"],
            coolant=d["coolant"], flow_lpm=d["flow_lpm"], T_in_C=round(d["T_in_K"] - 273.15, 2),
            iters=d["iterations"],
            T_die_max_C=round(m.get("die-tmax", float("nan")) - 273.15, 3),
            T_die_avg_C=round(m.get("die-tavg", float("nan")) - 273.15, 3),
            T_out_C=round(m.get("outlet-t", float("nan")) - 273.15, 3),
            dP_kPa=round(dv.get("dP_Pa", float("nan")) / 1000, 4),
            pump_W=round(dv.get("pumping_power_W", float("nan")), 5),
            R_th_K_W=round(dv.get("R_th_jmax_in_K_W", float("nan")), 5),
            Re=round(dv.get("Re_channel", float("nan")), 1),
            enthalpy_out_W=round(-dv.get("enthalpy_flow_full_W", float("nan")), 2),   # should equal die power
            energy_balance_pct=round(100 * (-dv.get("enthalpy_flow_full_W", float("nan")) / d["die_power_W"] - 1), 3),
            mass_imbalance=dv.get("mass_imbalance_kg_s", float("nan")),
            converged=conv, solve_s=d.get("solve_seconds"),
            qa=json.dumps({k: round(v["rel_change"], 5) for k, v in rep.items() if isinstance(v, dict)}) if conv is not None else "",
            qa_note=rep.get("reason", "") or osc_note,
        ))
    rows.sort(key=lambda r: (r["w_mm"], r["level"], r["coolant"], r["flow_lpm"], r["T_in_C"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("%-28s %-6s %8d cells  q=%4g L/min  Tj,max=%7.2f C  dP=%7.3f kPa  Rth=%.4f K/W  Re=%6.0f  conv=%s %s" % (
            r["tag"], r["level"], r["cells"], r["flow_lpm"], r["T_die_max_C"], r["dP_kPa"], r["R_th_K_W"], r["Re"], r["converged"], r["qa_note"]))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
