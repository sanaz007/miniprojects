# Fluent 2024 R1 Python journal -- post-process a classic-Icepak chassis solution with the Project 3
# metrics (fan flows, sink flow split, Tj per CPU, component maxima, pressures). Writes results/ice_<proj>.json.
#   env IC_PROJ, IC_ID (s1), IC_TAG
import glob
import json
import os
import re
import sys
import time
import traceback

PROJ = os.environ.get("IC_PROJ", "ch_coarse_fan")
SID = os.environ.get("IC_ID", "s1")
TAG = os.environ.get("IC_TAG") or ("ice_" + PROJ)
meta = json.load(open("icepak/%s.json" % PROJ))
TIN = meta["tin"] + 273.15
P = meta["power_W"]
CASE = "icepak/%s/%s.nc.cas" % (PROJ, SID)
if not os.path.exists(CASE):
    CASE = "icepak/%s/%s.cas" % (PROJ, SID)
DATA = "icepak/%s/%s.fdat" % (PROJ, SID)
t0 = time.time()


def step(label, fn):
    print("\n#### " + label)
    try:
        r = fn()
        if r is not None:
            print(r)
        return r
    except Exception:
        traceback.print_exc()


def try_each(label, fns):
    print("\n#### " + label)
    for i, fn in enumerate(fns):
        try:
            fn(); print("  ok (variant %d)" % i); return True
        except Exception as e:
            print("  variant %d failed: %s" % (i, str(e).splitlines()[0][:200]))
    print("  ALL VARIANTS FAILED: " + label); return False


step("batch options", lambda: solver.file.batch_options.set_state({"confirm_overwrite": False, "exit_on_error": False, "hide_answer": True}))
try_each("read case", [lambda: solver.file.read_case(file_name=CASE), lambda: solver.tui.file.read_case(CASE)])
try_each("read data", [lambda: solver.file.read_data(file_name=DATA), lambda: solver.tui.file.read_data(DATA)])
cz, bc = solver.setup.cell_zone_conditions, solver.setup.boundary_conditions
solids = step("solid zones", lambda: list(cz.solid.keys())) or []
walls = step("wall zones", lambda: list(bc.wall.keys())) or []
others = {}
for kind in (getattr(bc, "child_names", None) or []):
    try:
        ks = list(getattr(bc, kind).keys())
        if ks and kind != "wall":
            others[kind] = ks
    except Exception:
        pass
step("other zones", lambda: others)
fan_zones = [z for k, v in others.items() if k in ("fan", "interior") for z in v if re.match(r"^fan_\d", z)]
step("fan zones", lambda: fan_zones)
surf = solver.results.surfaces
xf0, xf1 = meta["fanwall_x_m"]
for nm, xv in (("px-fanup", xf0 - 0.010), ("px-fandn", xf1 + 0.010), ("px-front", 0.015), ("px-rear", 0.735), ("px-mark", meta["marker_x_m"])):
    try_each("plane " + nm, [lambda nm=nm, xv=xv: surf.plane_surface.__setitem__(nm, {"method": "yz-plane", "x": xv})])
rd = solver.solution.report_definitions
vals = {}


def vol(name, zones):
    if zones:
        try_each("report " + name, [lambda: rd.volume.__setitem__(name, {"report_type": "volume-max", "field": "temperature", "cell_zones": zones})])


def srf(name, rtype, field, surfs):
    if surfs:
        try_each("report " + name, [lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs})])


# Icepak merges same-material blocks into one zone unless solve_allow_zone_merge 0: die1-solid may hold both dies
vol("tj1", [z for z in solids if z.startswith("die")]); vol("tj2", [z for z in solids if z.startswith("die2")])
vol("dimm-tmax", [z for z in solids if z.startswith("dimm")]); vol("drive-tmax", [z for z in solids if z.startswith("drive")])
vol("psu-tmax", [z for z in solids if z.startswith("psu")]); vol("board-tmax", [z for z in solids if z.startswith("board")])
for z in fan_zones:
    srf("m-" + z, "surface-massflowrate", "", [z])
srf("m-mark", "surface-massflowrate", "", ["px-mark"])
srf("p-fanup", "surface-areaavg", "pressure", ["px-fanup"]); srf("p-fandn", "surface-areaavg", "pressure", ["px-fandn"])
srf("p-front", "surface-areaavg", "pressure", ["px-front"]); srf("p-rear", "surface-areaavg", "pressure", ["px-rear"])
srf("t-fandn", "surface-massavg", "temperature", ["px-fandn"]); srf("u-mark", "surface-areaavg", "x-velocity", ["px-mark"])
outs = [z for k, v in others.items() if k in ("pressure_outlet", "outlet_vent") for z in v]
srf("t-outlet", "surface-massavg", "temperature", ["px-rear"]); srf("m-outlet", "surface-massflowrate", "", outs[:1])
for name in ["tj1", "tj2", "dimm-tmax", "drive-tmax", "psu-tmax", "board-tmax", "m-mark", "p-fanup", "p-fandn", "p-front", "p-rear", "t-fandn", "u-mark", "t-outlet", "m-outlet"] + ["m-" + z for z in fan_zones]:
    r = step("compute " + name, lambda name=name: rd.compute(report_defs=[name]))
    try:
        r = r[0] if isinstance(r, list) else r
        v = r[name]
        vals[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        pass


def g(k, d=float("nan")):
    return vals.get(k, d)


RHO = 101325.0 / (287.05 * TIN)
mtot = abs(g("m-outlet")) if "m-outlet" in vals else abs(g("m-mark"))
fan_flows = {z: g("m-" + z) for z in fan_zones}
derived = dict(m_total_kg_s=mtot, Q_total_m3_s=mtot / RHO, Q_total_cfm=mtot / RHO * 2118.88, dp_fan_Pa=g("p-fandn") - g("p-fanup"),
               dp_system_total_Pa=g("p-front") - g("p-rear"), dp_front_rear_Pa=g("p-front") - g("p-rear"), v_fan_face_m_s=float("nan"),
               m_hs1=float("nan"), m_hs2=float("nan"), m_bypass_top=float("nan"), m_plane280=g("m-mark"), hs_share=float("nan"), bypass_top_share=float("nan"),
               fan_flows=fan_flows, theta_JA1=(g("tj1") - TIN) / P["cpu"], theta_JA2=(g("tj2") - TIN) / P["cpu"],
               air_dT_K=g("t-outlet") - TIN, energy_air_W=mtot * 1006.0 * (g("t-outlet") - TIN))
cells = 0
for lg in sorted(glob.glob("logs/ice_%s_*.log" % PROJ)):
    for line in open(lg, errors="ignore"):
        mm_ = re.search(r"HEXAS:\s*(\d+)", line)
        if mm_:
            cells = int(mm_.group(1))
summary = dict(tag=TAG, tool="icepak", mesh="icepak:%s" % meta["level"], level=meta["level"], cells=cells, mode=meta["mode"],
               mdot_set=(meta["qfixed"] * RHO if meta["mode"] == "fixed" else None), T_in_K=TIN, bezel_pct=meta["bezel"], failed_fan=meta["failed"],
               fandir=1, fanscale=1, turb=meta["turb"], baffle=meta["baffle"], power_W=P, iterations=meta["iters"], monitors=vals, derived=derived,
               zones=dict(solids=solids, others=others), solve_seconds=None, total_seconds=round(time.time() - t0, 1), monitor_file="")
json.dump(summary, open("results/%s.json" % TAG, "w"), indent=2)
print("\n#### SUMMARY"); print(json.dumps(summary, indent=2)); print("\n#### DONE " + TAG)
solver.exit()
