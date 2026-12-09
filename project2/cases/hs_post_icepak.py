# Fluent 2024 R1 Python journal -- post-process a classic-Icepak solution with the SAME metric
# definitions as hs_case.py, so Fluent and Icepak results land in one results.csv.
#
#   fluent 3ddp -g -t4 -mpi=openmpi -i cases/hs_post_icepak.py     (env: IC_PROJ, IC_ID, IC_TAG)
#
# Reads icepak/<IC_PROJ>/<IC_ID>.cas + .dat (Icepak's Fluent files), lists the zones Icepak created,
# maps them to the package parts by name pattern, computes Tj, Tc, interface temperatures, the
# sink-section pressure drop, and the TUI flux tables; writes results/<IC_TAG>.json.
import json
import os
import re
import sys
import time
import traceback

PROJ = os.environ.get("IC_PROJ", "hs_p3_coarse_v2")
SID = os.environ.get("IC_ID", "s1")
TAG = os.environ.get("IC_TAG") or ("ice_" + PROJ)
meta = json.load(open("icepak/%s.json" % PROJ))
TAMB = meta["T_amb_C"] + 273.15
P = meta["power_W"]
# Icepak solves the non-conformal case (<id>.nc.cas) and writes Fluent data as <id>.fdat
CASE = "icepak/%s/%s.nc.cas" % (PROJ, SID)
if not os.path.exists(CASE):
    CASE = "icepak/%s/%s.cas" % (PROJ, SID)
DATA = "icepak/%s/%s.fdat" % (PROJ, SID)
t0 = time.time()


def step(label, fn, fatal=False):
    print("\n#### " + label)
    try:
        r = fn()
        if r is not None:
            print(r)
        return r
    except Exception:
        traceback.print_exc()
        if fatal:
            solver.exit()
            sys.exit(1)


def try_each(label, fns):
    print("\n#### " + label)
    for i, fn in enumerate(fns):
        try:
            r = fn()
            print("  ok (variant %d)" % i)
            return r if r is not None else True
        except Exception as e:
            print("  variant %d failed: %s" % (i, str(e).splitlines()[0][:200]))
    print("  ALL VARIANTS FAILED: " + label)
    return None


step("batch options", lambda: solver.file.batch_options.set_state({"confirm_overwrite": False, "exit_on_error": False, "hide_answer": True}))
try_each("read case", [
    lambda: solver.file.read_case(file_name=CASE),
    lambda: solver.tui.file.read_case(CASE),
])
try_each("read data %s" % DATA, [
    lambda: solver.file.read_data(file_name=DATA),
    lambda: solver.tui.file.read_data(DATA),
    lambda: solver.tui.file.read_data("icepak/%s/%s.dat" % (PROJ, SID)),
])
cz = solver.setup.cell_zone_conditions
bc = solver.setup.boundary_conditions
solids = step("solid zones", lambda: list(cz.solid.keys())) or []
fluids = step("fluid zones", lambda: list(cz.fluid.keys())) or []
walls = step("wall zones", lambda: list(bc.wall.keys())) or []
others = {}
for kind in (getattr(bc, "child_names", None) or ["pressure_outlet", "mass_flow_inlet", "velocity_inlet", "pressure_inlet", "outflow", "symmetry", "interior"]):
    try:
        ks = list(getattr(bc, kind).keys())
        if ks and kind != "wall":
            others[kind] = ks
    except Exception:
        pass
step("other zones", lambda: others)
step("TUI list-zones", lambda: solver.tui.define.boundary_conditions.list_zones())


def match(names, *pats):
    out = []
    for n in names:
        if any(re.search(p, n) for p in pats):
            out.append(n)
    return out


# Icepak names Fluent zones after the objects: e.g. die, die-shadow, hs-base, hs-pin-0 ...; we map by pattern
Z = dict(
    die=match(solids, r"^die"), hs=match(solids, r"^hs"), lid=match(solids, r"^lid"), tim1=match(solids, r"^tim1"),
    tim2=match(solids, r"^tim2"), sub=match(solids, r"^sub"), pcb=match(solids, r"^pcb"),
)
# Icepak side numbering (from the .diag file): side1/2 = -x/+x, side3/4 = -y/+y, side5 = bottom (-z),
# side6 = top (+z); "-n" suffixes are extra pieces and the coupled partner (shadow) zones.
rd = solver.solution.report_definitions


def area_of(zone):
    try:
        rd.surface["area-tmp"] = {"report_type": "surface-area", "surface_names": [zone]}
        r = rd.compute(report_defs=["area-tmp"])
        r = r[0] if isinstance(r, list) else r
        v = r["area-tmp"]
        return float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        return float("nan")


hs5 = [w for w in walls if re.match(r"^hs-side5", w)]
areas = {w: area_of(w) for w in hs5}
step("hs bottom piece areas", lambda: areas)
A_TIM2 = (2 * 15e-3) ** 2
hs_bottom = sorted(hs5, key=lambda w: abs(areas[w] - A_TIM2))[:1]
W = dict(
    die_top=[w for w in walls if w == "tim1-side5"],
    lid_bottom=[w for w in walls if w == "tim1-side6"],
    lid_top=[w for w in walls if w == "tim2-side5"],
    hs_bottom=hs_bottom,
    hs_air=[w for w in walls if re.match(r"^hs-side", w) and not re.match(r"^hs-side5", w)],
    air_walls=[w for w in walls if not re.match(r"^(cabinet|inlet)", w)],
)
step("zone map", lambda: dict(Z=Z, W=W))

surf = solver.results.surfaces
xc, yc, zc = meta["lid_top_centre_m"]
try_each("point tc", [lambda: surf.point_surface.__setitem__("tc", {"point": [xc, yc, zc - 1e-5]})])
x_up, x_dn = meta["hs_x_range_m"][0] - 0.010, meta["hs_x_range_m"][1] + 0.010
for nm, xv in (("px-up", x_up), ("px-dn", x_dn)):
    try_each("plane %s" % nm, [lambda nm=nm, xv=xv: surf.plane_surface.__setitem__(nm, {"method": "yz-plane", "x": xv})])

vals = {}


def vol(name, rtype, zones):
    if not zones:
        return
    try_each("report " + name, [lambda: rd.volume.__setitem__(name, {"report_type": rtype, "field": "temperature", "cell_zones": zones})])


def srf(name, rtype, field, surfs):
    if not surfs:
        return
    try_each("report " + name, [lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs})])


vol("die-tmax", "volume-max", Z["die"])
vol("die-tavg", "volume-average", Z["die"])
vol("hs-tmax", "volume-max", Z["hs"])
srf("tc-point", "surface-vertexavg", "temperature", ["tc"])
srf("dietop-t", "surface-areaavg", "temperature", W["die_top"][:1])
srf("lidbot-t", "surface-areaavg", "temperature", W["lid_bottom"][:1])
srf("lidtop-t", "surface-areaavg", "temperature", W["lid_top"][:1])
srf("hsbot-t", "surface-areaavg", "temperature", W["hs_bottom"][:1])
srf("hswet-t", "surface-areaavg", "temperature", W["hs_air"])
srf("pup-p", "surface-areaavg", "pressure", ["px-up"])
srf("pdn-p", "surface-areaavg", "pressure", ["px-dn"])
srf("pup-u", "surface-areaavg", "x-velocity", ["px-up"])
srf("hswet-tmax", "surface-facetmax", "temperature", W["hs_air"])
for name in ("die-tmax", "die-tavg", "hs-tmax", "tc-point", "dietop-t", "lidbot-t", "lidtop-t", "hsbot-t", "hswet-t", "hswet-tmax", "pup-p", "pdn-p", "pup-u"):
    r = step("compute " + name, lambda name=name: rd.compute(report_defs=[name]))
    try:
        if isinstance(r, list):
            r = r[0]
        v = r[name]
        vals[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        pass

for stale in ("results/%s.hflux.txt" % TAG, "results/%s.rflux.txt" % TAG):
    if os.path.exists(stale):
        os.remove(stale)
try_each("TUI heat-transfer fluxes -> file", [
    lambda: solver.tui.report.fluxes.heat_transfer("yes", "yes", "results/%s.hflux.txt" % TAG),
    lambda: solver.tui.report.fluxes.heat_transfer("no", *(W["air_walls"] + ["()", "yes", "results/%s.hflux.txt" % TAG])),
])
if meta.get("rad", "none") != "none":
    try_each("TUI radiation fluxes -> file", [
        lambda: solver.tui.report.fluxes.rad_heat_trans("yes", "yes", "results/%s.rflux.txt" % TAG),
    ])


def read_flux_file(path):
    out = {}
    try:
        for line in open(path):
            t = line.split()
            if len(t) == 2:
                try:
                    out[t[0]] = float(t[1])
                except ValueError:
                    pass
    except OSError:
        pass
    return out


hflux = read_flux_file("results/%s.hflux.txt" % TAG)
rflux = read_flux_file("results/%s.rflux.txt" % TAG)
step("hflux", lambda: hflux)


def g(k, d=float("nan")):
    return vals.get(k, d)


tj = g("die-tmax")
# Icepak's heatsink-object wall zones overlap (fin faces appear under several side names), so the
# sink share is taken from what ENTERS the sink through its base bottom (all hs-side5 pieces on the
# solid side, i.e. positive values), and the board share is the remainder of the source.
q_hs = sum(v for k, v in hflux.items() if re.match(r"^hs-side5", k) and v > 0)
q_board = P - q_hs
derived = dict(
    theta_JA_K_W=(tj - TAMB) / P, theta_JC_K_W=(tj - g("tc-point")) / P, psi_JT_K_W=(tj - g("lidtop-t")) / P,
    R_die_K_W=(tj - g("dietop-t")) / P, R_tim1_K_W=(g("dietop-t") - g("lidbot-t")) / P,
    R_lid_K_W=(g("lidbot-t") - g("lidtop-t")) / P, R_tim2_K_W=(g("lidtop-t") - g("hsbot-t")) / P,
    R_hs_base_K_W=(g("hsbot-t") - g("hswet-t")) / P, R_hs_air_K_W=(g("hswet-t") - TAMB) / P,
    dP_hs_section_Pa=g("pup-p") - g("pdn-p"),
    q_hs_full_W=q_hs, q_board_side_full_W=q_board, q_air_walls_full_W=q_hs + q_board,
    qrad_hs_full_W=0.5 * sum(abs(v) for k, v in rflux.items() if re.match(r"^hs-side", k) and not re.match(r"^hs-side5", k)),
    qrad_air_walls_full_W=0.5 * sum(abs(v) for k, v in rflux.items() if not re.match(r"^(inlet|cabinet|Net)", k)),
    hflux_W=hflux, rflux_W=rflux,
)
if meta["bc"] == "forced":
    derived["fan_power_W"] = derived["dP_hs_section_Pa"] * meta["vel_m_s"] * meta["domain_cross_section_m2"]
summary = dict(tag=TAG, tool="icepak", mesh="icepak:%s" % meta["level"], level=meta["level"], cells=vals.get("cells", 0), bc=meta["bc"],
               pitch_mm=meta["pitch_mm"], fin_t_mm=meta["fin_t_mm"], n_fins=meta["n_fins_full"], vel_m_s=meta["vel_m_s"], T_amb_K=TAMB,
               power_W=P, turb=meta["turb"], rad=meta["rad"], k_tim1=meta["k_tim1"], k_tim2=meta["k_tim2"], emis_hs=meta["emis_hs"],
               iterations=meta["iters"], monitors=vals, derived=derived, zones=dict(Z=Z, W=W, others=others),
               total_seconds=round(time.time() - t0, 1), monitor_file="")
import glob
cells = 0
for lg in sorted(glob.glob("logs/ice_%s_*.log" % PROJ)):
    for line in open(lg, errors="ignore"):
        m = re.search(r"HEXAS:\s*(\d+)", line)
        if m:
            cells = int(m.group(1))
summary["cells"] = cells
json.dump(summary, open("results/%s.json" % TAG, "w"), indent=2)
print("\n#### SUMMARY")
print(json.dumps(summary, indent=2))
print("\n#### DONE " + TAG)
solver.exit()
