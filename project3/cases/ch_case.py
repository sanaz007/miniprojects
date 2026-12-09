# Fluent 2024 R1 Python journal -- Project 3, 2U chassis airflow, one case end to end.
#
#   fluent 3ddp -g -t32 -mpi=openmpi -i cases/ch_case.py
#
# Env inputs (set them before launching Fluent):
#   C3_MESH     mesh/ch_coarse.msh (+ .json sidecar)                          default mesh/ch_coarse.msh
#   C3_MODE     fan  : six fan zones with the polynomial P-Q curve (the real case)
#               dp   : fans impose a constant pressure rise C3_DPFAN (Pa) -> samples the system curve
#               flow : fans made interior, front inlet = mass-flow inlet C3_MDOT (system impedance)
#   C3_DPFAN    fan pressure rise for dp mode, Pa                                default 100
#   C3_MDOT     total mass flow kg/s for flow mode                             default 0.10
#   C3_TIN      inlet air temperature degC (ASHRAE A2 = 35)                    default 35
#   C3_BEZEL    perforated-bezel open area %, 40 | 60 | 100 (none)             default 40
#   C3_FAILED   index 1..6 of a blanked-off (failed) fan, 0 = none              default 0
#   C3_FANDIR   +1 / -1 fan blowing direction relative to the face normal      default 1
#   C3_FANSCALE scale factor on the fan pressure curve (fan speed derating)   default 1
#   C3_TURB     sst | rke                                                       default sst
#   C3_ITERS    iterations                                                      default 400
#   C3_TAG, C3_SAVE, C3_PROBE as in Projects 1-2
import json
import math
import os
import sys
import time
import traceback

t0 = time.time()
MESH = os.environ.get("C3_MESH", "mesh/ch_coarse.msh")
MODE = os.environ.get("C3_MODE", "fan")
MDOT = float(os.environ.get("C3_MDOT", "0.10"))
DPFAN = float(os.environ.get("C3_DPFAN", "100"))
TIN_C = float(os.environ.get("C3_TIN", "35"))
BEZEL = float(os.environ.get("C3_BEZEL", "40"))
FAILED = int(os.environ.get("C3_FAILED", "0"))
FANDIR = int(os.environ.get("C3_FANDIR", "1"))
FANSCALE = float(os.environ.get("C3_FANSCALE", "1"))
TURB = os.environ.get("C3_TURB", "sst")
ITERS = int(os.environ.get("C3_ITERS", "400"))
SAVE = os.environ.get("C3_SAVE", "0") == "1"
PROBE = os.environ.get("C3_PROBE", "0") == "1"
meta = json.load(open(MESH + ".json"))
TAG = os.environ.get("C3_TAG") or "ch_%s_%s%s_b%g_t%g%s" % (meta["level"], MODE, ("%.3f" % MDOT if MODE == "flow" else ("%g" % DPFAN if MODE == "dp" else "")), BEZEL, TIN_C, ("_f%d" % FAILED if FAILED else ""))
TIN = TIN_C + 273.15
RHO = 101325.0 / (287.05 * TIN)
# representative 60 x 60 x 38 mm high-static server fan (Delta FFB0612EHE class): 316 Pa shut-off,
# 0.028 m3/s free delivery; quadratic fit dP = f1 + f3 v^2 with v the face velocity over 3600 mm2
FAN_A = meta["fan_area_m2"]
V_FREE = 0.028 / FAN_A
FAN_F1, FAN_F3 = 316.0 * FANSCALE, -316.0 * FANSCALE / V_FREE ** 2
# perforated plate loss coefficient (Idelchik thin-plate form) K = (0.707 (1-f)^0.375 + 1 - f)^2 / f^2
f_open = BEZEL / 100.0
K_BEZEL = 0.0 if f_open >= 1 else (0.707 * (1 - f_open) ** 0.375 + 1 - f_open) ** 2 / f_open ** 2
DM = 0.001
print("CASE %s mesh=%s mode=%s mdot=%g Tin=%g bezel=%g%% K=%.2f failed=%d fandir=%d iters=%d" %
      (TAG, MESH, MODE, MDOT, TIN_C, BEZEL, K_BEZEL, FAILED, FANDIR, ITERS))
for stale in ("results/%s.mon.out" % TAG, "results/%s.hflux.txt" % TAG):
    if os.path.exists(stale):
        os.remove(stale)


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
            print("FATAL at step: " + label)
            solver.exit()
            sys.exit(1)


def try_each(label, fns):
    print("\n#### " + label)
    for i, fn in enumerate(fns):
        try:
            fn()
            print("  ok (variant %d)" % i)
            return True
        except Exception as e:
            print("  variant %d failed: %s" % (i, str(e).splitlines()[0][:200]))
    print("  ALL VARIANTS FAILED: " + label)
    return False


def names(obj):
    return dict(children=getattr(obj, "child_names", None), commands=getattr(obj, "command_names", None))


def probe(label, obj, allowed=()):
    if not PROBE:
        return
    step("PROBE " + label + " names", lambda: names(obj))
    step("PROBE " + label + " state", lambda: obj.get_state())
    for a in allowed:
        step("PROBE %s.%s allowed" % (label, a), lambda: getattr(obj, a).allowed_values())


step("batch options", lambda: solver.file.batch_options.set_state({"confirm_overwrite": False, "exit_on_error": True, "hide_answer": True}))
step("read mesh", lambda: solver.file.read(file_type="mesh", file_name=MESH), fatal=True)
step("mesh check", lambda: solver.mesh.check())
step("energy on", lambda: setattr(solver.setup.models.energy, "enabled", True))
vis = solver.setup.models.viscous
if TURB == "rke":
    try_each("realizable k-epsilon", [lambda: (setattr(vis, "model", "k-epsilon"), setattr(vis, "k_epsilon_model", "realizable"), setattr(vis, "near_wall_treatment", "enhanced-wall-treatment"))])
else:
    try_each("k-omega SST", [lambda: (setattr(vis, "model", "k-omega"), setattr(vis, "k_omega_model", "sst"))])

# ---------------------------------------------------------------- materials
mat = solver.setup.materials
step("copy copper", lambda: mat.database.copy_by_name(type="solid", name="copper"))
step("copy aluminum", lambda: mat.database.copy_by_name(type="solid", name="aluminum"))


def new_solid(name, rho, cp, k, formula):
    st = {"chemical_formula": formula, "density": {"option": "constant", "value": rho},
          "specific_heat": {"option": "constant", "value": cp}, "thermal_conductivity": {"option": "constant", "value": k}}
    try_each("solid material " + name, [lambda: (mat.solid.create(name), mat.solid[name].set_state(st))])


for nm, rho, cp, k in (("silicon", 2330, 712, 130), ("tim", 2500, 1000, 3.0), ("al6063", 2700, 900, 201), ("air-still", 1.16, 1006, 0.0262),
                       ("substrate", 1900, 1000, 25.0), ("pcb", 1900, 1200, 25.5), ("dimm-mat", 2000, 900, 10.0), ("drive-mat", 2700, 900, 20.0),
                       ("psu-mat", 3000, 800, 5.0), ("steel", 8000, 500, 16.0), ("plastic", 1200, 1500, 0.2)):
    new_solid(nm, rho, cp, k, nm[:4])


def ortho(name, kxy, kz):
    tc = mat.solid[name].thermal_conductivity
    try_each("orthotropic " + name, [lambda: tc.set_state({"option": "orthotropic", "orthotropic": {
        "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
        "conductivity_0": {"option": "constant", "value": kxy}, "conductivity_1": {"option": "constant", "value": kxy},
        "conductivity_2": {"option": "constant", "value": kz}}})])


ortho("substrate", 25.0, 0.5)
ortho("pcb", 25.5, 0.33)
air = mat.fluid["air"]
AIRT = [(273.15, 1.716e-5, 0.0243), (323.15, 1.962e-5, 0.0280), (373.15, 2.190e-5, 0.0314), (473.15, 2.590e-5, 0.0386)]
try_each("air incompressible-ideal-gas", [lambda: air.density.set_state({"option": "incompressible-ideal-gas"})])
try_each("air mu(T)", [lambda: air.viscosity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, m] for T, m, k in AIRT]})])
try_each("air k(T)", [lambda: air.thermal_conductivity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, k] for T, m, k in AIRT]})])

# ---------------------------------------------------------------- cell zones + sources
cz = solver.setup.cell_zone_conditions
ZMAT = {"board": "pcb", "sub": "substrate", "die1": "silicon", "die2": "silicon", "tim1": "tim", "lid": "copper", "cavity": "air-still",
        "tim2": "tim", "gap": "air-still", "hs1": "al6063", "hs2": "al6063", "dimm": "dimm-mat", "drive": "drive-mat", "psu": "psu-mat",
        "fanwall": "steel", "baffle": "plastic"}
for z, m in ZMAT.items():
    if z in cz.solid.keys():
        step("material %s -> %s" % (z, m), lambda z=z, m=m: setattr(cz.solid[z], "material", m))
for z, q in meta["sources_W_m3"].items():
    try_each("source %s %.4g W/m3" % (z, q), [lambda z=z, q=q: cz.solid[z].source_terms.set_state({"sources": True, "source_terms": {"energy": [{"option": "value", "value": q}]}})])

# ---------------------------------------------------------------- boundary conditions
bc = solver.setup.boundary_conditions
if PROBE:
    step("PROBE bc children", lambda: names(bc))
FANS = ["fan-%d" % i for i in range(1, 7)]
if MODE == "flow":
    try_each("fans -> interior", [
        lambda: bc.set_zone_type(zone_list=FANS, new_type="interior"),
        lambda: [solver.tui.define.boundary_conditions.zone_type(f, "interior") for f in FANS],
    ])
    try_each("inlet -> mass-flow-inlet", [
        lambda: bc.set_zone_type(zone_list=["inlet"], new_type="mass-flow-inlet"),
        lambda: solver.tui.define.boundary_conditions.zone_type("inlet", "mass-flow-inlet"),
    ])
    step("mass_flow_inlet keys", lambda: list(bc.mass_flow_inlet.keys()))
    mfi = None
    for key in ("inlet",) + tuple(bc.mass_flow_inlet.keys()):
        try:
            mfi = bc.mass_flow_inlet[key]
            break
        except Exception as e:
            print("  mass_flow_inlet[%s] failed: %s" % (key, str(e)[:100]))
    if mfi is None:
        print("FATAL: no mass-flow inlet object after zone-type change"); solver.exit(); sys.exit(1)
    probe("mass_flow_inlet", mfi)
    try_each("inlet mass flow %.4f kg/s" % MDOT, [
        lambda: mfi.momentum.mass_flow_rate.set_state({"option": "value", "value": MDOT}),
        lambda: mfi.momentum.set_state({"mass_flow_rate": {"option": "value", "value": MDOT}}),
        lambda: mfi.set_state({"momentum": {"mass_flow_specification_method": "Mass Flow Rate", "mass_flow_rate": {"option": "value", "value": MDOT}}}),
    ])
    try_each("inlet T", [lambda: mfi.thermal.t0.set_state({"option": "value", "value": TIN}), lambda: mfi.thermal.t.set_state({"option": "value", "value": TIN})])
    try_each("inlet turbulence", [lambda: mfi.turbulence.set_state({"turbulent_specification": "Intensity and Viscosity Ratio", "turbulent_intensity": 0.05, "turbulent_viscosity_ratio": 10})])
else:
    pin = bc.pressure_inlet["inlet"]
    probe("pressure_inlet", pin)
    try_each("inlet total T", [lambda: pin.thermal.t0.set_state({"option": "value", "value": TIN}), lambda: pin.thermal.t.set_state({"option": "value", "value": TIN})])
    try_each("inlet turbulence", [lambda: pin.turbulence.set_state({"turbulent_specification": "Intensity and Viscosity Ratio", "turbulent_intensity": 0.05, "turbulent_viscosity_ratio": 10})])
    for f in FANS:
        fan = bc.fan[f]
        if f == "fan-1":
            probe("fan", fan)
        if FAILED and f == "fan-%d" % FAILED:
            try_each("failed fan %s -> wall" % f, [lambda f=f: bc.set_zone_type(zone_list=[f], new_type="wall"),
                                                   lambda f=f: solver.tui.define.boundary_conditions.zone_type(f, "wall")])
            continue
        coeffs = [DPFAN] if MODE == "dp" else [FAN_F1, 0.0, FAN_F3]
        try_each("fan curve %s %s" % (f, coeffs), [
            lambda fan=fan: fan.set_state({"dir": FANDIR, "pressure_jump": {"option": "polynomial", "function_of": "normal-velocity", "polynomial": coeffs},
                                           "limit_range": MODE != "dp", "v_min": 0.0, "v_max": V_FREE}),
            lambda fan=fan: fan.set_state({"dir": FANDIR, "pressure_jump": {"option": "polynomial", "function_of": "normal-velocity", "polynomial": coeffs}}),
        ])
        if f == "fan-1":
            step("fan-1 state", lambda: fan.get_state())
out = bc.pressure_outlet["outlet"]
try_each("outlet backflow T", [lambda: out.thermal.t0.set_state({"option": "value", "value": TIN})])
pj = bc.porous_jump["bezel"]
probe("porous_jump", pj)
if K_BEZEL > 0:
    try_each("bezel porous jump K=%.2f" % K_BEZEL, [
        lambda: pj.set_state({"alpha": 1e12, "dm": DM, "c2": K_BEZEL / DM}),
        lambda: pj.set_state({"porous_media_permeability": 1e12, "porous_media_thickness": DM, "pressure_jump_coefficient": {"option": "value", "value": K_BEZEL / DM}}),
        lambda: pj.set_state({"alpha": {"option": "value", "value": 1e12}, "dm": {"option": "value", "value": DM}, "c2": {"option": "value", "value": K_BEZEL / DM}}),
    ])
else:
    try_each("bezel open (no loss)", [lambda: pj.set_state({"alpha": 1e12, "dm": DM, "c2": 0.0}), lambda: bc.set_zone_type(zone_list=["bezel"], new_type="interior")])
step("bezel state", lambda: pj.get_state())

# ---------------------------------------------------------------- surfaces / reports
surf = solver.results.surfaces
fw_x0, fw_x1 = 0.160, 0.185
for nm, xv in (("px-fanup", fw_x0 - 0.010), ("px-fandn", fw_x1 + 0.010), ("px-front", 0.015), ("px-rear", 0.735)):
    try_each("plane " + nm, [lambda nm=nm, xv=xv: surf.plane_surface.__setitem__(nm, {"method": "yz-plane", "x": xv})])
rd = solver.solution.report_definitions


def vol(name, rtype, zones):
    try_each("report " + name, [lambda: rd.volume.__setitem__(name, {"report_type": rtype, "field": "temperature", "cell_zones": zones})])


def srf(name, rtype, field, surfs):
    try_each("report " + name, [lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs})])


vol("tj1", "volume-max", ["die1"]); vol("tj2", "volume-max", ["die2"])
vol("dimm-tmax", "volume-max", ["dimm"]); vol("drive-tmax", "volume-max", ["drive"]); vol("psu-tmax", "volume-max", ["psu"])
vol("hs1-tmax", "volume-max", ["hs1"]); vol("board-tmax", "volume-max", ["board"])
for f in FANS:
    srf("m-" + f, "surface-massflowrate", "", [f])
srf("m-inlet", "surface-massflowrate", "", ["inlet"]); srf("m-outlet", "surface-massflowrate", "", ["outlet"])
srf("m-hs1", "surface-massflowrate", "", ["hsflow-1"]); srf("m-hs2", "surface-massflowrate", "", ["hsflow-2"])
srf("m-bypass-top", "surface-massflowrate", "", ["bypass-top"]); srf("m-plane280", "surface-massflowrate", "", ["plane-280"])
srf("p-fanup", "surface-areaavg", "pressure", ["px-fanup"]); srf("p-fandn", "surface-areaavg", "pressure", ["px-fandn"])
srf("pt-inlet", "surface-areaavg", "total-pressure", ["inlet"]); srf("p-inlet", "surface-areaavg", "pressure", ["inlet"])
srf("p-front", "surface-areaavg", "pressure", ["px-front"]); srf("p-rear", "surface-areaavg", "pressure", ["px-rear"])
srf("t-outlet", "surface-massavg", "temperature", ["outlet"]); srf("t-fandn", "surface-massavg", "temperature", ["px-fandn"])
srf("t-hs1in", "surface-massavg", "temperature", ["hsflow-1"])
MON = ["tj1", "tj2", "dimm-tmax", "psu-tmax", "m-inlet", "m-hs1", "m-hs2", "m-bypass-top", "p-fanup", "p-fandn", "pt-inlet", "t-outlet"]
EXTRA = ["drive-tmax", "hs1-tmax", "board-tmax", "m-outlet", "m-plane280", "p-inlet", "p-front", "p-rear", "t-fandn", "t-hs1in"] + ["m-" + f for f in FANS]
MONFILE = "results/%s.mon.out" % TAG
try_each("monitor file", [lambda: solver.solution.monitor.report_files.__setitem__("mon", {"report_defs": MON, "file_name": MONFILE, "frequency": 1, "print": True})])

# ---------------------------------------------------------------- solve
step("methods coupled", lambda: solver.solution.methods.p_v_coupling.set_state({"flow_scheme": "Coupled"}))
step("pseudo time", lambda: solver.solution.methods.pseudo_time_method.formulation.set_state({"coupled_solver": "global-time-step"}))
res = solver.solution.monitor.residual


def residual_off():
    for eq in res.equations.keys():
        res.equations[eq].check_convergence = False


try_each("residual check off", [lambda: residual_off()])
step("init hybrid", lambda: solver.solution.initialization.hybrid_initialize(), fatal=True)
step("reporting interval", lambda: setattr(solver.solution.run_calculation, "reporting_interval", 25))
t1 = time.time()
step("iterate %d" % ITERS, lambda: solver.solution.run_calculation.iterate(iter_count=ITERS), fatal=True)
t_solve = time.time() - t1

vals = {}
for name in MON + EXTRA:
    r = step("compute " + name, lambda name=name: rd.compute(report_defs=[name]))
    try:
        r = r[0] if isinstance(r, list) else r
        v = r[name]
        vals[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        pass
walls = list(bc.wall.keys())
AIRW = [w for w in walls if w.startswith("wall-air-") and not w.endswith("-shadow")] + [w for w in walls if w.startswith("wall-ext-air")]
try_each("TUI heat-transfer fluxes -> file", [lambda: solver.tui.report.fluxes.heat_transfer("no", *(AIRW + ["inlet", "outlet", "()", "yes", "results/%s.hflux.txt" % TAG]))])
hflux = {}
try:
    for line in open("results/%s.hflux.txt" % TAG):
        t = line.split()
        if len(t) == 2:
            try:
                hflux[t[0]] = float(t[1])
            except ValueError:
                pass
except OSError:
    pass


def g(k, d=float("nan")):
    return vals.get(k, d)


P = meta["power_W"]
mtot = abs(sum(g("m-" + f, 0.0) for f in FANS)) if MODE in ("fan", "dp") else abs(g("m-inlet"))
Q = mtot / RHO
derived = dict(
    m_total_kg_s=mtot, Q_total_m3_s=Q, Q_total_cfm=Q * 2118.88,
    dp_fan_Pa=g("p-fandn") - g("p-fanup"), dp_system_total_Pa=g("pt-inlet") - 0.0, dp_front_rear_Pa=g("p-front") - g("p-rear"),
    v_fan_face_m_s=Q / (FAN_A * (6 - (1 if FAILED else 0))),
    m_hs1=abs(g("m-hs1")), m_hs2=abs(g("m-hs2")), m_bypass_top=abs(g("m-bypass-top")), m_plane280=abs(g("m-plane280")),
    hs_share=(abs(g("m-hs1")) + abs(g("m-hs2"))) / mtot if mtot else float("nan"),
    bypass_top_share=abs(g("m-bypass-top")) / mtot if mtot else float("nan"),
    fan_flows={f: abs(g("m-" + f)) for f in FANS},
    dp_fan_curve_Pa=(FAN_F1 + FAN_F3 * (mtot / RHO / (FAN_A * (6 - (1 if FAILED else 0)))) ** 2) if MODE == "fan" else (DPFAN if MODE == "dp" else float("nan")),
    theta_JA1=(g("tj1") - TIN) / P["cpu"], theta_JA2=(g("tj2") - TIN) / P["cpu"],
    air_dT_K=g("t-outlet") - TIN, energy_air_W=mtot * 1006.0 * (g("t-outlet") - TIN),
    fan_curve=dict(f1=FAN_F1, f3=FAN_F3, v_free=V_FREE, dp_shutoff=FAN_F1), K_bezel=K_BEZEL, hflux=hflux,
)
summary = dict(tag=TAG, mesh=MESH, level=meta["level"], cells=meta["cells"], mode=MODE, mdot_set=MDOT if MODE == "flow" else None, dpfan_set=DPFAN if MODE == "dp" else None,
               T_in_K=TIN, bezel_pct=BEZEL, failed_fan=FAILED, fandir=FANDIR, fanscale=FANSCALE, turb=TURB, baffle=meta["baffle"],
               power_W=P, iterations=ITERS, monitors=vals, derived=derived, solve_seconds=round(t_solve, 1),
               total_seconds=round(time.time() - t0, 1), monitor_file=MONFILE)
json.dump(summary, open("results/%s.json" % TAG, "w"), indent=2)
print("\n#### SUMMARY")
print(json.dumps(summary, indent=2))
if SAVE:
    step("write case+data", lambda: solver.file.write(file_type="case-data", file_name="cases/%s.cas.h5" % TAG))
print("\n#### DONE %s" % TAG)
solver.exit()
