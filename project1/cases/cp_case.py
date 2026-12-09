# Fluent 2024 R1 Python journal -- Project 1 cold plate, one case end to end.
#
#   fluent 3ddp -g -t16 -mpi=openmpi -i cases/cp_case.py
#
# Inputs come from environment variables (set them before launching Fluent):
#   CP_MESH      mesh file, e.g. mesh/cp_w0.5_medium.msh     (its .json sidecar is read too)
#   CP_FLOW_LPM  total flow rate, L/min (full plate; the half model gets half)  default 2
#   CP_TIN       inlet temperature, degC                                         default 25
#   CP_COOLANT   pg25 | water                                                    default pg25
#   CP_ITERS     iterations                                                      default 500
#   CP_TAG       case tag used for output file names                             default auto
#   CP_SAVE      1 to write case+data (large)                                    default 0
#
# Outputs: results/<tag>.mon.out (monitor history), results/<tag>.json (summary).
import json
import math
import os
import sys
import time
import traceback

t0 = time.time()
MESH = os.environ.get("CP_MESH", "mesh/cp_w0.5_coarse.msh")
FLOW_LPM = float(os.environ.get("CP_FLOW_LPM", "2"))
TIN_C = float(os.environ.get("CP_TIN", "25"))
COOLANT = os.environ.get("CP_COOLANT", "pg25")
ITERS = int(os.environ.get("CP_ITERS", "500"))
SAVE = os.environ.get("CP_SAVE", "0") == "1"
PWL = os.environ.get("CP_PWL", "1") == "1"      # 0 -> constant coolant properties at 30 degC
meta = json.load(open(MESH + ".json"))
TAG = os.environ.get("CP_TAG") or "cp_w%g_%s_%s_q%g_t%g" % (
    meta["channel_width_mm"], meta["level"], COOLANT, FLOW_LPM, TIN_C)
TIN = TIN_C + 273.15
Q = FLOW_LPM / 1000.0 / 60.0                       # m^3/s, full plate
V_IN = Q / meta["inlet_area_full_m2"]              # half flow / half area = full / full
P_DIE = meta["die_power_full_W"]
SRC = meta["source_W_m3"]
print("CASE %s  mesh=%s  flow=%g L/min  v_in=%.4f m/s  Tin=%g K  coolant=%s  iters=%d" %
      (TAG, MESH, FLOW_LPM, V_IN, TIN, COOLANT, ITERS))


for stale in ("results/%s.mon.out" % TAG,):
    if os.path.exists(stale):
        os.remove(stale)
        print("removed stale", stale)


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
        return None


def try_each(label, fns):
    """Try alternative API spellings in order; first that works wins."""
    print("\n#### " + label)
    for i, fn in enumerate(fns):
        try:
            r = fn()
            print("  ok (variant %d)" % i)
            return True
        except Exception as e:
            print("  variant %d failed: %s" % (i, str(e).splitlines()[0][:200]))
    print("  ALL VARIANTS FAILED: " + label)
    return False


# ---------------------------------------------------------------- batch behaviour: never prompt
step("batch options", lambda: solver.file.batch_options.set_state(
    {"confirm_overwrite": False, "exit_on_error": True, "hide_answer": True}))
step("batch options state", lambda: solver.file.batch_options.get_state())

# ---------------------------------------------------------------- mesh
step("read mesh", lambda: solver.file.read(file_type="mesh", file_name=MESH), fatal=True)
step("mesh check", lambda: solver.mesh.check())

# ---------------------------------------------------------------- models
step("energy on", lambda: setattr(solver.setup.models.energy, "enabled", True))
step("laminar", lambda: setattr(solver.setup.models.viscous, "model", "laminar"))

# ---------------------------------------------------------------- materials
mat = solver.setup.materials
step("copy copper", lambda: mat.database.copy_by_name(type="solid", name="copper"))
step("copy water", lambda: mat.database.copy_by_name(type="fluid", name="water-liquid"))


def new_solid(name, rho, cp, k, formula):
    st = {"chemical_formula": formula,
          "density": {"option": "constant", "value": rho},
          "specific_heat": {"option": "constant", "value": cp},
          "thermal_conductivity": {"option": "constant", "value": k}}
    try_each("solid material " + name, [
        lambda: (mat.solid.create(name), mat.solid[name].set_state(st)),
        lambda: (mat.solid.make_a_copy(from_="copper", to=name), mat.solid[name].set_state(st)),
        lambda: mat.solid.__setitem__(name, st),
    ])


new_solid("silicon", 2330.0, 712.0, 130.0, "si")
new_solid("tim", 2500.0, 1000.0, 5.0, "tim")

# 25 wt% propylene glycol / water: T (K), rho, cp, k, mu
PG25 = [(273.15, 1025.0, 3870.0, 0.450, 5.5e-3),
        (293.15, 1019.0, 3900.0, 0.470, 2.6e-3),
        (313.15, 1011.0, 3930.0, 0.490, 1.45e-3),
        (333.15, 1001.0, 3960.0, 0.500, 0.95e-3),
        (353.15, 990.0, 3990.0, 0.510, 0.68e-3)]


def pwl(col):
    return [{"temperature": r[0], "value": r[col]} for r in PG25]


def pwl_pairs(col):
    return [[r[0], r[col]] for r in PG25]


def const_at(col, T=303.15):
    xs = [r[0] for r in PG25]
    ys = [r[col] for r in PG25]
    for i in range(len(xs) - 1):
        if xs[i] <= T <= xs[i + 1]:
            f = (T - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])
    return ys[-1]


if COOLANT == "pg25":
    ok = try_each("create fluid pg25", [
        lambda: mat.fluid.create("pg25"),
        lambda: mat.fluid.make_a_copy(from_="water-liquid", to="pg25"),
        lambda: mat.fluid.__setitem__("pg25", {"chemical_formula": "pg25"}),
    ])
    f = mat.fluid["pg25"]
    props_used = {}
    for prop, col in (("density", 1), ("specific_heat", 2), ("thermal_conductivity", 3), ("viscosity", 4)):
        obj = getattr(f, prop)
        # NOTE: the dict form [{"temperature":..,"value":..}] crashes Fluent 24.1 (set_polynomial
        # wta[car] float) -- it wants a list of [T, value] pairs.
        okp = PWL and try_each("pg25 " + prop + " piecewise-linear", [
            lambda: obj.set_state({"option": "piecewise-linear", "piecewise_linear": pwl_pairs(col)}),
        ])
        if okp:
            props_used[prop] = "piecewise-linear"
        else:
            obj.set_state({"option": "constant", "value": const_at(col)})
            props_used[prop] = "constant@303K=%g" % const_at(col)
    step("pg25 final state", lambda: f.get_state())
    FLUID_MAT = "pg25"
else:
    props_used = {"all": "fluent water-liquid constants"}
    FLUID_MAT = "water-liquid"

# ---------------------------------------------------------------- cell zones
cz = solver.setup.cell_zone_conditions
step("assign materials", lambda: (
    setattr(cz.solid["die"], "material", "silicon"),
    setattr(cz.solid["tim1"], "material", "tim"),
    setattr(cz.solid["tim2"], "material", "tim"),
    setattr(cz.solid["ihs"], "material", "copper"),
    setattr(cz.solid["plate"], "material", "copper"),
    setattr(cz.fluid["fluid"], "material", FLUID_MAT)))
st_ = cz.solid["die"].source_terms
step("die source_terms names", lambda: getattr(st_, "child_names", "n/a"))
step("die source_terms.source_terms names", lambda: (getattr(st_.source_terms, "child_names", "n/a"),
                                                     getattr(st_.source_terms, "command_names", "n/a")))
E = [{"option": "value", "value": SRC}]
src_ok = try_each("die volumetric source %.4g W/m3" % SRC, [
    lambda: st_.set_state({"sources": True, "source_terms": {"energy": E}}),
    lambda: (setattr(st_, "sources", True), st_.source_terms.__setitem__("energy", E)),
    lambda: (setattr(st_, "sources", True), st_.source_terms.set_state({"energy": E})),
    lambda: st_.set_state({"sources": True, "source_terms": {"energy": [{"option": "constant", "value": SRC}]}}),
    lambda: (setattr(st_, "sources", True), st_.source_terms.create("energy"), st_.source_terms["energy"].set_state(E)),
])
step("die zone state", lambda: cz.solid["die"].get_state())
if not src_ok:
    print("FATAL: could not set the die heat source")
    solver.exit()
    sys.exit(1)

# ---------------------------------------------------------------- boundary conditions
bc = solver.setup.boundary_conditions
inlet = bc.velocity_inlet["inlet"]
step("inlet velocity", lambda: inlet.momentum.velocity.set_state({"option": "value", "value": V_IN}))
step("inlet thermal names", lambda: getattr(inlet.thermal, "child_names", "n/a"))
try_each("inlet temperature", [
    lambda: inlet.thermal.temperature.set_state({"option": "value", "value": TIN}),
    lambda: inlet.thermal.t.set_state({"option": "value", "value": TIN}),
    lambda: inlet.thermal.set_state({"temperature": {"option": "value", "value": TIN}}),
    lambda: inlet.thermal.set_state({"t": {"option": "value", "value": TIN}}),
])
outlet = bc.pressure_outlet["outlet"]
step("outlet thermal names", lambda: getattr(outlet.thermal, "child_names", "n/a"))
try_each("outlet backflow temperature", [
    lambda: outlet.thermal.backflow_total_temperature.set_state({"option": "value", "value": TIN}),
    lambda: outlet.thermal.t0.set_state({"option": "value", "value": TIN}),
    lambda: outlet.thermal.set_state({"backflow_total_temperature": {"option": "value", "value": TIN}}),
])
step("inlet state", lambda: inlet.get_state())
step("outlet state", lambda: outlet.get_state())
# external walls: Fluent default is heat flux = 0 (adiabatic); two-sided walls default to coupled.
step("wall-ext-plate state", lambda: bc.wall["wall-ext-plate"].get_state())
step("wall-fluid-plate thermal", lambda: bc.wall["wall-fluid-plate"].thermal.get_state())

# ---------------------------------------------------------------- reports / monitors
rd = solver.solution.report_definitions


def vol_report(name, rtype, field, zones):
    try_each("report " + name, [
        lambda: rd.volume.__setitem__(name, {"report_type": rtype, "field": field, "cell_zones": zones}),
        lambda: (rd.volume.create(name), rd.volume[name].set_state({"report_type": rtype, "field": field, "cell_zones": zones})),
    ])


def surf_report(name, rtype, field, surfs):
    try_each("report " + name, [
        lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs}),
        lambda: (rd.surface.create(name), rd.surface[name].set_state({"report_type": rtype, "field": field, "surface_names": surfs})),
    ])


vol_report("die-tmax", "volume-max", "temperature", ["die"])
vol_report("die-tavg", "volume-average", "temperature", ["die"])
surf_report("outlet-t", "surface-massavg", "temperature", ["outlet"])
surf_report("inlet-p", "surface-areaavg", "pressure", ["inlet"])
surf_report("outlet-p", "surface-areaavg", "pressure", ["outlet"])
surf_report("inlet-mdot", "surface-massflowrate", "", ["inlet"])
surf_report("outlet-mdot", "surface-massflowrate", "", ["outlet"])
surf_report("tim1-top-t", "surface-areaavg", "temperature", ["wall-tim1-ihs"])


def flux_report(name, zones):
    if name not in rd.flux.keys():
        step("create flux report " + name, lambda: rd.flux.__setitem__(name, {"report_type": "flux-heattransfer"}))
    obj = rd.flux[name]
    if name == "q-inlet":
        step("flux report child names", lambda: getattr(obj, "child_names", "n/a"))
        step("flux report state", lambda: obj.get_state())
        for key in ("zone_names", "boundaries", "zones", "zone_list"):
            if hasattr(obj, key):
                try:
                    print("  allowed for", key, ":", getattr(obj, key).allowed_values()[:12])
                except Exception as e:
                    print("  allowed for", key, ": ERR", e)
    if name == "q-inlet":
        step("flux report_type allowed", lambda: obj.report_type.allowed_values())
    try_each("set type+zones on " + name, [
        lambda: obj.set_state({"report_type": "flux-heattransfer", "boundaries": zones}),
        lambda: (setattr(obj, "report_type", "flux-heattransfer"), setattr(obj, "boundaries", zones)),
        lambda: obj.set_state({"boundaries": zones}),
    ])
    if name == "q-inlet":
        step("flux report final state", lambda: obj.get_state())


wall_names = list(bc.wall.keys())
ext_walls = [w for w in wall_names if w.startswith("wall-ext-")]
flux_report("q-inlet", ["inlet"])
flux_report("q-outlet", ["outlet"])
flux_report("q-ext", ext_walls)
flux_report("q-sym", [z for z in bc.symmetry.keys()] if hasattr(bc, "symmetry") else ["symmetry"])
flux_report("q-fluid-plate", ["wall-fluid-plate"])
flux_report("q-fluid-plate-shadow", ["wall-fluid-plate-shadow"])
surf_report("h-outlet", "surface-flowrate", "enthalpy", ["outlet"])
surf_report("h-inlet", "surface-flowrate", "enthalpy", ["inlet"])
EXTRA = ["tim1-top-t", "q-inlet", "q-outlet", "q-ext", "q-sym", "q-fluid-plate", "q-fluid-plate-shadow", "h-outlet", "h-inlet"]
MON = ["die-tmax", "die-tavg", "outlet-t", "inlet-p", "outlet-p", "inlet-mdot", "outlet-mdot"]
MONFILE = "results/%s.mon.out" % TAG
try_each("monitor file", [
    lambda: solver.solution.monitor.report_files.__setitem__("mon", {"report_defs": MON, "file_name": MONFILE, "frequency": 1, "print": True}),
    lambda: solver.solution.monitor.report_files.__setitem__("mon", {"report_defs": MON, "file_name": MONFILE, "frequency": 1}),
    lambda: (solver.solution.monitor.report_files.create("mon"),
             solver.solution.monitor.report_files["mon"].set_state({"report_defs": MON, "file_name": MONFILE, "frequency": 1})),
])
step("monitor state", lambda: solver.solution.monitor.report_files["mon"].get_state())

# ---------------------------------------------------------------- solver settings
step("methods", lambda: solver.solution.methods.p_v_coupling.set_state({"flow_scheme": "Coupled"}))
step("pseudo time", lambda: solver.solution.methods.pseudo_time_method.formulation.set_state({"coupled_solver": "global-time-step"}))
# residual-based stopping OFF: the iteration count and the monitor-flatness QA govern
res = solver.solution.monitor.residual
step("residual equations", lambda: list(res.equations.keys()) if hasattr(res, "equations") else getattr(res, "child_names", "n/a"))


def residual_check_off():
    for eq in res.equations.keys():
        res.equations[eq].check_convergence = False
    return {eq: res.equations[eq].get_state() for eq in res.equations.keys()}


try_each("residual convergence check off", [
    lambda: residual_check_off(),
    lambda: res.options.set_state({"criterion_type": "none"}),
    lambda: solver.tui.solve.monitors.residual.check_convergence("no", "no", "no", "no", "no"),
])
step("residual state", lambda: res.get_state())
step("init hybrid", lambda: solver.solution.initialization.hybrid_initialize(), fatal=True)
step("reporting interval", lambda: setattr(solver.solution.run_calculation, "reporting_interval", 25))

# ---------------------------------------------------------------- solve
t1 = time.time()
step("iterate %d" % ITERS, lambda: solver.solution.run_calculation.iterate(iter_count=ITERS), fatal=True)
t_solve = time.time() - t1

# ---------------------------------------------------------------- results
vals = {}
for name in MON + EXTRA:
    r = step("compute " + name, lambda: rd.compute(report_defs=[name]))
    try:
        # compute() returns [{'name': [value]}] or {'name': value}; handle both
        if isinstance(r, list):
            r = r[0]
        v = r[name]
        vals[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        traceback.print_exc()

# derived quantities (full-plate basis)
try:
    rho_in = const_at(1, TIN) if COOLANT == "pg25" else 998.2
    mu_in = const_at(4, TIN) if COOLANT == "pg25" else 1.003e-3
    cp_in = const_at(2, TIN) if COOLANT == "pg25" else 4182.0
    n_ch = meta["n_channels_full"]
    v_ch = Q / (n_ch * meta["channel_area_m2"])
    Re = rho_in * v_ch * meta["hydraulic_diameter_m"] / mu_in
    dP = vals.get("inlet-p", float("nan")) - vals.get("outlet-p", 0.0)
    tmax = vals.get("die-tmax", float("nan"))
    derived = dict(
        Re_channel=Re, v_channel_m_s=v_ch,
        dP_Pa=dP, pumping_power_W=Q * dP,
        R_th_jmax_in_K_W=(tmax - TIN) / P_DIE,
        R_th_javg_in_K_W=(vals.get("die-tavg", float("nan")) - TIN) / P_DIE,
        coolant_dT_K=vals.get("outlet-t", float("nan")) - TIN,
        energy_balance_W=(vals.get("outlet-t", float("nan")) - TIN) * cp_in * (-2 * vals.get("outlet-mdot", float("nan"))),
        q_boundaries_full_W=2 * sum(vals.get(k, 0.0) for k in ("q-inlet", "q-outlet", "q-ext", "q-sym")),
        q_fluid_plate_full_W=2 * vals.get("q-fluid-plate", float("nan")),
        enthalpy_flow_full_W=2 * (vals.get("h-outlet", float("nan")) + vals.get("h-inlet", 0.0)),
        mass_imbalance_kg_s=vals.get("inlet-mdot", float("nan")) + vals.get("outlet-mdot", float("nan")),
    )
except Exception:
    traceback.print_exc()
    derived = {}

summary = dict(tag=TAG, mesh=MESH, level=meta["level"], cells=meta["cells"],
               channel_width_mm=meta["channel_width_mm"], coolant=COOLANT, fluid_props=props_used,
               flow_lpm=FLOW_LPM, v_inlet_m_s=V_IN, T_in_K=TIN, die_power_W=P_DIE,
               iterations=ITERS, monitors=vals, derived=derived,
               solve_seconds=round(t_solve, 1), total_seconds=round(time.time() - t0, 1),
               monitor_file=MONFILE)
with open("results/%s.json" % TAG, "w") as fh:
    json.dump(summary, fh, indent=2)
print("\n#### SUMMARY")
print(json.dumps(summary, indent=2))

if SAVE:
    step("write case+data", lambda: solver.file.write(file_type="case-data", file_name="cases/%s.cas.h5" % TAG))
print("\n#### DONE %s" % TAG)
solver.exit()
