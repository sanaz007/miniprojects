# Fluent 2024 R1 Python journal -- Project 6: 2.5D GPU + HBM package, one case end to end.
#
#   fluent 3ddp -g -t16 -mpi=openmpi -i cases/pk_case.py
#
# Inputs from environment variables (set them before launching Fluent):
#   PK_MESH      mesh file (its .json sidecar is read too; "cool" air|liquid comes from there)
#   PK_VEL       air: approach velocity m/s                                             default 5
#   PK_TAMB      air: inlet temperature degC; liquid: coolant temperature degC          default 25 / 30
#   PK_HCP       liquid: convection coefficient on the cold-plate top, W/m2-K           default 25000
#   PK_PGPU      total GPU power W (4 dies)                                             default 720
#   PK_PHBM      total HBM power W (8 stacks) at base multiplier 1                      default 312
#   PK_BASEFRAC  fraction of a stack's power in the base (buffer) die                   default 0.3
#   PK_BASEMULT  base-die power multiplier (core-die power held constant)               default 1
#   PK_BOND      tcb | hcb | hcbx -> through-stack conductivity of the HBM core stack   default tcb
#   PK_KZ_TCB / PK_KZ_HCB / PK_KZ_HCBX   core-stack kz W/m-K                            default 6.5 / 7.5 / 9.3
#                (6.5 reproduces the paper's absolute R_HBM,in ~19 K / 312 W; hcb = R_in -13 % as measured;
#                 hcbx = stack resistance -30 %, the paper's stated 20-35 % HCB joint improvement)
#   PK_KXY_HBM   core-stack in-plane k                                                  default 100
#   PK_KTIM      TIM conductivity (die to cooler)                                       default 5
#   PK_KC4 / PK_KUB  C4 + underfill layer, microbump + underfill layer k                default 2 / 8
#   PK_KBASE     air: heatsink base conductivity (vapor chamber 2000, aluminium 201)      default 2000
#   PK_TURB      laminar | sst | rke (air)                                              default sst
#   PK_ITERS     iterations                                                             default 500
#   PK_TAG       output tag                                                             default auto
#   PK_SAVE      1 to write case+data                                                   default 0
#   PK_PROBE     1 to dump API child names / allowed values                             default 0
#
# Outputs: results/<tag>.json (summary: inputs, report values at 70 % and 100 % of the iterations,
# TUI heat-flux tables, derived numbers).
import json
import math
import os
import sys
import time
import traceback

t0 = time.time()
MESH = os.environ.get("PK_MESH", "mesh/pk_liquid_coarse.msh")
meta = json.load(open(MESH + ".json"))
COOL = meta["cool"]
AIRM = COOL == "air"
VEL = float(os.environ.get("PK_VEL", "5"))
TAMB_C = float(os.environ.get("PK_TAMB", "25" if AIRM else "30"))
HCP = float(os.environ.get("PK_HCP", "25000"))
PGPU = float(os.environ.get("PK_PGPU", "720"))
PHBM = float(os.environ.get("PK_PHBM", "312"))
BASEFRAC = float(os.environ.get("PK_BASEFRAC", "0.3"))
BASEMULT = float(os.environ.get("PK_BASEMULT", "1"))
BOND = os.environ.get("PK_BOND", "tcb")
KZ = {"tcb": float(os.environ.get("PK_KZ_TCB", "6.5")), "hcb": float(os.environ.get("PK_KZ_HCB", "7.5")),
      "hcbx": float(os.environ.get("PK_KZ_HCBX", "9.3"))}[BOND]      # tcb/hcb: paper R_HBM,in -13 %; hcbx: stack R -30 %
KXY_HBM = float(os.environ.get("PK_KXY_HBM", "100"))
K_TIM = float(os.environ.get("PK_KTIM", "8"))
K_C4 = float(os.environ.get("PK_KC4", "2"))
K_UB = float(os.environ.get("PK_KUB", "8"))
K_BASE = float(os.environ.get("PK_KBASE", "2000"))        # heatsink base: 2000 = vapor-chamber effective, 201 = aluminium
TURB = os.environ.get("PK_TURB", "sst")
ITERS = int(os.environ.get("PK_ITERS", "500"))
SAVE = os.environ.get("PK_SAVE", "0") == "1"
PROBE = os.environ.get("PK_PROBE", "0") == "1"
TAG = os.environ.get("PK_TAG") or "p6_%s_%s_%s_g%g_h%g_m%g" % (COOL, meta["level"], BOND, PGPU, PHBM, BASEMULT)
TAMB = TAMB_C + 273.15
P_OP = 101325.0
RHO_AMB = P_OP / (287.05 * TAMB)
print("CASE %s mesh=%s cool=%s vel=%g Tamb=%g K Pgpu=%g Phbm=%g basefrac=%g basemult=%g bond=%s kz=%g iters=%d" %
      (TAG, MESH, COOL, VEL, TAMB, PGPU, PHBM, BASEFRAC, BASEMULT, BOND, KZ, ITERS))

for stale in ("results/%s.hflux.txt" % TAG,):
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
        return None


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


# ---------------------------------------------------------------- batch behaviour, mesh
step("batch options", lambda: solver.file.batch_options.set_state(
    {"confirm_overwrite": False, "exit_on_error": True, "hide_answer": True}))
step("read mesh", lambda: solver.file.read(file_type="mesh", file_name=MESH), fatal=True)
step("mesh check", lambda: solver.mesh.check())

# ---------------------------------------------------------------- models
step("energy on", lambda: setattr(solver.setup.models.energy, "enabled", True))
if AIRM:
    vis = solver.setup.models.viscous
    probe("viscous", vis, ("model",))
    if TURB == "laminar":
        step("laminar", lambda: setattr(vis, "model", "laminar"))
    elif TURB == "rke":
        try_each("k-epsilon realizable + enhanced wall", [
            lambda: (setattr(vis, "model", "k-epsilon"), setattr(vis, "k_epsilon_model", "realizable"),
                     setattr(vis, "near_wall_treatment", "enhanced-wall-treatment")),
            lambda: vis.set_state({"model": "k-epsilon", "k_epsilon_model": "realizable"}),
        ])
    else:
        try_each("k-omega SST", [
            lambda: (setattr(vis, "model", "k-omega"), setattr(vis, "k_omega_model", "sst")),
            lambda: vis.set_state({"model": "k-omega", "k_omega_model": "sst"}),
        ])

# ---------------------------------------------------------------- materials
mat = solver.setup.materials
step("copy copper", lambda: mat.database.copy_by_name(type="solid", name="copper"))
step("copy aluminum", lambda: mat.database.copy_by_name(type="solid", name="aluminum"))


def new_solid(name, rho, cp, k, formula):
    st = {"chemical_formula": formula,
          "density": {"option": "constant", "value": rho},
          "specific_heat": {"option": "constant", "value": cp},
          "thermal_conductivity": {"option": "constant", "value": k}}
    try_each("solid material " + name, [
        lambda: (mat.solid.create(name), mat.solid[name].set_state(st)),
        lambda: (mat.solid.make_a_copy(from_="copper", to=name), mat.solid[name].set_state(st)),
    ])


new_solid("silicon", 2330.0, 712.0, 130.0, "si")
new_solid("tim", 2500.0, 1000.0, K_TIM, "tim")
new_solid("c4layer", 2000.0, 1000.0, K_C4, "c4")
new_solid("ublayer", 2000.0, 1000.0, K_UB, "ub")
new_solid("al6063", 2700.0, 900.0, 201.0, "al6063")
new_solid("hsbase", 4000.0, 600.0, K_BASE, "vc")
new_solid("hbmstack", 2330.0, 712.0, KXY_HBM, "hbm")       # orthotropic below
new_solid("substrate", 1900.0, 1000.0, 25.0, "sub")

CU_K, FR4_K = 385.0, 0.3
PCB_LAYERS = [(0.035, 0.60), (0.035, 0.90), (0.035, 0.90), (0.035, 0.60)] * 2     # 8 Cu layers in 1.6 mm (OAM-class board)
T_PCB = 1.6
t_cu = sum(t for t, f in PCB_LAYERS)
k_layers = [f * CU_K + (1 - f) * FR4_K for t, f in PCB_LAYERS]
k_pcb_xy = (sum(t * k for (t, f), k in zip(PCB_LAYERS, k_layers)) + (T_PCB - t_cu) * FR4_K) / T_PCB
k_pcb_z = T_PCB / (sum(t / k for (t, f), k in zip(PCB_LAYERS, k_layers)) + (T_PCB - t_cu) / FR4_K)
print("PCB effective conductivity: k_xy = %.2f  k_z = %.3f W/m-K" % (k_pcb_xy, k_pcb_z))
new_solid("pcb", 1900.0, 1200.0, k_pcb_xy, "pcb")


def set_orthotropic(name, kxy, kz):
    tc = mat.solid[name].thermal_conductivity
    ok = try_each("orthotropic %s kxy=%g kz=%g" % (name, kxy, kz), [
        lambda: tc.set_state({"option": "orthotropic", "orthotropic": {
            "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
            "conductivity_0": {"option": "constant", "value": kxy},
            "conductivity_1": {"option": "constant", "value": kxy},
            "conductivity_2": {"option": "constant", "value": kz}}}),
        lambda: tc.set_state({"option": "orthotropic", "orthotropic": {
            "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
            "conductivity_0": kxy, "conductivity_1": kxy, "conductivity_2": kz}}),
        lambda: tc.set_state({"option": "anisotropic", "anisotropic": {
            "matrix": [[kxy, 0, 0], [0, kxy, 0], [0, 0, kz]]}}),
        lambda: solver.tui.define.materials.change_create(name, name, "no", "no", "yes", "orthotropic",
                                                          1, 0, 0, 0, 1, 0, kxy, kxy, kz, "no", "no", "no", "no"),
    ])
    step("thermal_conductivity(%s) final" % name, lambda: tc.get_state())
    return ok


ortho = {"substrate": set_orthotropic("substrate", 25.0, 0.5), "pcb": set_orthotropic("pcb", k_pcb_xy, k_pcb_z),
         "hbmstack": set_orthotropic("hbmstack", KXY_HBM, KZ)}
if not ortho["hbmstack"]:
    print("FATAL: HBM stack orthotropic conductivity not set")
    solver.exit()
    sys.exit(1)

if AIRM:
    air = mat.fluid["air"]
    AIRP = [(273.15, 1.716e-5, 0.0243), (323.15, 1.962e-5, 0.0280), (373.15, 2.190e-5, 0.0314), (473.15, 2.590e-5, 0.0386)]
    try_each("air density incompressible-ideal-gas", [
        lambda: air.density.set_state({"option": "incompressible-ideal-gas"}),
        lambda: air.set_state({"density": {"option": "incompressible-ideal-gas"}}),
    ])
    try_each("air viscosity pwl", [lambda: air.viscosity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, m] for T, m, k in AIRP]})])
    try_each("air conductivity pwl", [lambda: air.thermal_conductivity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, k] for T, m, k in AIRP]})])

# ---------------------------------------------------------------- cell zones
cz = solver.setup.cell_zone_conditions
SOLIDS = list(cz.solid.keys())
print("solid zones:", SOLIDS)
GPUZ = [z for z in meta["gpu_zones"] if z in SOLIDS]
HBMBZ = [z for z in meta["hbmb_zones"] if z in SOLIDS]
HBMCZ = [z for z in meta["hbmc_zones"] if z in SOLIDS]
ZMAT = {"pcb": "pcb", "sub": "substrate", "stiff": "copper", "c4": "c4layer", "int": "silicon", "ubump": "ublayer",
        "tim": "tim", "lid": "copper", "tim2": "tim", "hs": "al6063", "hsb": "hsbase", "cp": "copper"}
for z in GPUZ + HBMBZ:
    ZMAT[z] = "silicon"
for z in HBMCZ:
    ZMAT[z] = "hbmstack"
for z, m in ZMAT.items():
    if z in SOLIDS:
        step("material %s -> %s" % (z, m), lambda z=z, m=m: setattr(cz.solid[z], "material", m))
if AIRM:
    step("air zone material", lambda: setattr(cz.fluid["air"], "material", "air"))

# powers: a zone's "full" volume = the zone and its mirror image, so gpu_a holds 2 of the 4 dies and
# hbmb_u1 holds 2 of the 8 stacks. P_zone is likewise the full-model power of that zone.
V = meta["volumes_full_m3"]
P_STACK = PHBM / meta["n_hbm_full"]
P_BASE = BASEFRAC * P_STACK * BASEMULT
P_CORE = (1.0 - BASEFRAC) * P_STACK
P_GPU_ZONE = PGPU / len(GPUZ)
P_TOTAL = PGPU + meta["n_hbm_full"] * (P_BASE + P_CORE)
SOURCES = {}
for z in GPUZ:
    SOURCES[z] = P_GPU_ZONE / V[z]
for z in HBMBZ:
    SOURCES[z] = (meta["n_hbm_full"] / len(HBMBZ)) * P_BASE / V[z]
for z in HBMCZ:
    SOURCES[z] = (meta["n_hbm_full"] / len(HBMCZ)) * P_CORE / V[z]
print("sources W/m3:", SOURCES, " P_total =", P_TOTAL)
src_ok = True
for z, q in SOURCES.items():
    st_ = cz.solid[z].source_terms
    E = [{"option": "value", "value": q}]
    src_ok = try_each("%s volumetric source %.4g W/m3" % (z, q), [
        lambda st_=st_, E=E: st_.set_state({"sources": True, "source_terms": {"energy": E}}),
    ]) and src_ok
if not src_ok:
    print("FATAL: could not set a heat source")
    solver.exit()
    sys.exit(1)

# ---------------------------------------------------------------- boundary conditions
bc = solver.setup.boundary_conditions
wall_names = list(bc.wall.keys())
print("walls:", wall_names)
if AIRM:
    OPENINGS = list(bc.pressure_outlet.keys())
    for z in OPENINGS:
        try_each("outlet %s backflow T" % z, [
            lambda z=z: bc.pressure_outlet[z].thermal.t0.set_state({"option": "value", "value": TAMB}),
            lambda z=z: bc.pressure_outlet[z].thermal.backflow_total_temperature.set_state({"option": "value", "value": TAMB}),
        ])
    inlet = bc.velocity_inlet["inlet"]
    step("inlet velocity", lambda: inlet.momentum.velocity.set_state({"option": "value", "value": VEL}))
    try_each("inlet temperature", [
        lambda: inlet.thermal.t.set_state({"option": "value", "value": TAMB}),
        lambda: inlet.thermal.temperature.set_state({"option": "value", "value": TAMB}),
    ])
    if TURB != "laminar":
        try_each("inlet turbulence 1 % / ratio 2", [
            lambda: inlet.turbulence.set_state({"turbulent_specification": "Intensity and Viscosity Ratio",
                                                "turbulent_intensity": 0.01, "turbulent_viscosity_ratio": 2}),
            lambda: inlet.turbulence.set_state({"turbulent_intensity": 0.01, "turbulent_viscosity_ratio": 2}),
        ])
else:
    CPTOP = "wall-exttop-cp"
    w = bc.wall[CPTOP]
    probe("wall-exttop-cp thermal", w.thermal, ("thermal_bc",))
    ok = try_each("cold-plate top convection h=%g Tinf=%g" % (HCP, TAMB), [
        lambda: w.thermal.set_state({"thermal_bc": "Convection", "h": {"option": "value", "value": HCP}, "tinf": {"option": "value", "value": TAMB}}),
        lambda: w.thermal.set_state({"thermal_bc": "Convection", "h": HCP, "tinf": TAMB}),
        lambda: w.thermal.set_state({"thermal_condition": "Convection", "heat_transfer_coeff": {"option": "value", "value": HCP}, "free_stream_temp": {"option": "value", "value": TAMB}}),
        lambda: (setattr(w.thermal, "thermal_bc", "Convection"), w.thermal.h.set_state({"option": "value", "value": HCP}), w.thermal.tinf.set_state({"option": "value", "value": TAMB})),
    ])
    step("wall-exttop-cp thermal state", lambda: w.thermal.get_state())
    if not ok:
        print("FATAL: convection BC not set")
        solver.exit()
        sys.exit(1)

# ---------------------------------------------------------------- surfaces: die top-centre + mid points
surf = solver.results.surfaces
PTS = {}
for name, c in meta["die_centres_m"].items():
    for suffix, zv in (("top", c["ztop"] - 1e-5), ("mid", c["zmid"])):
        pn = "pt-%s-%s" % (name.replace("_", ""), suffix)
        PTS[pn] = (name, suffix)
        try_each("point surface %s" % pn, [
            lambda pn=pn, c=c, zv=zv: surf.point_surface.__setitem__(pn, {"point": [c["x"], c["y"], zv]}),
            lambda pn=pn, c=c, zv=zv: solver.tui.surface.point_surface(pn, c["x"], c["y"], zv),
        ])
if AIRM:
    x_up, x_dn = (meta["cooler_x_range_mm"][0] - 10) * 1e-3, (meta["cooler_x_range_mm"][1] + 10) * 1e-3
    for nm, xv in (("px-up", x_up), ("px-dn", x_dn)):
        try_each("plane surface %s x=%g" % (nm, xv), [
            lambda nm=nm, xv=xv: surf.plane_surface.__setitem__(nm, {"method": "yz-plane", "x": xv}),
            lambda nm=nm, xv=xv: solver.tui.surface.plane_surface(nm, "yz-plane", xv),
        ])

# ---------------------------------------------------------------- report definitions
rd = solver.solution.report_definitions


def vol_report(name, rtype, field, zones):
    try_each("report " + name, [lambda: rd.volume.__setitem__(name, {"report_type": rtype, "field": field, "cell_zones": zones})])


def surf_report(name, rtype, field, surfs):
    try_each("report " + name, [lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs})])


REPORTS = []
DIEZ = GPUZ + HBMBZ + HBMCZ
for z in DIEZ:
    vol_report(z + "-tmax", "volume-max", "temperature", [z]); REPORTS.append(z + "-tmax")
    vol_report(z + "-tavg", "volume-average", "temperature", [z]); REPORTS.append(z + "-tavg")
# die-top faces (coupled walls to the TIM) = thermocouple location, area-averaged
for z in GPUZ + HBMCZ:
    wn = "wall-%s-tim" % z
    if wn in wall_names:
        surf_report(z + "-top", "surface-areaavg", "temperature", [wn]); REPORTS.append(z + "-top")
for pn in PTS:
    surf_report(pn, "surface-vertexavg", "temperature", [pn]); REPORTS.append(pn)
surf_report("int-tmax", "surface-facetmax", "temperature", ["wall-c4-int"]); REPORTS.append("int-tmax")
if AIRM:
    surf_report("hswet-t", "surface-areaavg", "temperature", [w for w in ("wall-air-hs", "wall-air-hsb") if w in wall_names])
    surf_report("hsbot-t", "surface-areaavg", "temperature", ["wall-tim-hsb" if "wall-tim-hsb" in wall_names else "wall-tim-hs"])
    surf_report("pup-p", "surface-areaavg", "pressure", ["px-up"])
    surf_report("pdn-p", "surface-areaavg", "pressure", ["px-dn"])
    surf_report("outlet-t", "surface-massavg", "temperature", ["outlet"])
    surf_report("inlet-mdot", "surface-massflowrate", "", ["inlet"])
    surf_report("outlet-mdot", "surface-massflowrate", "", ["outlet"])
    surf_report("h-outlet", "surface-flowrate", "enthalpy", ["outlet"])
    surf_report("h-inlet", "surface-flowrate", "enthalpy", ["inlet"])
    REPORTS += ["hswet-t", "hsbot-t", "pup-p", "pdn-p", "outlet-t", "inlet-mdot", "outlet-mdot", "h-outlet", "h-inlet"]
else:
    surf_report("cptop-t", "surface-areaavg", "temperature", ["wall-exttop-cp"])
    surf_report("cpbot-t", "surface-areaavg", "temperature", ["wall-tim-cp"])
    REPORTS += ["cptop-t", "cpbot-t"]

# ---------------------------------------------------------------- solver settings
if AIRM:
    step("methods coupled", lambda: solver.solution.methods.p_v_coupling.set_state({"flow_scheme": "Coupled"}))
    step("pseudo time", lambda: solver.solution.methods.pseudo_time_method.formulation.set_state({"coupled_solver": "global-time-step"}))
res = solver.solution.monitor.residual


def residual_check_off():
    for eq in res.equations.keys():
        res.equations[eq].check_convergence = False
    return list(res.equations.keys())


try_each("residual convergence check off", [
    lambda: residual_check_off(),
    lambda: res.options.set_state({"criterion_type": "none"}),
])
try_each("initialise", [
    lambda: solver.solution.initialization.hybrid_initialize(),
    lambda: (solver.solution.initialization.set_state({"defaults": {"temperature": TAMB}}), solver.solution.initialization.standard_initialize()),
    lambda: solver.solution.initialization.standard_initialize(),
])
step("reporting interval", lambda: setattr(solver.solution.run_calculation, "reporting_interval", 25))


def compute_all():
    out = {}
    for name in REPORTS:
        try:
            r = rd.compute(report_defs=[name])
            if isinstance(r, list):
                r = r[0]
            v = r[name]
            out[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
        except Exception as e:
            print("compute %s failed: %s" % (name, str(e).splitlines()[0][:120]))
    return out


# ---------------------------------------------------------------- solve: 70 % then the rest (drift QA)
t1 = time.time()
n1 = int(0.7 * ITERS)
step("iterate %d" % n1, lambda: solver.solution.run_calculation.iterate(iter_count=n1), fatal=True)
vals_pre = step("report values at %d" % n1, compute_all)
step("iterate %d" % (ITERS - n1), lambda: solver.solution.run_calculation.iterate(iter_count=ITERS - n1), fatal=True)
t_solve = time.time() - t1
vals = step("report values at %d" % ITERS, compute_all)

# ---------------------------------------------------------------- fluxes (TUI table balances the sources exactly)
if AIRM:
    FLUX_ZONES = [w for w in wall_names if w.startswith("wall-air-") and not w.endswith("-shadow")] + ["outlet", "inlet"]
else:
    FLUX_ZONES = [w for w in wall_names if w.startswith("wall-ext")]
try_each("TUI fluxes heat-transfer -> file", [
    lambda: solver.tui.report.fluxes.heat_transfer("no", *(FLUX_ZONES + ["()", "yes", "results/%s.hflux.txt" % TAG])),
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
print("hflux (half model)", hflux)


def g(k, d=float("nan")):
    return vals.get(k, d)


drift = {k: abs(vals[k] - vals_pre.get(k, vals[k])) for k in vals}
hot_hbmb = max(HBMBZ, key=lambda z: g(z + "-tmax")) if HBMBZ else None
hot_gpu = max(GPUZ, key=lambda z: g(z + "-tmax")) if GPUZ else None
derived = dict(
    P_total_W=P_TOTAL, P_gpu_W=PGPU, P_hbm_W=meta["n_hbm_full"] * (P_BASE + P_CORE), P_base_per_stack_W=P_BASE, P_core_per_stack_W=P_CORE,
    hot_hbm_stack=hot_hbmb, hot_gpu=hot_gpu,
    T_hbm_j_max_K=g(hot_hbmb + "-tmax") if hot_hbmb else None,
    T_gpu_j_max_K=g(hot_gpu + "-tmax") if hot_gpu else None,
    q_walls_full_W=2 * sum(v for k, v in hflux.items() if k.startswith("wall")),
    q_openings_full_W=2 * sum(v for k, v in hflux.items() if k in ("inlet", "outlet")),
    hflux_half_W=hflux, max_drift_K=max((drift[k] for k in drift if "-t" in k or k.startswith("pt-")), default=None),
    rho_amb=RHO_AMB,
)
if AIRM:
    derived["dP_hs_section_Pa"] = g("pup-p") - g("pdn-p")
    derived["enthalpy_flow_full_W"] = 2 * (g("h-outlet") + g("h-inlet", 0.0))
    derived["mass_imbalance_kg_s"] = g("inlet-mdot", 0.0) + g("outlet-mdot", 0.0)
    derived["Re_gap"] = RHO_AMB * VEL * meta["gap_hydraulic_diameter_m"] / 1.85e-5
summary = dict(tag=TAG, mesh=MESH, level=meta["level"], cells=meta["cells"], cool=COOL, lid=meta["lid"], bond=BOND, kz_hbm=KZ, kxy_hbm=KXY_HBM, k_base=K_BASE,
               k_tim=K_TIM, k_c4=K_C4, k_ub=K_UB, vel_m_s=(VEL if AIRM else 0.0), h_cp=(0.0 if AIRM else HCP), T_amb_K=TAMB,
               P_gpu_W=PGPU, P_hbm_nominal_W=PHBM, base_frac=BASEFRAC, base_mult=BASEMULT, turb=(TURB if AIRM else "none"),
               pcb_k_xy=k_pcb_xy, pcb_k_z=k_pcb_z, orthotropic_ok=ortho, iterations=ITERS,
               monitors=vals, monitors_pre=vals_pre, drift=drift, derived=derived,
               solve_seconds=round(t_solve, 1), total_seconds=round(time.time() - t0, 1))
with open("results/%s.json" % TAG, "w") as fh:
    json.dump(summary, fh, indent=2)
print("\n#### SUMMARY")
print(json.dumps(summary, indent=2))
if SAVE:
    step("write case+data", lambda: solver.file.write(file_type="case-data", file_name="cases/%s.cas.h5" % TAG))
print("\n#### DONE %s" % TAG)
solver.exit()
