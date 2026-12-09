# Fluent 2024 R1 Python journal -- Project 2 heatsink on FCBGA package, one case end to end.
#
#   fluent 3ddp -g -t16 -mpi=openmpi -i cases/hs_case.py
#
# Inputs from environment variables (set them before launching Fluent):
#   HS_MESH    mesh file, e.g. mesh/hs_p3_medium_forced.msh (its .json sidecar is read too)
#   HS_VEL     approach velocity m/s (forced meshes); ignored for natural meshes     default 2
#   HS_TAMB    ambient / inlet temperature degC                                      default 25
#   HS_POWER   die power W                                                           default 65
#   HS_TURB    laminar | sst | rke                                                   default sst
#   HS_RAD     none | do | s2s   (radiation model)                                   default none
#   HS_KTIM2   TIM2 conductivity W/m-K                                               default 3
#   HS_KTIM1   TIM1 conductivity W/m-K                                               default 3
#   HS_EMIS_HS heatsink surface emissivity (anodised 0.8, bare 0.1)                  default 0.8
#   HS_ITERS   iterations                                                            default 600
#   HS_TAG     output tag                                                            default auto
#   HS_SAVE    1 to write case+data                                                  default 0
#   HS_PROBE   1 to dump API child names / allowed values (diagnostics)             default 0
#
# Outputs: results/<tag>.mon.out (monitor history), results/<tag>.json (summary).
import json
import math
import os
import sys
import time
import traceback

t0 = time.time()
MESH = os.environ.get("HS_MESH", "mesh/hs_p3_coarse_forced.msh")
VEL = float(os.environ.get("HS_VEL", "2"))
TAMB_C = float(os.environ.get("HS_TAMB", "25"))
POWER = float(os.environ.get("HS_POWER", "65"))
TURB = os.environ.get("HS_TURB", "sst")
RAD = os.environ.get("HS_RAD", "none")
K_TIM2 = float(os.environ.get("HS_KTIM2", "3"))
K_TIM1 = float(os.environ.get("HS_KTIM1", "3"))
RC_TIM1 = float(os.environ.get("HS_RC_TIM1", "0"))       # contact resistance on each TIM1 face, m2-K/W
HOTSPOT = os.environ.get("HS_HOTSPOT", "0") == "1"
EMIS_HS = float(os.environ.get("HS_EMIS_HS", "0.8"))
ITERS = int(os.environ.get("HS_ITERS", "600"))
SAVE = os.environ.get("HS_SAVE", "0") == "1"
PROBE = os.environ.get("HS_PROBE", "0") == "1"
meta = json.load(open(MESH + ".json"))
NATURAL = meta["bc"] == "natural"
TAG = os.environ.get("HS_TAG") or "p5_%s_k%g_t%g_rc%g%s_%s" % (
    meta["level"], K_TIM1, meta.get("tim1_t_mm", 0.1), RC_TIM1 * 1e6, "_hot" if HOTSPOT else "", (meta.get("mask") or "none").replace(":", "-"))
TAMB = TAMB_C + 273.15
SRC = POWER / meta["die_volume_full_m3"]
P_OP = 101325.0
RHO_AMB = P_OP / (287.05 * TAMB)
print("CASE %s mesh=%s natural=%s vel=%g Tamb=%g K power=%g W turb=%s rad=%s kTIM2=%g iters=%d" %
      (TAG, MESH, NATURAL, VEL, TAMB, POWER, TURB, RAD, K_TIM2, ITERS))

for stale in ("results/%s.mon.out" % TAG, "results/%s.hflux.txt" % TAG, "results/%s.rflux.txt" % TAG):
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


def names(obj):
    return dict(children=getattr(obj, "child_names", None), commands=getattr(obj, "command_names", None))


def probe(label, obj, allowed=()):
    if not PROBE:
        return
    step("PROBE " + label + " names", lambda: names(obj))
    step("PROBE " + label + " state", lambda: obj.get_state())
    for a in allowed:
        step("PROBE %s.%s allowed" % (label, a), lambda: getattr(obj, a).allowed_values())


# ---------------------------------------------------------------- batch behaviour
step("batch options", lambda: solver.file.batch_options.set_state(
    {"confirm_overwrite": False, "exit_on_error": True, "hide_answer": True}))

# ---------------------------------------------------------------- mesh
step("read mesh", lambda: solver.file.read(file_type="mesh", file_name=MESH), fatal=True)
step("mesh check", lambda: solver.mesh.check())

# ---------------------------------------------------------------- models
step("energy on", lambda: setattr(solver.setup.models.energy, "enabled", True))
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
if TURB != "laminar" and PROBE:
    step("viscous state", lambda: vis.get_state())

# gravity + operating conditions (natural convection needs both; harmless for forced)
gen = solver.setup.general
probe("general", gen)
oc = gen.operating_conditions
probe("operating_conditions", oc)
if NATURAL:
    try_each("gravity on", [
        lambda: oc.gravity.set_state({"enable": True, "components": [0.0, 0.0, -9.81]}),
        lambda: gen.gravity.set_state({"enable": True, "components": [0.0, 0.0, -9.81]}),
        lambda: (setattr(oc.gravity, "enable", True), setattr(oc.gravity, "components", [0.0, 0.0, -9.81])),
        lambda: solver.tui.define.operating_conditions.gravity("yes", 0, 0, -9.81),
    ])
    try_each("operating density %.4f" % RHO_AMB, [
        lambda: oc.operating_density.set_state({"enable": True, "value": RHO_AMB}),
        lambda: oc.set_state({"operating_density": {"enable": True, "value": RHO_AMB}}),
        lambda: (setattr(oc, "operating_density_method", "user-input"), setattr(oc, "operating_density", RHO_AMB)),
        lambda: solver.tui.define.operating_conditions.operating_density("yes", RHO_AMB),
    ])
    step("operating conditions state", lambda: oc.get_state())

# radiation
rad = solver.setup.models.radiation
probe("radiation", rad, ("model",))
if RAD == "do":
    try_each("DO radiation", [
        lambda: rad.set_state({"model": "discrete-ordinates"}),
        lambda: setattr(rad, "model", "discrete-ordinates"),
        lambda: setattr(rad, "model", "do"),
    ])
    probe("discrete_ordinates", rad.discrete_ordinates)
    try_each("DO discretisation 3x3, pixels 2x2", [
        lambda: rad.discrete_ordinates.set_state({"n_theta_divisions": 3, "n_phi_divisions": 3, "n_theta_pixels": 2, "n_phi_pixels": 2}),
    ])
    step("radiation state", lambda: rad.get_state())
elif RAD == "s2s":
    try_each("S2S radiation", [
        lambda: rad.set_state({"model": "s2s"}),
        lambda: setattr(rad, "model", "s2s"),
    ])
    step("radiation state", lambda: rad.get_state())
    probe("s2s", getattr(rad, "s2s", rad))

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
new_solid("tim1", 2500.0, 1000.0, K_TIM1, "tim1")
new_solid("tim2", 2500.0, 1000.0, K_TIM2, "tim2")
new_solid("al6063", 2700.0, 900.0, 201.0, "al6063")
new_solid("air-still", 1.16, 1006.0, 0.0262, "air-s")
# orthotropic solids: created isotropic first (in-plane value), then switched to orthotropic below
new_solid("substrate", 1900.0, 1000.0, 25.0, "sub")

# PCB effective conductivity from the copper fraction per layer (shown in the report)
CU_K, FR4_K = 385.0, 0.3
PCB_LAYERS = [(0.035, 0.60), (0.035, 0.90), (0.035, 0.90), (0.035, 0.60)]      # (thickness mm, Cu fraction)
T_PCB = 1.6
t_cu = sum(t for t, f in PCB_LAYERS)
k_layers_inplane = [f * CU_K + (1 - f) * FR4_K for t, f in PCB_LAYERS]
k_pcb_xy = (sum(t * k for (t, f), k in zip(PCB_LAYERS, k_layers_inplane)) + (T_PCB - t_cu) * FR4_K) / T_PCB
k_pcb_z = T_PCB / (sum(t / k for (t, f), k in zip(PCB_LAYERS, k_layers_inplane)) + (T_PCB - t_cu) / FR4_K)
print("PCB effective conductivity: k_xy = %.2f  k_z = %.3f W/m-K" % (k_pcb_xy, k_pcb_z))
new_solid("pcb", 1900.0, 1200.0, k_pcb_xy, "pcb")


def set_orthotropic(name, kxy, kz):
    tc = mat.solid[name].thermal_conductivity
    probe("thermal_conductivity(%s)" % name, tc, ("option",))
    ok = try_each("orthotropic %s kxy=%g kz=%g" % (name, kxy, kz), [
        lambda: tc.set_state({"option": "orthotropic", "orthotropic": {
            "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
            "conductivity_0": {"option": "constant", "value": kxy},
            "conductivity_1": {"option": "constant", "value": kxy},
            "conductivity_2": {"option": "constant", "value": kz}}}),
        lambda: tc.set_state({"option": "orthotropic", "orthotropic": {
            "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
            "conductivity_0": kxy, "conductivity_1": kxy, "conductivity_2": kz}}),
        lambda: tc.set_state({"option": "orthotropic", "orthotropic_conductivity": {
            "direction_0": [1.0, 0.0, 0.0], "direction_1": [0.0, 1.0, 0.0],
            "conductivity_0": kxy, "conductivity_1": kxy, "conductivity_2": kz}}),
        lambda: tc.set_state({"option": "anisotropic", "anisotropic": {
            "matrix": [[kxy, 0, 0], [0, kxy, 0], [0, 0, kz]]}}),
        lambda: solver.tui.define.materials.change_create(name, name, "no", "no", "yes", "orthotropic",
                                                          1, 0, 0, 0, 1, 0, kxy, kxy, kz, "no", "no", "no", "no"),
    ])
    step("thermal_conductivity(%s) final" % name, lambda: tc.get_state())
    return ok


ortho = {"substrate": set_orthotropic("substrate", 25.0, 0.5), "pcb": set_orthotropic("pcb", k_pcb_xy, k_pcb_z)}

# air: incompressible ideal gas, temperature-dependent k and mu
air = mat.fluid["air"]
AIR = [(273.15, 1.716e-5, 0.0243), (323.15, 1.962e-5, 0.0280), (373.15, 2.190e-5, 0.0314), (473.15, 2.590e-5, 0.0386)]
try_each("air density incompressible-ideal-gas", [
    lambda: air.density.set_state({"option": "incompressible-ideal-gas"}),
    lambda: air.set_state({"density": {"option": "incompressible-ideal-gas"}}),
])
try_each("air viscosity pwl", [lambda: air.viscosity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, m] for T, m, k in AIR]})])
try_each("air conductivity pwl", [lambda: air.thermal_conductivity.set_state({"option": "piecewise-linear", "piecewise_linear": [[T, k] for T, m, k in AIR]})])
step("air state", lambda: air.get_state())

# ---------------------------------------------------------------- cell zones
cz = solver.setup.cell_zone_conditions
ZMAT = {"pcb": "pcb", "sub": "substrate", "die": "silicon", "dieh": "silicon", "tim1": "tim1", "tvoid": "air-still", "lid": "copper",
        "cavity": "air-still", "tim2": "tim2", "gap": "air-still", "hs": "al6063"}
SOLIDS = list(cz.solid.keys())
for z, m in ZMAT.items():
    if z in SOLIDS:
        step("material %s -> %s" % (z, m), lambda z=z, m=m: setattr(cz.solid[z], "material", m))
step("air zone material", lambda: setattr(cz.fluid["air"], "material", "air"))
# uniform: q = P / V_die. hotspot: q_h = 2 q_b over hot_frac of the area at constant total power
V_die, V_hot = meta["die_volume_full_m3"], meta.get("dieh_volume_full_m3", 0.0)
if HOTSPOT and V_hot > 0:
    Q_B = POWER / (V_die + 2 * V_hot)
    SOURCES = {"die": Q_B, "dieh": 2 * Q_B}
else:
    SOURCES = {"die": POWER / (V_die + V_hot)}
    if V_hot > 0:
        SOURCES["dieh"] = SOURCES["die"]
src_ok = True
for z, q in SOURCES.items():
    st_ = cz.solid[z].source_terms
    E = [{"option": "value", "value": q}]
    src_ok = try_each("%s volumetric source %.4g W/m3" % (z, q), [
        lambda st_=st_, E=E: st_.set_state({"sources": True, "source_terms": {"energy": E}}),
    ]) and src_ok
if not src_ok:
    print("FATAL: could not set the die heat source")
    solver.exit()
    sys.exit(1)

# ---------------------------------------------------------------- boundary conditions
bc = solver.setup.boundary_conditions
OPENINGS = [z for z in bc.pressure_outlet.keys()]
step("pressure outlets", lambda: OPENINGS)
for z in OPENINGS:
    try_each("outlet %s backflow T" % z, [
        lambda z=z: bc.pressure_outlet[z].thermal.t0.set_state({"option": "value", "value": TAMB}),
        lambda z=z: bc.pressure_outlet[z].thermal.backflow_total_temperature.set_state({"option": "value", "value": TAMB}),
    ])
if not NATURAL:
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
    step("inlet state", lambda: inlet.get_state())
if PROBE:
    step("PROBE outlet state", lambda: bc.pressure_outlet[OPENINGS[0]].get_state())
    step("PROBE wall names", lambda: list(bc.wall.keys()))
    step("PROBE wall-air-hs thermal", lambda: names(bc.wall["wall-air-hs"].thermal))
    step("PROBE wall-air-hs thermal state", lambda: bc.wall["wall-air-hs"].thermal.get_state())
    step("PROBE wall-air-hs radiation", lambda: bc.wall["wall-air-hs"].radiation.get_state() if hasattr(bc.wall["wall-air-hs"], "radiation") else "no radiation child")

# TIM1 interface contact resistance (each face): a thin wall of thickness Rc*k_rc with k_rc = 1 W/m-K
# on the coupled walls (Fluent's 1-D wall-thickness resistance; the contact_resistance key had no effect)
if RC_TIM1 > 0:
    new_solid("rcmat", 1000.0, 1000.0, 1.0, "rc")
    for w in ("wall-die-tim1", "wall-dieh-tim1", "wall-tim1-lid", "wall-tim1-tvoid", "wall-die-tvoid", "wall-dieh-tvoid"):
        if w in bc.wall.keys():
            try_each("interface resistance %s = %.2e m2K/W (thin wall)" % (w, RC_TIM1), [
                lambda w=w: bc.wall[w].thermal.set_state({"material": "rcmat", "wall_thickness": {"option": "value", "value": RC_TIM1 * 1.0}}),
                lambda w=w: (setattr(bc.wall[w].thermal, "material", "rcmat"), bc.wall[w].thermal.wall_thickness.set_state({"option": "value", "value": RC_TIM1 * 1.0})),
            ])
    step("wall-die-tim1 thermal state", lambda: bc.wall["wall-die-tim1"].thermal.get_state())

# emissivities on the air-side walls (only matter with radiation on)
EMIS = {"wall-air-hs": EMIS_HS, "wall-air-pcb": 0.9, "wall-air-sub": 0.9, "wall-air-lid": 0.3, "wall-air-gap": 0.5}
if RAD != "none":
    for w, e in EMIS.items():
        if w in bc.wall.keys():
            try_each("emissivity %s = %g" % (w, e), [
                lambda w=w, e=e: bc.wall[w].thermal.internal_emissivity.set_state({"option": "value", "value": e}),
                lambda w=w, e=e: bc.wall[w].thermal.set_state({"internal_emissivity": {"option": "value", "value": e}}),
            ])
    step("wall-air-hs state after emissivity", lambda: bc.wall["wall-air-hs"].get_state())
    if RAD == "s2s":
        # without clustering every radiating face is a cluster (N^2 view factors: hours on 180k cells)
        FPC = int(os.environ.get("HS_S2S_FPC", "40"))
        try_each("S2S clustering %d faces per surface cluster" % FPC, [
            lambda: rad.s2s.clustering_settings.faces_per_cluster.set_state({"option": "manual", "global_faces_per_surface_cluster": FPC}),
            lambda: rad.s2s.clustering_settings.set_state({"faces_per_cluster": {"option": "manual", "global_faces_per_surface_cluster": FPC}}),
        ])
        VF = "results/%s.s2s.h5" % TAG
        try_each("S2S view factors", [
            lambda: rad.s2s.compute_clusters_and_vf_accelerated(file_name=VF),
            lambda: rad.s2s.compute_write_vf(file_name=VF),
            lambda: rad.s2s.compute_vf_accelerated(file_name=VF),
            lambda: rad.s2s.compute_write_vf(VF),
        ])
        step("s2s state after VF", lambda: rad.s2s.get_state())

# ---------------------------------------------------------------- surfaces for reports
surf = solver.results.surfaces
xc, yc, zc = meta["lid_top_centre_m"]
probe("surfaces", surf)
try_each("point surface tc (lid top centre)", [
    lambda: surf.point_surface.__setitem__("tc", {"point": [xc, 0.0002, zc - 1e-5]}),
    lambda: (surf.point_surface.create("tc"), surf.point_surface["tc"].set_state({"point": [xc, 0.0002, zc - 1e-5]})),
    lambda: surf.point_surface.__setitem__("tc", {"x": xc, "y": 0.0002, "z": zc - 1e-5}),
    lambda: solver.tui.surface.point_surface("tc", xc, 0.0002, zc - 1e-5),
])
try_each("point surface tj (die centre)", [
    lambda: surf.point_surface.__setitem__("tj", {"point": [xc, 0.0002, (meta["z_levels_mm"]["z2"] + meta["z_levels_mm"]["z3"]) / 2 * 1e-3]}),
    lambda: solver.tui.surface.point_surface("tj", xc, 0.0002, (meta["z_levels_mm"]["z2"] + meta["z_levels_mm"]["z3"]) / 2 * 1e-3),
])
x_up, x_dn = (meta["hs_x_range_mm"][0] - 10) * 1e-3, (meta["hs_x_range_mm"][1] + 10) * 1e-3
for nm, xv in (("px-up", x_up), ("px-dn", x_dn)):
    try_each("plane surface %s x=%g" % (nm, xv), [
        lambda nm=nm, xv=xv: surf.plane_surface.__setitem__(nm, {"method": "yz-plane", "x": xv}),
        lambda nm=nm, xv=xv: (surf.plane_surface.create(nm), surf.plane_surface[nm].set_state({"method": "yz-plane", "x": xv})),
        lambda nm=nm, xv=xv: solver.tui.surface.plane_surface(nm, "yz-plane", xv),
    ])
if PROBE:
    step("PROBE point_surface tc state", lambda: surf.point_surface["tc"].get_state())
    step("PROBE plane_surface px-up state", lambda: surf.plane_surface["px-up"].get_state())

# ---------------------------------------------------------------- reports / monitors
rd = solver.solution.report_definitions


def vol_report(name, rtype, field, zones):
    try_each("report " + name, [
        lambda: rd.volume.__setitem__(name, {"report_type": rtype, "field": field, "cell_zones": zones}),
    ])


def surf_report(name, rtype, field, surfs):
    try_each("report " + name, [
        lambda: rd.surface.__setitem__(name, {"report_type": rtype, "field": field, "surface_names": surfs}),
    ])


def flux_report(name, rtype, zones):
    try_each("flux report " + name, [
        lambda: rd.flux.__setitem__(name, {"report_type": rtype, "boundaries": zones}),
        lambda: rd.flux.__setitem__(name, {"report_type": rtype, "zone_names": zones}),
        lambda: (rd.flux.create(name), rd.flux[name].set_state({"report_type": rtype, "boundaries": zones})),
    ])
    if PROBE:
        step("PROBE flux %s state" % name, lambda: rd.flux[name].get_state())


DIEZ = [z for z in ("die", "dieh") if z in SOLIDS]
vol_report("die-tmax", "volume-max", "temperature", DIEZ)
vol_report("die-tavg", "volume-average", "temperature", DIEZ)
vol_report("hs-tmax", "volume-max", "temperature", ["hs"])
surf_report("tc-point", "surface-vertexavg", "temperature", ["tc"])
surf_report("tj-point", "surface-vertexavg", "temperature", ["tj"])
DIETOP = [w for w in ("wall-die-tim1", "wall-dieh-tim1", "wall-die-tvoid", "wall-dieh-tvoid") if w in bc.wall.keys()]
LIDBOT = [w for w in ("wall-tim1-lid", "wall-tvoid-lid") if w in bc.wall.keys()]
surf_report("dietop-t", "surface-areaavg", "temperature", DIETOP)
surf_report("lidbot-t", "surface-areaavg", "temperature", LIDBOT)
surf_report("lidtop-t", "surface-areaavg", "temperature", ["wall-lid-tim2"])
surf_report("hsbot-t", "surface-areaavg", "temperature", ["wall-tim2-hs"])
surf_report("hswet-t", "surface-areaavg", "temperature", ["wall-air-hs"])
surf_report("hswet-tmax", "surface-facetmax", "temperature", ["wall-air-hs"])
surf_report("pcbtop-tmax", "surface-facetmax", "temperature", ["wall-air-pcb"])
surf_report("pup-p", "surface-areaavg", "pressure", ["px-up"])
surf_report("pdn-p", "surface-areaavg", "pressure", ["px-dn"])
surf_report("outlet-t", "surface-massavg", "temperature", ["outlet"])
surf_report("inlet-mdot", "surface-massflowrate", "", ["inlet"])
surf_report("outlet-mdot", "surface-massflowrate", "", ["outlet"])
surf_report("h-outlet", "surface-flowrate", "enthalpy", ["outlet"])
surf_report("h-inlet", "surface-flowrate", "enthalpy", ["inlet"])
wall_names = list(bc.wall.keys())
AIR_WALLS = [w for w in wall_names if w.startswith("wall-air-") and not w.endswith("-shadow")]
AIR_WALLS_ALL = [w for w in wall_names if w.startswith("wall-air-")]
flux_report("q-air-all", "flux-heattransfer", AIR_WALLS)
flux_report("q-air-all-shadow", "flux-heattransfer", [w for w in AIR_WALLS_ALL if w.endswith("-shadow")])
flux_report("q-hs", "flux-heattransfer", ["wall-air-hs"])
flux_report("q-hs-shadow", "flux-heattransfer", ["wall-air-hs-shadow"] if "wall-air-hs-shadow" in wall_names else ["wall-air-hs"])
flux_report("q-pcb", "flux-heattransfer", [w for w in AIR_WALLS if w in ("wall-air-pcb", "wall-air-sub", "wall-air-lid", "wall-air-gap")])
flux_report("q-openings", "flux-heattransfer", OPENINGS + ([] if NATURAL else ["inlet"]))
if PROBE:
    step("PROBE flux report_type allowed", lambda: rd.flux["q-hs"].report_type.allowed_values())
RAD_REPORTS = []
if RAD != "none":
    for nm, zs in (("qrad-hs", ["wall-air-hs"]), ("qrad-air-all", AIR_WALLS)):
        for rtype in ("flux-radiation", "flux-radiation-heattransfer", "flux-rad-heattransfer"):
            ok = try_each("flux report %s as %s" % (nm, rtype), [lambda nm=nm, zs=zs, rtype=rtype: rd.flux.__setitem__(nm, {"report_type": rtype, "boundaries": zs})])
            if ok:
                RAD_REPORTS.append(nm)
                break
MON = ["die-tmax", "die-tavg", "tc-point", "lidtop-t", "hsbot-t", "hswet-t", "outlet-t", "pup-p", "pdn-p", "inlet-mdot", "outlet-mdot"]
EXTRA = ["hs-tmax", "tj-point", "dietop-t", "lidbot-t", "hswet-tmax", "pcbtop-tmax", "h-outlet", "h-inlet",
         "q-air-all", "q-air-all-shadow", "q-hs", "q-hs-shadow", "q-pcb", "q-openings"] + RAD_REPORTS
MONFILE = "results/%s.mon.out" % TAG
try_each("monitor file", [
    lambda: solver.solution.monitor.report_files.__setitem__("mon", {"report_defs": MON, "file_name": MONFILE, "frequency": 1, "print": True}),
    lambda: solver.solution.monitor.report_files.__setitem__("mon", {"report_defs": MON, "file_name": MONFILE, "frequency": 1}),
])

# ---------------------------------------------------------------- solver settings
step("methods coupled", lambda: solver.solution.methods.p_v_coupling.set_state({"flow_scheme": "Coupled"}))
step("pseudo time", lambda: solver.solution.methods.pseudo_time_method.formulation.set_state({"coupled_solver": "global-time-step"}))
ptm = solver.solution.methods.pseudo_time_method
probe("pseudo_time_method", ptm)
if NATURAL:
    pts = solver.solution.run_calculation.pseudo_time_settings
    probe("run_calculation.pseudo_time_settings", pts)
    try_each("pseudo time scale factor 0.5 (buoyancy)", [
        lambda: pts.time_step_method.set_state({"time_step_method": "automatic", "time_scale_factor": 0.5}),
        lambda: pts.set_state({"time_step_method": {"time_scale_factor": 0.5}}),
        lambda: pts.time_step_method.time_scale_factor.set_state(0.5),
    ])
    step("pseudo time state", lambda: pts.get_state())
    try_each("body force weighted pressure", [
        lambda: solver.solution.methods.discretization_scheme.set_state({"pressure": "body-force-weighted"}),
        lambda: solver.solution.methods.discretization_scheme.__setitem__("pressure", "body-force-weighted"),
    ])
res = solver.solution.monitor.residual


def residual_check_off():
    for eq in res.equations.keys():
        res.equations[eq].check_convergence = False
    return list(res.equations.keys())


try_each("residual convergence check off", [
    lambda: residual_check_off(),
    lambda: res.options.set_state({"criterion_type": "none"}),
])
step("init hybrid", lambda: solver.solution.initialization.hybrid_initialize(), fatal=True)
if PROBE:
    step("PROBE patch args", lambda: solver.solution.initialization.patch.argument_names if hasattr(solver.solution.initialization.patch, "argument_names") else names(solver.solution.initialization))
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
        if isinstance(r, list):
            r = r[0]
        v = r[name]
        vals[name] = float(v[0] if isinstance(v, (list, tuple)) else v)
    except Exception:
        traceback.print_exc()

# TUI flux tables written to files (the flux report definitions double-count coupled walls;
# the TUI table balances the source exactly). collect.py parses these files.
FLUX_ZONES = AIR_WALLS + OPENINGS + ([] if NATURAL else ["inlet"])
try_each("TUI fluxes heat-transfer -> file", [
    lambda: solver.tui.report.fluxes.heat_transfer("no", *(FLUX_ZONES + ["()", "yes", "results/%s.hflux.txt" % TAG])),
    lambda: solver.tui.report.fluxes.heat_transfer("no", *(FLUX_ZONES + ["()", "no"])),
])
if RAD != "none":
    try_each("TUI fluxes rad-heat-trans -> file", [
        lambda: solver.tui.report.fluxes.rad_heat_trans("no", *(FLUX_ZONES + ["()", "yes", "results/%s.rflux.txt" % TAG])),
        lambda: solver.tui.report.fluxes.rad_heat_trans("no", *(FLUX_ZONES + ["()", "no"])),
    ])


def read_flux_file(path):
    """Fluent flux file: lines '<zone> <value>' then a Net line. Returns {zone: W}."""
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
rflux = read_flux_file("results/%s.rflux.txt" % TAG) if RAD != "none" else {}
print("hflux", hflux)
print("rflux", rflux)

P = POWER


def g(k, d=float("nan")):
    return vals.get(k, d)


tj = g("die-tmax")
derived = dict(
    theta_JA_K_W=(tj - TAMB) / P,
    theta_JC_K_W=(tj - g("tc-point")) / P,
    psi_JT_K_W=(tj - g("lidtop-t")) / P,
    R_die_K_W=(tj - g("dietop-t")) / P,
    R_tim1_K_W=(g("dietop-t") - g("lidbot-t")) / P,
    R_lid_K_W=(g("lidbot-t") - g("lidtop-t")) / P,
    R_tim2_K_W=(g("lidtop-t") - g("hsbot-t")) / P,
    R_hs_base_K_W=(g("hsbot-t") - g("hswet-t")) / P,
    R_hs_air_K_W=(g("hswet-t") - TAMB) / P,
    dP_hs_section_Pa=g("pup-p") - g("pdn-p"),
    q_hs_full_W=2 * hflux.get("wall-air-hs", float("nan")),
    q_board_side_full_W=2 * sum(hflux.get(w, 0.0) for w in ("wall-air-pcb", "wall-air-sub", "wall-air-lid", "wall-air-gap")),
    q_air_walls_full_W=2 * sum(hflux.get(w, 0.0) for w in AIR_WALLS),
    q_openings_full_W=2 * sum(hflux.get(w, 0.0) for w in OPENINGS + ["inlet"]),
    enthalpy_flow_full_W=2 * (g("h-outlet") + g("h-inlet", 0.0)),
    qrad_hs_full_W=2 * rflux.get("wall-air-hs", 0.0),
    qrad_air_walls_full_W=2 * sum(rflux.get(w, 0.0) for w in AIR_WALLS),
    hflux_half_W=hflux, rflux_half_W=rflux,
    mass_imbalance_kg_s=g("inlet-mdot", 0.0) + g("outlet-mdot", 0.0),
    rho_amb=RHO_AMB,
)
if not NATURAL:
    derived["Re_gap"] = RHO_AMB * VEL * meta["gap_hydraulic_diameter_m"] / 1.85e-5
    derived["fan_power_W"] = derived["dP_hs_section_Pa"] * VEL * meta["domain_cross_section_full_m2"]
summary = dict(tag=TAG, mesh=MESH, level=meta["level"], cells=meta["cells"], bc=meta["bc"],
               pitch_mm=meta["pitch_mm"], fin_t_mm=meta["fin_t_mm"], n_fins=meta["n_fins_full"],
               vel_m_s=(0.0 if NATURAL else VEL), T_amb_K=TAMB, power_W=POWER, turb=TURB, rad=RAD,
               k_tim1=K_TIM1, k_tim2=K_TIM2, emis_hs=EMIS_HS, rc_tim1=RC_TIM1, hotspot=HOTSPOT,
               tim1_t_mm=meta.get("tim1_t_mm"), delam_t_mm=meta.get("delam_t_mm", 0.0), mask=meta.get("mask", "none"), void_fraction=meta.get("void_fraction_actual", 0.0), pcb_k_xy=k_pcb_xy, pcb_k_z=k_pcb_z, orthotropic_ok=ortho,
               iterations=ITERS, monitors=vals, derived=derived,
               solve_seconds=round(t_solve, 1), total_seconds=round(time.time() - t0, 1), monitor_file=MONFILE)
with open("results/%s.json" % TAG, "w") as fh:
    json.dump(summary, fh, indent=2)
print("\n#### SUMMARY")
print(json.dumps(summary, indent=2))
if SAVE:
    step("write case+data", lambda: solver.file.write(file_type="case-data", file_name="cases/%s.cas.h5" % TAG))
print("\n#### DONE %s" % TAG)
solver.exit()
