#!/usr/bin/env python3
"""
make_icepak.py -- Project 2 in classic Ansys Icepak 24.1: write a complete project directory
(job / model / problem) from Icepak primitives, ready for `icepak -batch -batch_solve_id s1 <dir>`.

Same geometry as make_mesh.py (Fluent version), but a FULL model (no symmetry plane), so the
two tools can be compared. Units in the files are metres; gravity is -z (set in the problem file)
so the coordinate system matches the Fluent model: flow along +x, z up.

Objects written:
  domain cabinet.1      300 x 200 x 200 mm; forced: max-x side = opening (outlet), inlet = opening
                        object with a mass-flow inlet on the min-x face; natural: all six sides open
  block pcb / sub       orthotropic solids (custom materials pcb_eff, sub_eff)
  block lid_body        copper cup drawn as a full block, then overridden (Icepak creation-order
                        priority) by block cavity (still air) and by die + tim1 on top of the substrate
  block tim2, gap       TIM2 under the sink; 0.15 mm still-air layer under the rest of the base
  heatsink hs           detailed extruded-fin heatsink (count/thickness spec)
  materials             si_die, tim_k<k>, cu_lid (Cu-Pure from library), al6063, air_still,
                        sub_eff, pcb_eff (ortho), surface materials for emissivities

Usage:
  python3 make_icepak.py --name hs_p3_coarse_v2 --pitch 3 --bc forced --vel 2 --level coarse \
        [--turb kw_sst|zero|two|laminar] [--rad none|s2s|do] [--ktim2 3] [--iters 400] [--np 8]
Writes icepak/<name>/{job,model,problem} and icepak/<name>.json (parameters, for collect).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_mesh import GEO, fin_layout  # noqa: E402  (shared geometry, mm)

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PROBLEM = os.path.join(HERE, "icepak", "ref", "hs_api", "problem")

# global max element size (m) per mesh level; Icepak's own min-elements-in-gap rule (3) refines the fins
LEVEL_SIZE = {"coarse": 0.006, "medium": 0.004, "fine": 0.0027, "xfine": 0.0018}


def box(name, p1, p2, mat, order, power=None, emis_surface=None, extra=()):
    d = [p2[i] - p1[i] for i in range(3)]
    lines = ["object block %s" % name,
             "    block_type solid",
             "    solid_material %s" % mat]
    if power is not None:
        lines.append("    power %g" % power)
    if emis_surface:
        lines += ["    all_emis_on 1", "    all_material %s" % emis_surface]
    lines += list(extra)
    lines += ["    shape body_shape shape_hexa",
              "        setval point1 {%.6g %.6g %.6g} point2 {%.6g %.6g %.6g} diff {%.6g %.6g %.6g} volume_flag {1} diff_flag {0}"
              % (p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], d[0], d[1], d[2]),
              "    end shape",
              "    current_genus default",
              "    current_stype hexa",
              "    creation_order %d" % order,
              "end object", ""]
    return "\n".join(lines)


def solid_material(name, k, rho, cp, kz=None):
    lines = ["object material %s" % name, "    mat_type solid", "    mat_subtype Custom", "    mat_custom 1",
             "    solid_density %g" % rho, "    solid_sp_heat_constant %g" % cp]
    if kz is None:
        lines.append("    solid_conductivity_constant %g" % k)
    else:
        lines += ["    solid_conductivity_type ortho", "    solid_conductivity_x %g" % k,
                  "    solid_conductivity_y %g" % k, "    solid_conductivity_z %g" % kz]
    lines += ["    creation_order -1", "end object", ""]
    return "\n".join(lines)


def surface_material(name, emis):
    return "\n".join(["object material %s" % name, "    mat_type surface", "    mat_subtype Custom", "    mat_custom 1",
                      "    surface_emissivity %g" % emis, "    creation_order -1", "end object", ""])


def pcb_effective_k():
    CU_K, FR4_K = 385.0, 0.3
    layers = [(0.035, 0.60), (0.035, 0.90), (0.035, 0.90), (0.035, 0.60)]
    T = 1.6
    t_cu = sum(t for t, f in layers)
    kl = [f * CU_K + (1 - f) * FR4_K for t, f in layers]
    kxy = (sum(t * k for (t, f), k in zip(layers, kl)) + (T - t_cu) * FR4_K) / T
    kz = T / (sum(t / k for (t, f), k in zip(layers, kl)) + (T - t_cu) / FR4_K)
    return kxy, kz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pitch", type=float, default=3.0)
    ap.add_argument("--fin-t", type=float, default=None)
    ap.add_argument("--bc", default="forced", choices=["forced", "natural"])
    ap.add_argument("--vel", type=float, default=2.0)
    ap.add_argument("--level", default="coarse", choices=LEVEL_SIZE.keys())
    ap.add_argument("--turb", default="kw_sst", help="laminar | zero | two | kw_sst | realizable_two ...")
    ap.add_argument("--rad", default="none", choices=["none", "s2s", "do"])
    ap.add_argument("--ktim2", type=float, default=3.0)
    ap.add_argument("--ktim1", type=float, default=3.0)
    ap.add_argument("--power", type=float, default=65.0)
    ap.add_argument("--tamb", type=float, default=25.0)
    ap.add_argument("--emis-hs", type=float, default=0.8)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--np", type=int, default=8, help="Fluent processes (0 = serial)")
    ap.add_argument("--mpi", default="openmpi")
    ap.add_argument("--coupled", action="store_true", help="pressure-velocity coupled + pseudo-transient")
    ap.add_argument("--second-order", action="store_true", help="second-order upwind for momentum/energy (Icepak default is first order)")
    ap.add_argument("--gap-cells", type=int, default=0, help="heatsink per-object meshing: cells between fins (0 = Icepak default, min 3)")
    ap.add_argument("--hs-laminar", action="store_true", help="flag the heatsink fin passages as laminar (Icepak 'laminar' heatsink option)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "icepak"))
    args = ap.parse_args()

    g = dict(GEO)
    if args.fin_t:
        g["fin_t"] = args.fin_t
    mm = 1e-3
    cx = g["cx"] * mm
    z0 = g["pcb_z0"] * mm
    z1 = z0 + g["pcb_t"] * mm
    z2 = z1 + g["sub_t"] * mm
    z3 = z2 + g["die_t"] * mm
    z4 = z3 + g["tim1_t"] * mm
    z5 = z4 + g["lid_t"] * mm
    z6 = z5 + g["tim2_t"] * mm
    z7 = z6 + g["base_t"] * mm
    z8 = z7 + g["fin_h"] * mm
    fins, gaps = fin_layout(g, args.pitch)
    n_fins = 2 * len(fins) - 1
    kxy, kz = pcb_effective_k()
    natural = args.bc == "natural"
    rho_amb = 101325.0 / (287.05 * (args.tamb + 273.15))
    A_in = (2 * g["dom_hy"] * mm) * (g["dom_z"] * mm)
    mdot = rho_amb * args.vel * A_in

    def sym(hx, hy):
        return (cx - hx * mm, -hy * mm), (cx + hx * mm, hy * mm)

    # ------------------------------------------------------------ model
    m = ["#@ IcePak 4.4.8 model file", ""]
    m.append("object domain cabinet.1")
    m.append("    current_genus default")
    m.append("    shape body_shape shape_hexa")
    m.append("        setval point1 {0 %.6g 0} point2 {%.6g %.6g %.6g} diff {%.6g %.6g %.6g} volume_flag {0} diff_flag {0}"
             % (-g["dom_hy"] * mm, g["dom_x"] * mm, g["dom_hy"] * mm, g["dom_z"] * mm, g["dom_x"] * mm, 2 * g["dom_hy"] * mm, g["dom_z"] * mm))
    m.append("    end shape")
    m.append("    current_stype hexa")
    m.append("    creation_order 1")
    m.append("end object\n")

    m.append(solid_material("si_die", 130.0, 2330.0, 712.0))
    m.append(solid_material("tim1_mat", args.ktim1, 2500.0, 1000.0))
    m.append(solid_material("tim2_mat", args.ktim2, 2500.0, 1000.0))
    m.append(solid_material("cu_lid", 387.6, 8978.0, 381.0))
    m.append(solid_material("al6063", 201.0, 2700.0, 900.0))
    m.append(solid_material("air_still", 0.0262, 1.16, 1006.0))
    m.append(solid_material("sub_eff", 25.0, 1900.0, 1000.0, kz=0.5))
    m.append(solid_material("pcb_eff", kxy, 1900.0, 1200.0, kz=kz))
    m.append(surface_material("surf_hs", args.emis_hs))
    m.append(surface_material("surf_pcb", 0.9))
    m.append(surface_material("surf_lid", 0.3))
    m.append(surface_material("surf_gap", 0.5))
    rad_on = args.rad != "none"
    order = 2

    def blk(name, hx, hy, za, zb, mat, power=None, surf=None):
        nonlocal order
        (xa, ya), (xb, yb) = sym(hx, hy)
        s = box(name, (xa, ya, za), (xb, yb, zb), mat, order, power=power, emis_surface=(surf if rad_on else None))
        order += 1
        return s

    m.append(blk("pcb", g["pcb_hx"], g["pcb_hy"], z0, z1, "pcb_eff", surf="surf_pcb"))
    m.append(blk("sub", g["sub_hx"], g["sub_hy"], z1, z2, "sub_eff", surf="surf_pcb"))
    m.append(blk("lid", g["lid_hx"], g["lid_hy"], z2, z5, "cu_lid", surf="surf_lid"))            # cup drawn solid ...
    m.append(blk("cavity", g["lid_hx"] - g["lid_wall"], g["lid_hy"] - g["lid_wall"], z2, z4, "air_still"))  # ... hollowed ...
    m.append(blk("die", g["die_hx"], g["die_hy"], z2, z3, "si_die", power=args.power))            # ... die + TIM1 inside
    m.append(blk("tim1", g["die_hx"], g["die_hy"], z3, z4, "tim1_mat"))
    m.append(blk("gap", g["hs_hx"], g["hs_hy"], z5, z6, "air_still", surf="surf_gap"))
    m.append(blk("tim2", g["lid_hx"], g["lid_hy"], z5, z6, "tim2_mat"))

    (xa, ya), (xb, yb) = sym(g["hs_hx"], g["hs_hy"])
    hs = ["object heatsink hs",
          "    current_genus detailed",
          "    current_stype hexa",
          "    heatsink_type fext",
          "    fix_shapes 1",
          "    plane 2",
          "    dir 0",
          "    diff_flag 0",
          "    xs %.6g" % xa, "    xe %.6g" % xb, "    xd %.6g" % (xb - xa),
          "    ys %.6g" % ya, "    ye %.6g" % yb, "    yd %.6g" % (yb - ya),
          "    zs %.6g" % z6, "    ze %.6g" % z6, "    zd 0",
          "    base_height %.6g" % (g["base_t"] * mm),
          "    overall_height %.6g" % ((g["base_t"] + g["fin_h"]) * mm),
          "    finspec count_thick",
          "    num1 %d" % n_fins,
          "    dim1 %.6g" % (g["fin_t"] * mm),
          "    sdim1 %.6g" % ((args.pitch - g["fin_t"]) * mm),
          "    base_material al6063",
          "    pin_material al6063",
          "    laminar %d" % (1 if (args.turb == "laminar" or args.hs_laminar) else 0),
          "    therm_res_on 0"]
    if args.gap_cells:
        hs += ["    grid_enabled 1", "    grid_cells_between %d" % args.gap_cells]
    if rad_on:
        hs += ["    all_emis_on 1", "    all_material surf_hs"]
    hs += ["    creation_order %d" % order, "end object", ""]
    order += 1
    m.append("\n".join(hs))

    X, Y, Z = g["dom_x"] * mm, g["dom_hy"] * mm, g["dom_z"] * mm

    def opening(name, plane, p1, p2, order, extra=()):
        d = [p2[i] - p1[i] for i in range(3)]
        return "\n".join([
            "object opening %s" % name,
            "    current_genus free",
            "    current_stype quad",
            "    shape body_shape shape_quad",
            "        setval point1 {%.6g %.6g %.6g} point2 {%.6g %.6g %.6g} diff {%.6g %.6g %.6g} volume_flag {1} split_flag {0} plate_flag {0} diff_flag {0} plane {%d} iradius {0} thickness {0}"
            % (p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], d[0], d[1], d[2], plane),
            "    end shape"] + list(extra) + ["    creation_order %d" % order, "end object", ""])

    faces = dict(xmax=(0, (X, -Y, 0), (X, Y, Z)), xmin=(0, (0, -Y, 0), (0, Y, Z)),
                 ymin=(1, (0, -Y, 0), (X, -Y, Z)), ymax=(1, (0, Y, 0), (X, Y, Z)),
                 zmin=(2, (0, -Y, 0), (X, Y, 0)), zmax=(2, (0, -Y, Z), (X, Y, Z)))
    for nm in (["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"] if natural else ["xmax"]):
        pl, p1, p2 = faces[nm]
        m.append(opening("open_" + nm, pl, p1, p2, order))
        order += 1
    if not natural:
        m.append("\n".join([
            "object opening inlet",
            "    current_genus free",
            "    current_stype quad",
            "    shape body_shape shape_quad",
            "        setval point1 {0 %.6g 0} point2 {0 %.6g %.6g} diff {0 %.6g %.6g} volume_flag {1} split_flag {0} plate_flag {0} diff_flag {0} plane {0} iradius {0} thickness {0}"
            % (-g["dom_hy"] * mm, g["dom_hy"] * mm, g["dom_z"] * mm, 2 * g["dom_hy"] * mm, g["dom_z"] * mm),
            "    end shape",
            "    free_flow_type mass_flow",
            "    free_mass_flow_type inlet",
            "    free_mass_flow %.6g" % mdot,
            "    free_mass_flow_dir norm",
            "    free_temp_on 1",
            "    turb_intensity 1",
            "    creation_order %d" % order,
            "end object", ""]))
        order += 1

    # ------------------------------------------------------------ problem (template + overrides)
    prob = open(TEMPLATE_PROBLEM).read()
    over = {
        "problem_temp": args.tamb, "problem_temp_units": "C", "problem_radtemp": args.tamb,
        "problem_flowvar": 1, "problem_tempvar": 1, "problem_time": "steady",
        "problem_turbulent": 0 if args.turb == "laminar" else 1,
        "problem_turbmodel": "two" if args.turb == "laminar" else args.turb,
        "problem_gravity": 1 if natural else 0, "problem_gravx": 0, "problem_gravy": 0, "problem_gravz": -9.80665,
        "problem_ideal_gas": 0, "problem_use_odensity": 0,
        "solve_disable_rad": 0 if rad_on else 1, "problem_disco": 1 if args.rad == "do" else 0,
        "uns_numiter": args.iters, "uns_crit": 1e-3, "uns_crit_energy": 1e-7,
        "solve_parallel": 1 if args.np > 0 else 0, "solve_parallel_num": max(args.np, 1),
        "solve_parallel_mpi": args.mpi,
        "solve_pv_coupling": 1 if args.coupled else 0, "solve_pseudo_trans": 1 if args.coupled else 0,
        "solve_hybrid_init": 1, "solve_precis": 2, "solve_no_gui": 1, "solve_dat_file": 1, "solve_fdat_file": 1,
        "solve_write_cfd_post_files": 0,
        "grid_usesize_x": 1, "grid_usesize_y": 1, "grid_usesize_z": 1,
        "grid_size_x": LEVEL_SIZE[args.level], "grid_size_y": LEVEL_SIZE[args.level], "grid_size_z": LEVEL_SIZE[args.level],
        "grid_settings_type": "normal", "grid_max_elements": 30000000,
        "default_solid_material": "al6063", "default_fluid_material": "Air", "default_surface_material": "surf_gap",
    }
    for k, v in over.items():
        pat = re.compile(r"^set %s .*$" % re.escape(k), re.M)
        line = "set %s %s" % (k, v)
        if pat.search(prob):
            prob = pat.sub(line, prob, count=1)
        else:
            prob += "\n" + line
    if args.second_order:
        prob = re.sub(r"array set uns_disc_order \{[^}]*\}", """array set uns_disc_order {
    species_default 2
    turb_d 2
    pressure 1
    disco 1
    energy 2
    temperature_secondary_grad 1
    temperature 2
    momentum 2
    turb_w 2
    turb_k 2
}""", prob)
        over_so = {"solve_sec_grad": 1, "solve_temp_grad": 1}
        for k, v in over_so.items():
            prob = re.sub(r"^set %s .*$" % k, "set %s %s" % (k, v), prob, count=1, flags=re.M)

    # ------------------------------------------------------------ write
    d = os.path.join(args.outdir, args.name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "job"), "w").write("set job_title {%s}\nset job_notes {Project 2 heatsink on FCBGA, generated by make_icepak.py}\n" % args.name)
    open(os.path.join(d, "model"), "w").write("\n".join(m))
    open(os.path.join(d, "problem"), "w").write(prob)
    meta = dict(name=args.name, tool="icepak", bc=args.bc, pitch_mm=args.pitch, fin_t_mm=g["fin_t"], n_fins_full=n_fins,
                level=args.level, grid_size_m=LEVEL_SIZE[args.level], vel_m_s=(0.0 if natural else args.vel), mdot_kg_s=mdot,
                turb=args.turb, rad=args.rad, k_tim1=args.ktim1, k_tim2=args.ktim2, power_W=args.power, T_amb_C=args.tamb,
                emis_hs=args.emis_hs, pcb_k_xy=kxy, pcb_k_z=kz, iters=args.iters, np=args.np, coupled=args.coupled,
                gap_cells=args.gap_cells, hs_laminar=args.hs_laminar, second_order=args.second_order,
                lid_top_centre_m=[cx, 0.0, z5], z_levels_m=dict(z0=z0, z1=z1, z2=z2, z3=z3, z4=z4, z5=z5, z6=z6, z7=z7, z8=z8),
                hs_x_range_m=[xa, xb], domain_cross_section_m2=A_in)
    json.dump(meta, open(os.path.join(args.outdir, args.name + ".json"), "w"), indent=2)
    print("wrote", d, json.dumps(meta))


if __name__ == "__main__":
    main()
