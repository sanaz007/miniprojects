#!/usr/bin/env python3
"""
make_icepak.py -- Project 3 chassis in classic Icepak 24.1: cabinet with a grille (perforated bezel,
free-area ratio), six internal fans with a P-Q curve, blocks for drives / DIMMs / PSUs / fan wall /
baffle, a PCB-as-block motherboard, and the two Project 2 package + heatsink stacks. Same geometry as
make_mesh.py. Writes icepak/<name>/{job,model,problem} + icepak/<name>.json.

  python3 make_icepak.py --name ch_coarse_fan --level coarse [--mode fan|fixed] [--qfixed 0.08]
        [--bezel 40|60|100] [--failed k] [--tin 35] [--nobaffle] [--iters 400] [--np 16] [--second-order]
"""
import argparse
import json
import os
import re
import sys

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mm3 = _load("p3_make_mesh", os.path.join(HERE, "make_mesh.py"))
_ic2 = _load("p2_make_icepak", os.path.join(HERE, "..", "project2", "make_icepak.py"))
G, fins_for = _mm3.G, _mm3.fins_for
box, solid_material, LEVEL_SIZE, TEMPLATE_PROBLEM = _ic2.box, _ic2.solid_material, _ic2.LEVEL_SIZE, _ic2.TEMPLATE_PROBLEM

mm = 1e-3
# representative 60 mm high-static fan: 316 Pa shut-off, 0.028 m3/s free delivery, quadratic sag
FAN_CURVE = [(q, 316.0 * (1 - (q / 0.028) ** 2)) for q in (0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.028)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--level", default="coarse", choices=LEVEL_SIZE.keys())
    ap.add_argument("--mode", default="fan", choices=["fan", "fixed"])
    ap.add_argument("--qfixed", type=float, default=0.08, help="total volume flow m3/s for fixed mode (per fan = /6)")
    ap.add_argument("--bezel", type=float, default=40.0)
    ap.add_argument("--failed", type=int, default=0)
    ap.add_argument("--tin", type=float, default=35.0)
    ap.add_argument("--nobaffle", action="store_true")
    ap.add_argument("--turb", default="kw_sst")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--second-order", action="store_true")
    ap.add_argument("--coupled", action="store_true", help="pressure-velocity coupled + pseudo-transient")
    ap.add_argument("--fandir", default="", help="Icepak fan 'let' token (empty = omit)")
    ap.add_argument("--intdir", type=int, default=0, help="Icepak fan int_dir (+1/-1, 0 = omit)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "icepak"))
    a = ap.parse_args()
    p, d, fw, bd, dm, bf, ps = G["pkg"], G["drive"], G["fanwall"], G["board"], G["dimm"], G["baffle"], G["psu"]
    LX, LY, LZ = G["LX"] * mm, G["LY"] * mm, G["LZ"] * mm
    zb = bd["z1"]
    z_sub1 = zb + p["sub_t"]; z_die1 = z_sub1 + p["die_t"]; z_tim1 = z_die1 + p["tim1_t"]; z_lid1 = z_tim1 + p["lid_t"]
    z_tim2 = z_lid1 + p["tim2_t"]; z_base = z_tim2 + p["base_t"]
    P = G["power"]
    m = ["#@ IcePak 4.4.8 model file", "", "object domain cabinet.1", "    current_genus default", "    shape body_shape shape_hexa",
         "        setval point1 {0 0 0} point2 {%.6g %.6g %.6g} diff {%.6g %.6g %.6g} volume_flag {0} diff_flag {0}" % (LX, LY, LZ, LX, LY, LZ),
         "    end shape", "    current_stype hexa", "    creation_order 1", "end object", ""]
    m += [solid_material("si_die", 130.0, 2330.0, 712.0), solid_material("tim_mat", 3.0, 2500.0, 1000.0), solid_material("cu_lid", 387.6, 8978.0, 381.0),
          solid_material("al6063", 201.0, 2700.0, 900.0), solid_material("air_still", 0.0262, 1.16, 1006.0), solid_material("sub_eff", 25.0, 1900.0, 1000.0, kz=0.5),
          solid_material("pcb_eff", 25.5, 1900.0, 1200.0, kz=0.33), solid_material("dimm_mat", 10.0, 2000.0, 900.0), solid_material("drive_mat", 20.0, 2700.0, 900.0),
          solid_material("psu_mat", 5.0, 3000.0, 800.0), solid_material("steel", 16.0, 8000.0, 500.0), solid_material("plastic", 0.2, 1200.0, 1500.0)]
    order = [2]

    def blk(name, x0, x1, y0, y1, z0, z1, mat, power=None):
        s = box(name, (x0 * mm, y0 * mm, z0 * mm), (x1 * mm, y1 * mm, z1 * mm), mat, order[0], power=power)
        order[0] += 1
        return s

    # openings: rear face open; front face carries the grille (bezel) object
    m.append("\n".join(["object opening open_rear", "    current_genus free", "    current_stype quad", "    shape body_shape shape_quad",
                        "        setval point1 {%.6g 0 0} point2 {%.6g %.6g %.6g} diff {0 %.6g %.6g} volume_flag {1} split_flag {0} plate_flag {0} diff_flag {0} plane {0} iradius {0} thickness {0}" % (LX, LX, LY, LZ, LY, LZ),
                        "    end shape", "    creation_order %d" % order[0], "end object", ""])); order[0] += 1
    if a.bezel < 100:
        m.append("\n".join(["object ventres bezel", "    current_genus default", "    current_stype quad", "    shape body_shape shape_quad",
                            "        setval point1 {0 0 0} point2 {0 %.6g %.6g} diff {0 %.6g %.6g} volume_flag {1} split_flag {0} plate_flag {0} diff_flag {0} plane {0} iradius {0} thickness {0}" % (LY, LZ, LY, LZ),
                            "    end shape", "    losstype automatic", "    auto_type {Perforated thin vent}", "    xratio %.3f" % (a.bezel / 100.0),
                            "    lspec vcoeff", "    vdepend quadratic", "    temperature %g" % a.tin,
                            "    creation_order %d" % order[0], "end object", ""])); order[0] += 1
    else:
        m.append("\n".join(["object opening open_front", "    current_genus free", "    current_stype quad", "    shape body_shape shape_quad",
                            "        setval point1 {0 0 0} point2 {0 %.6g %.6g} diff {0 %.6g %.6g} volume_flag {1} split_flag {0} plate_flag {0} diff_flag {0} plane {0} iradius {0} thickness {0}" % (LY, LZ, LY, LZ),
                            "    end shape", "    free_temp_on 1", "    free_temperature %g" % a.tin, "    creation_order %d" % order[0], "end object", ""])); order[0] += 1
    # drives
    for i, yc in enumerate(d["yc"]):
        for j, z0 in enumerate(d["z0"]):
            m.append(blk("drive_%d%d" % (i, j), d["x0"], d["x1"], yc - d["w"] / 2, yc + d["w"] / 2, z0, z0 + d["t"], "drive_mat", power=P["drive"]))
    # fan wall (solid plate) with fans as internal 3d fans placed in it; Icepak fans cut their own openings
    m.append(blk("fanwall", fw["x0"], fw["x1"], 0.0, G["LY"], 0.0, G["LZ"], "steel"))
    xf0, xf1 = fw["x0"] * mm, fw["x1"] * mm
    for k, yc in enumerate(fw["yc"]):
        y0, y1 = (yc - fw["size"] / 2) * mm, (yc + fw["size"] / 2) * mm
        z0, z1 = (fw["zc"] - fw["size"] / 2) * mm, (fw["zc"] + fw["size"] / 2) * mm
        failed = (k + 1 == a.failed)
        lines = ["object fan fan_%d" % (k + 1), "    current_genus 3d", "    current_stype circ", "    fanmodel internal",
                 "    shape case_shape shape_hexa",
                 "        setval point1 {%.6g %.6g %.6g} point2 {%.6g %.6g %.6g} diff {%.6g %.6g %.6g} volume_flag {1} diff_flag {0}" % (xf0, y0, z0, xf1, y1, z1, xf1 - xf0, y1 - y0, z1 - z0),
                 "    end shape",
                 "    plane 0", "    xc %.6g" % xf0, "    yc %.6g" % (yc * mm), "    zc %.6g" % (fw["zc"] * mm),
                 "    radius %.6g" % (0.5 * fw["size"] * mm * 0.98), "    iradius %.6g" % (0.012), "    case_size %.6g" % (fw["size"] * mm),
                 "    case_thickness %.6g" % (xf1 - xf0), "    has_case 1", "    has_hub 1", "    dir_spec normal"] + (["    let %s" % a.fandir] if a.fandir else []) + (["    int_dir %d" % a.intdir] if a.intdir else [])
        if failed:
            lines += ["    is_failed 1", "    failed_ar 0.0"]
        elif a.mode == "fixed":
            lines += ["    type fixed", "    flowtype volume", "    vol_flow %.6g" % (a.qfixed / 6.0)]
        else:
            lines += ["    type curve", "    curvetype curve", "    curve {%s}" % " \\n".join("%g %g" % (q, dp) for q, dp in FAN_CURVE)]
        lines += ["    creation_order %d" % order[0], "end object", ""]
        order[0] += 1
        m.append("\n".join(lines))
    # board + packages
    m.append(blk("board", bd["x0"], bd["x1"], bd["y0"], bd["y1"], bd["z0"], bd["z1"], "pcb_eff"))
    xc = G["cpu"]["xc"]
    for i, yc in enumerate(G["cpu"]["yc"]):
        n = i + 1
        m.append(blk("sub%d" % n, xc - p["sub_h"], xc + p["sub_h"], yc - p["sub_h"], yc + p["sub_h"], zb, z_sub1, "sub_eff"))
        m.append(blk("lid%d" % n, xc - p["lid_h"], xc + p["lid_h"], yc - p["lid_h"], yc + p["lid_h"], z_sub1, z_lid1, "cu_lid"))
        m.append(blk("cavity%d" % n, xc - p["lid_h"] + p["lid_wall"], xc + p["lid_h"] - p["lid_wall"], yc - p["lid_h"] + p["lid_wall"], yc + p["lid_h"] - p["lid_wall"], z_sub1, z_tim1, "air_still"))
        m.append(blk("die%d" % n, xc - p["die_h"], xc + p["die_h"], yc - p["die_h"], yc + p["die_h"], z_sub1, z_die1, "si_die", power=P["cpu"]))
        m.append(blk("tim1_%d" % n, xc - p["die_h"], xc + p["die_h"], yc - p["die_h"], yc + p["die_h"], z_die1, z_tim1, "tim_mat"))
        m.append(blk("gap%d" % n, xc - p["hs_h"], xc + p["hs_h"], yc - p["hs_h"], yc + p["hs_h"], z_lid1, z_tim2, "air_still"))
        m.append(blk("tim2_%d" % n, xc - p["lid_h"], xc + p["lid_h"], yc - p["lid_h"], yc + p["lid_h"], z_lid1, z_tim2, "tim_mat"))
        n_fins = len(fins_for(yc, 3.0, p["fin_t"], p["hs_h"]))
        m.append("\n".join(["object heatsink hs%d" % n, "    current_genus detailed", "    current_stype hexa", "    heatsink_type fext", "    fix_shapes 1",
                            "    plane 2", "    dir 0", "    diff_flag 0",
                            "    xs %.6g" % ((xc - p["hs_h"]) * mm), "    xe %.6g" % ((xc + p["hs_h"]) * mm), "    xd %.6g" % (2 * p["hs_h"] * mm),
                            "    ys %.6g" % ((yc - p["hs_h"]) * mm), "    ye %.6g" % ((yc + p["hs_h"]) * mm), "    yd %.6g" % (2 * p["hs_h"] * mm),
                            "    zs %.6g" % (z_tim2 * mm), "    ze %.6g" % (z_tim2 * mm), "    zd 0",
                            "    base_height %.6g" % (p["base_t"] * mm), "    overall_height %.6g" % ((p["base_t"] + p["fin_h"]) * mm),
                            "    finspec count_thick", "    num1 %d" % n_fins, "    dim1 %.6g" % (p["fin_t"] * mm),
                            "    base_material al6063", "    pin_material al6063", "    laminar 0", "    therm_res_on 0",
                            "    creation_order %d" % order[0], "end object", ""])); order[0] += 1
    for i, c in enumerate(dm["yc"]):
        m.append(blk("dimm_%02d" % i, dm["x0"], dm["x1"], c - dm["t"] / 2, c + dm["t"] / 2, zb, zb + dm["h"], "dimm_mat", power=P["dimm"]))
    if not a.nobaffle:
        m.append(blk("baffle", bf["x0"], bf["x1"], bf["y0"], bf["y1"], bf["z0"], bf["z1"], "plastic"))
    for i, (y0, y1) in enumerate(ps["y"]):
        m.append(blk("psu_%d" % (i + 1), ps["x0"], ps["x1"], y0, y1, ps["z0"], ps["z1"], "psu_mat", power=P["psu"]))

    prob = open(TEMPLATE_PROBLEM).read()
    over = {"problem_temp": a.tin, "problem_temp_units": "C", "problem_radtemp": a.tin, "problem_flowvar": 1, "problem_tempvar": 1,
            "problem_turbulent": 0 if a.turb == "laminar" else 1, "problem_turbmodel": "two" if a.turb == "laminar" else a.turb,
            "problem_gravity": 0, "solve_disable_rad": 1, "uns_numiter": a.iters, "uns_crit": 1e-3, "uns_crit_energy": 1e-7,
            "solve_parallel": 1 if a.np > 0 else 0, "solve_parallel_num": max(a.np, 1), "solve_parallel_mpi": "openmpi",
            "solve_hybrid_init": 1, "solve_precis": 2, "solve_no_gui": 1, "solve_dat_file": 1, "solve_fdat_file": 1,
            "grid_usesize_x": 1, "grid_usesize_y": 1, "grid_usesize_z": 1,
            "grid_size_x": LEVEL_SIZE[a.level] * 2, "grid_size_y": LEVEL_SIZE[a.level] * 2, "grid_size_z": LEVEL_SIZE[a.level],
            "grid_max_elements": 40000000, "default_solid_material": "al6063", "default_fluid_material": "Air",
            "solve_pv_coupling": 1 if a.coupled else 0, "solve_pseudo_trans": 1 if a.coupled else 0}
    for k, v in over.items():
        pat = re.compile(r"^set %s .*$" % re.escape(k), re.M)
        line = "set %s %s" % (k, v)
        prob = pat.sub(line, prob, count=1) if pat.search(prob) else prob + "\n" + line
    if a.second_order:
        prob = re.sub(r"array set uns_disc_order \{[^}]*\}", "array set uns_disc_order {\n    species_default 2\n    turb_d 2\n    pressure 1\n    disco 1\n    energy 2\n    temperature_secondary_grad 1\n    temperature 2\n    momentum 2\n    turb_w 2\n    turb_k 2\n}", prob)
    dd = os.path.join(a.outdir, a.name)
    os.makedirs(dd, exist_ok=True)
    open(os.path.join(dd, "job"), "w").write("set job_title {%s}\nset job_notes {Project 3 2U chassis, make_icepak.py}\n" % a.name)
    open(os.path.join(dd, "model"), "w").write("\n".join(m))
    open(os.path.join(dd, "problem"), "w").write(prob)
    meta = dict(name=a.name, tool="icepak", level=a.level, mode=a.mode, qfixed=a.qfixed, bezel=a.bezel, failed=a.failed, tin=a.tin,
                baffle=not a.nobaffle, turb=a.turb, iters=a.iters, np=a.np, second_order=a.second_order, coupled=a.coupled, fandir=a.fandir, fan_curve=FAN_CURVE, power_W=P,
                chassis_m=[LX, LY, LZ], fanwall_x_m=[xf0, xf1], marker_x_m=G["XM"] * mm)
    json.dump(meta, open(os.path.join(a.outdir, a.name + ".json"), "w"), indent=2)
    print("wrote", dd)


if __name__ == "__main__":
    main()
