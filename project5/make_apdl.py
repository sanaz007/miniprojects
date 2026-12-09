#!/usr/bin/env python3
"""
make_apdl.py -- Project 5 Part C: write a Mechanical APDL input file for the thermo-mechanical
package stack (quarter model, x >= 0, y >= 0), run with  mapdl -b -smp -np N -i <name>.dat -o <name>.out

Geometry (mm, Project 2 package): substrate 35 x 35 x 1.0; die 12 x 12 x 0.3 on the substrate;
TIM1 12 x 12 x BLT; lid = 30 x 30 x lid_t plate on 2 mm side walls that reach the substrate through a
0.1 mm adhesive layer; the cavity is empty. Every volume is a brick of a lattice built from the x/y
breaks [0, 6, 13, 15, 17.5] and the z breaks [0, 1, 1.1, 1.3, 1.3+BLT, 1.3+BLT+lid_t], so mapped
hex meshing (SOLID185) works and VGLUE makes the stack continuous.

Loads (all steps static, stress-free at TREF):
  step 1  uniform 25 degC (post-assembly, room temperature)
  step 2  operating field: per-part uniform temperatures (die Tj, TIM1, lid, substrate) from the
          Project 2 solution (option --field), or uniform 100 degC
  steps 3..: thermal cycle lo/hi/lo/hi/lo (default 25 / 100 degC)
Outputs per step (file <name>_res.txt, one line per step):
  die warpage (UZ range on the die bottom), lid warpage (UZ range on the lid top),
  gap change centre and corner (UZ_lid_bottom - UZ_die_top at (0,0) and (6,6)),
  TIM1 max shear strain (EPTO XZ / YZ), die max principal stress, TIM plastic strain (solder).

Validation mode (--validate): die bonded directly to a copper plate (no TIM, no walls, no substrate),
uniform delta-T: compare the warpage with the Timoshenko bimetal formula printed by this script.

Usage: python3 make_apdl.py --name c_base [--lid-t 1.5] [--lid-mat cu|alsic|cuni] [--adh-e 2e6]
       [--tim gel|grease|solder] [--blt 0.1] [--sub-cte 15e-6] [--cycle 25 100] [--tref 150] [--validate]
"""
import argparse
import json
import os

MAT = dict(
    si=dict(E=130e9, nu=0.28, cte=2.6e-6),
    cu=dict(E=117e9, nu=0.34, cte=17e-6),
    alsic=dict(E=188e9, nu=0.24, cte=8e-6),
    cuni=dict(E=125e9, nu=0.33, cte=15.5e-6),          # Ni-plated copper, smeared
    sub=dict(E=25e9, nu=0.30, cte=15e-6),               # organic substrate (isotropic here; ortho option below)
    gel=dict(E=5e6, nu=0.45, cte=150e-6),
    grease=dict(E=0.5e6, nu=0.45, cte=300e-6),
    solder=dict(E=11e9, nu=0.45, cte=32e-6, yield_=2e6, tangent=1e8),   # indium, bilinear kinematic
    adh=dict(E=2e6, nu=0.45, cte=250e-6),
)


def mp(i, m):
    lines = ["MP,EX,%d,%g" % (i, m["E"]), "MP,PRXY,%d,%g" % (i, m["nu"]), "MP,ALPX,%d,%g" % (i, m["cte"])]
    if "yield_" in m:
        lines += ["TB,BKIN,%d,1" % i, "TBDATA,1,%g,%g" % (m["yield_"], m["tangent"])]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lid-t", type=float, default=1.5)
    ap.add_argument("--lid-mat", default="cu", choices=["cu", "alsic", "cuni"])
    ap.add_argument("--adh-e", type=float, default=2e6)
    ap.add_argument("--tim", default="gel", choices=["gel", "grease", "solder"])
    ap.add_argument("--blt", type=float, default=0.1)
    ap.add_argument("--sub-cte", type=float, default=15e-6)
    ap.add_argument("--cycle", type=float, nargs=2, default=[25.0, 100.0])
    ap.add_argument("--ncycles", type=int, default=3)
    ap.add_argument("--tref", type=float, default=150.0)
    ap.add_argument("--field", type=float, nargs=4, default=[93.0, 88.0, 74.0, 70.0], help="operating temperatures: die, TIM1, lid, substrate (degC)")
    ap.add_argument("--esize", type=float, default=0.5, help="element size, mm")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapdl"))
    a = ap.parse_args()
    mm = 1e-3
    tim = dict(MAT[a.tim])
    lid = dict(MAT[a.lid_mat])
    adh = dict(MAT["adh"]); adh["E"] = a.adh_e
    sub = dict(MAT["sub"]); sub["cte"] = a.sub_cte
    L = ["/BATCH", "/TITLE, Project 5 Part C %s" % a.name, "/PREP7", "ET,1,SOLID185", "KEYOPT,1,2,3"]
    # materials: 1 si, 2 lid, 3 tim, 4 sub, 5 adh
    for i, m in ((1, MAT["si"]), (2, lid), (3, tim), (4, sub), (5, adh)):
        L += mp(i, m)
    die_h, lid_in, lid_out, sub_h = 6.0, 13.0, 15.0, 17.5
    z_sub, z_adh, z_die, z_tim, z_lid = 1.0, 1.1, 1.3, 1.3 + a.blt, 1.3 + a.blt + a.lid_t
    vols = []   # (x0,x1,y0,y1,z0,z1,mat)
    if a.validate:
        # die on a copper plate of the same footprint: 2-layer strip, Timoshenko check
        vols += [(0, die_h, 0, die_h, 0, 0.3, 1), (0, die_h, 0, die_h, 0.3, 0.3 + a.lid_t, 2)]
    else:
        xb = [0, die_h, lid_in, lid_out, sub_h]
        for i in range(4):
            for j in range(4):
                x0, x1, y0, y1 = xb[i], xb[i + 1], xb[j], xb[j + 1]
                vols.append((x0, x1, y0, y1, 0, z_sub, 4))                       # substrate
                inside_lid = (x1 <= lid_out and y1 <= lid_out)
                wall = inside_lid and (x0 >= lid_in or y0 >= lid_in)
                if wall:
                    vols.append((x0, x1, y0, y1, z_sub, z_adh, 5))                # adhesive
                    vols.append((x0, x1, y0, y1, z_adh, z_tim, 2))                # lid wall
                if x1 <= die_h and y1 <= die_h:
                    vols.append((x0, x1, y0, y1, z_sub, z_die, 1))                # die
                    vols.append((x0, x1, y0, y1, z_die, z_tim, 3))                # TIM1
                if inside_lid:
                    vols.append((x0, x1, y0, y1, z_tim, z_lid, 2))                # lid plate
    for k, v in enumerate(vols):
        x0, x1, y0, y1, z0, z1, m = v
        L.append("BLOCK,%g,%g,%g,%g,%g,%g" % (x0 * mm, x1 * mm, y0 * mm, y1 * mm, z0 * mm, z1 * mm))
    L += ["VGLUE,ALL", "ESIZE,%g" % (a.esize * mm)]
    # attribute by centroid location after VGLUE (volume numbers change): loop over the recorded bricks
    for x0, x1, y0, y1, z0, z1, m in vols:
        L += ["VSEL,S,LOC,X,%g,%g" % (x0 * mm, x1 * mm), "VSEL,R,LOC,Y,%g,%g" % (y0 * mm, y1 * mm),
              "VSEL,R,LOC,Z,%g,%g" % (z0 * mm, z1 * mm), "VATT,%d,,1" % m]
    L += ["ALLSEL"]
    # through-thickness divisions: thin layers get 2-3 elements
    for z0, z1, n in ((z_sub, z_adh, 2), (z_die, z_tim, 3), (0, z_sub, 3), (z_adh, z_die, 2)):
        L += ["LSEL,S,LOC,Z,%g,%g" % (z0 * mm + 1e-7, z1 * mm - 1e-7), "LSEL,R,LOC,X,0,%g" % (sub_h * mm), "LESIZE,ALL,,,%d" % n]
    L += ["ALLSEL", "VMESH,ALL",
          "NSEL,S,LOC,X,0", "D,ALL,UX,0", "NSEL,S,LOC,Y,0", "D,ALL,UY,0",
          "NSEL,S,LOC,X,0", "NSEL,R,LOC,Y,0", "NSEL,R,LOC,Z,0", "D,ALL,UZ,0", "ALLSEL",
          "TREF,%g" % a.tref, "FINISH", "/SOLU", "ANTYPE,STATIC", "NLGEOM,OFF", "AUTOTS,ON", "NSUBST,5,20,2", "OUTRES,ALL,LAST"]
    steps = [("uniform25", {"all": 25.0})]
    if not a.validate:
        steps.append(("operating", {"die": a.field[0], "tim": a.field[1], "lid": a.field[2], "sub": a.field[3], "adh": a.field[3]}))
        for c in range(a.ncycles):
            steps += [("cyc%d_lo" % (c + 1), {"all": a.cycle[0]}), ("cyc%d_hi" % (c + 1), {"all": a.cycle[1]})]
        steps.append(("final_lo", {"all": a.cycle[0]}))
    else:
        steps.append(("uniform100", {"all": 100.0}))
    for k, (nm, T) in enumerate(steps):
        L += ["! step %d %s" % (k + 1, nm)]
        if "all" in T:
            L += ["BFDELE,ALL,TEMP", "TUNIF,%g" % T["all"]]
        else:
            L += ["TUNIF,%g" % T["sub"]]
            for matid, key in ((1, "die"), (3, "tim"), (2, "lid"), (4, "sub"), (5, "adh")):
                L += ["ESEL,S,MAT,,%d" % matid, "NSLE,S", "BF,ALL,TEMP,%g" % T[key], "ALLSEL"]
        L += ["TIME,%d" % (k + 1), "SOLVE"]
    L += ["FINISH", "/POST1", "*CFOPEN,%s_res,txt" % a.name]
    for k, (nm, T) in enumerate(steps):
        L += ["SET,%d" % (k + 1),
              # die bottom warpage
              "ESEL,S,MAT,,1", "NSLE,S", "NSEL,R,LOC,Z,0,%g" % ((0.3 if a.validate else z_sub) * mm + 1e-7), "NSORT,U,Z", "*GET,DZMX,SORT,,MAX", "*GET,DZMN,SORT,,MIN",
              # lid top warpage
              "ALLSEL", "ESEL,S,MAT,,2", "NSLE,S", "NSEL,R,LOC,Z,%g,%g" % (z_lid * mm - 1e-7 if not a.validate else (0.3 + a.lid_t) * mm - 1e-7, 1.0), "NSORT,U,Z", "*GET,LZMX,SORT,,MAX", "*GET,LZMN,SORT,,MIN",
              "ALLSEL", "ESEL,S,MAT,,1", "NSLE,S", "NSORT,S,1", "*GET,S1DIE,SORT,,MAX", "ALLSEL"]
        if not a.validate:
            L += [  # gap change: lid-bottom node minus die-top node at centre (0,0) and corner (6,6)
                  "NSEL,S,LOC,X,0", "NSEL,R,LOC,Y,0", "NSEL,R,LOC,Z,%g" % (z_tim * mm), "*GET,NLC,NODE,0,NUM,MIN", "*GET,ULC,NODE,NLC,U,Z",
                  "NSEL,S,LOC,X,0", "NSEL,R,LOC,Y,0", "NSEL,R,LOC,Z,%g" % (z_die * mm), "*GET,NDC,NODE,0,NUM,MIN", "*GET,UDC,NODE,NDC,U,Z",
                  "NSEL,S,LOC,X,%g" % (die_h * mm), "NSEL,R,LOC,Y,%g" % (die_h * mm), "NSEL,R,LOC,Z,%g" % (z_tim * mm), "*GET,NLK,NODE,0,NUM,MIN", "*GET,ULK,NODE,NLK,U,Z",
                  "NSEL,S,LOC,X,%g" % (die_h * mm), "NSEL,R,LOC,Y,%g" % (die_h * mm), "NSEL,R,LOC,Z,%g" % (z_die * mm), "*GET,NDK,NODE,0,NUM,MIN", "*GET,UDK,NODE,NDK,U,Z",
                  "ALLSEL", "ESEL,S,MAT,,3", "ETABLE,GXZ,EPTO,XZ", "ETABLE,GYZ,EPTO,YZ", "ETABLE,EPQ,EPPL,EQV",
                  "ESORT,ETAB,GXZ,0,1", "*GET,GXZMX,SORT,0,MAX", "*GET,GXZMN,SORT,0,MIN",
                  "ESORT,ETAB,GYZ,0,1", "*GET,GYZMX,SORT,0,MAX", "*GET,GYZMN,SORT,0,MIN",
                  "ESORT,ETAB,EPQ,0,1", "*GET,EPQMX,SORT,0,MAX", "ALLSEL",
                  "*VWRITE,%d,DZMX,DZMN,LZMX,LZMN,S1DIE,ULC,UDC,ULK,UDK,GXZMX,GXZMN,GYZMX,GYZMN,EPQMX" % (k + 1),
                  "(F4.0,14E14.6)"]
        else:
            L += ["*VWRITE,%d,DZMX,DZMN,LZMX,LZMN,S1DIE" % (k + 1), "(F4.0,5E14.6)"]
    L += ["*CFCLOSE", "FINISH", "/EXIT,NOSAVE"]
    os.makedirs(a.outdir, exist_ok=True)
    open(os.path.join(a.outdir, a.name + ".dat"), "w").write("\n".join(L) + "\n")
    meta = dict(name=a.name, lid_t=a.lid_t, lid_mat=a.lid_mat, adh_e=a.adh_e, tim=a.tim, blt=a.blt, sub_cte=a.sub_cte, cycle=a.cycle,
                ncycles=a.ncycles, tref=a.tref, field=a.field, esize=a.esize, validate=a.validate, steps=[s[0] for s in steps],
                z_levels_mm=dict(sub=z_sub, adh=z_adh, die=z_die, tim=z_tim, lid=z_lid), nvol=len(vols))
    if a.validate:
        # Timoshenko bimetal: curvature for two layers (1 = die, 2 = plate), uniform dT
        E1, E2 = MAT["si"]["E"], lid["E"]; t1, t2 = 0.3e-3, a.lid_t * 1e-3; da = lid["cte"] - MAT["si"]["cte"]; dT = 100.0 - a.tref
        h = t1 + t2; m_ = t1 / t2; n_ = E1 / E2
        kappa = 6 * da * dT * (1 + m_) ** 2 / (h * (3 * (1 + m_) ** 2 + (1 + m_ * n_) * (m_ ** 2 + 1 / (m_ * n_))))
        Ld = die_h * mm * 2 ** 0.5     # UZ range on the quarter die is set by the corner: diagonal half length
        meta["timoshenko"] = dict(curvature_1_m=kappa, warpage_over_half_die_um=0.5 * kappa * (die_h * mm) ** 2 * 1e6,
                                  warpage_over_diagonal_um=0.5 * kappa * Ld ** 2 * 1e6,
                                  note="uniform 100 C vs TREF; warpage = kappa L^2 / 2; the model's UZ range spans the corner (L = 6 sqrt2 mm)")
    json.dump(meta, open(os.path.join(a.outdir, a.name + ".json"), "w"), indent=2)
    print("wrote", os.path.join(a.outdir, a.name + ".dat"), "volumes", len(vols), "steps", len(steps), meta.get("timoshenko", ""))


if __name__ == "__main__":
    main()
