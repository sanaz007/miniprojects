#!/usr/bin/env python3
"""
make_mesh.py -- Project 3, 2U server chassis airflow. Block-Cartesian hex mesh in native Fluent
.msh format, same writer approach as project2/make_mesh.py, full chassis (no symmetry: fan failure
and the PSU/drive layout are not symmetric in every case).

Coordinates (mm): x = flow direction, front bezel at x = 0, open rear at x = 750; y = width 0..440;
z = height 0..88 (2U). Gravity is irrelevant (forced convection).

Contents (all solids are hex blocks, air everywhere else):
  bezel      porous-jump face plane at x = XB over the open cross-section (40 % or 60 % perforated)
  drives     8 blocks 100 x 70 x 15, 8 W each, x 20..120, four across, two high
  fanwall    solid plate x 160..185 with six 60 x 60 openings; a fan face plane 'fan-1..6' at the
             opening mid-plane (Fluent 'fan' zone, polynomial P-Q curve set in the journal)
  board      motherboard 330 x 400 x 2 at z 5..7, orthotropic (Project 2 PCB values)
  cpu1/cpu2  Project 2 package stack on the board: sub, die, tim1, lid cup, cavity, tim2, gap, hs
             (60 x 60 base, 40 mm fins along x, pitch 3 mm) centred at (x 280, y 130) and (x 280, y 310)
  dimms      16 blocks 133 x 4 x 31 standing on the board, 5 W each, four each side of each CPU
  baffle     thin plate at fin-tip height over the CPU/DIMM field (x 200..400, y 40..400), z 56..57.5;
             --no-baffle omits it (bypass case)
  psus       2 blocks 200 x 80 x 40, 60 W each, rear corners
  markers    interior face planes for flow accounting at x = 280: 'hsflow-1', 'hsflow-2' (inside the
             fin envelopes), 'bypass-top' (above the fin tips, full width), 'plane-280' (everything else)

Face zones: inlet (x = 0, pressure-inlet), outlet (x = 750, pressure-outlet), wall-ext-air (chassis
skin), wall-<a>-<b> coupled walls, bezel (porous-jump), fan-1..6 (fan), the interior markers.

Usage: python3 make_mesh.py --level coarse [--pitch 3] [--no-baffle] --out mesh/ch_coarse.msh
"""
import argparse
import json
import math
import time

import numpy as np

# ---------------------------------------------------------------- geometry (mm)
G = dict(
    LX=750.0, LY=440.0, LZ=88.0,
    XB=6.0,                                    # bezel plane
    drive=dict(x0=20.0, x1=120.0, w=70.0, t=15.0, yc=[70.0, 170.0, 270.0, 370.0], z0=[15.0, 45.0]),
    fanwall=dict(x0=160.0, x1=185.0, size=60.0, yc=[45.0, 115.0, 185.0, 255.0, 325.0, 395.0], zc=44.0),
    board=dict(x0=200.0, x1=530.0, y0=20.0, y1=420.0, z0=5.0, z1=7.0),
    cpu=dict(xc=280.0, yc=[130.0, 310.0]),
    pkg=dict(sub_h=17.5, sub_t=1.0, die_h=6.0, die_t=0.3, tim1_t=0.1, lid_h=15.0, lid_t=1.5, lid_wall=2.0,
             tim2_t=0.15, hs_h=30.0, base_t=5.0, fin_h=40.0, fin_t=1.0),
    dimm=dict(x0=250.0, x1=383.0, t=4.0, h=31.0, yc=[60, 70, 80, 90, 170, 180, 190, 200, 240, 250, 260, 270, 350, 360, 370, 380]),
    baffle=dict(x0=200.0, x1=400.0, y0=40.0, y1=400.0, z0=56.0, z1=57.5),
    psu=dict(x0=540.0, x1=740.0, y=[(20.0, 100.0), (340.0, 420.0)], z0=10.0, z1=50.0),
    XM=280.0,                                  # marker plane
    power=dict(cpu=65.0, dimm=5.0, drive=8.0, psu=60.0),
    beta=1.2,
)

LEVELS = {
    "coarse": dict(n_gap=3, n_fin=1, dx_hs=3.0, dx_pkg=2.5, dx_mid=5.0, dx_far=8.0, dy_far=6.0, dy_dimm_gap=3.0,
                   nz_board=1, nz_sub=1, nz_die=1, nz_tim=1, nz_lid=1, nz_base=2, dz_fin=4.0, dz_far=6.0),
    "medium": dict(n_gap=4, n_fin=1, dx_hs=2.0, dx_pkg=1.7, dx_mid=3.5, dx_far=6.0, dy_far=4.5, dy_dimm_gap=2.0,
                   nz_board=1, nz_sub=1, nz_die=1, nz_tim=1, nz_lid=2, nz_base=3, dz_fin=2.5, dz_far=4.5),
    "fine":   dict(n_gap=5, n_fin=2, dx_hs=1.3, dx_pkg=1.2, dx_mid=2.5, dx_far=4.5, dy_far=3.5, dy_dimm_gap=1.5,
                   nz_board=2, nz_sub=2, nz_die=2, nz_tim=1, nz_lid=3, nz_base=4, dz_fin=1.8, dz_far=3.5),
}

# cell zone codes
(VOID, AIR, BOARD, SUB, DIE1, DIE2, TIM1, LID, CAVITY, TIM2, GAP, HS1, HS2, DIMM, DRIVE, PSU, FANWALL, BAFFLE) = range(18)
ZNAME = {AIR: "air", BOARD: "board", SUB: "sub", DIE1: "die1", DIE2: "die2", TIM1: "tim1", LID: "lid", CAVITY: "cavity",
         TIM2: "tim2", GAP: "gap", HS1: "hs1", HS2: "hs2", DIMM: "dimm", DRIVE: "drive", PSU: "psu", FANWALL: "fanwall", BAFFLE: "baffle"}
ZKIND = {k: ("fluid" if k == AIR else "solid") for k in ZNAME}
ZORDER = [AIR, BOARD, SUB, DIE1, DIE2, TIM1, LID, CAVITY, TIM2, GAP, HS1, HS2, DIMM, DRIVE, PSU, FANWALL, BAFFLE]
BC_INTERIOR, BC_WALL, BC_PIN, BC_POUT, BC_FANJUMP = 2, 3, 4, 5, 14


def graded(a, b, n, beta):
    s = np.linspace(0.0, 1.0, n + 1)
    t = s if beta <= 0 else 0.5 * (1.0 + np.tanh(beta * (2.0 * s - 1.0)) / np.tanh(beta))
    return a + (b - a) * t


def merge_breaks(req, tol):
    req = np.sort(np.array(req, dtype=float))
    out = [req[0]]
    for v in req[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return np.array(out)


def fill(breaks, spacing):
    """spacing(mid) -> (h, beta); each interval gets round(len/h) cells."""
    pts = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        h, beta = spacing(0.5 * (a + b))
        n = max(1, int(round((b - a) / h)))
        pts.extend(graded(a, b, n, beta)[1:].tolist())
    return np.array(pts)


def fins_for(yc, pitch, t, hs_h):
    centres = []
    k = 0
    while k * pitch + t / 2 <= hs_h + 1e-6:
        centres.append(k * pitch)
        k += 1
    cs = sorted(set([yc + c for c in centres] + [yc - c for c in centres]))
    return [(c - t / 2, c + t / 2) for c in cs]


def build(level, pitch, baffle_on):
    g, lv = G, LEVELS[level]
    p = g["pkg"]
    fins = {yc: fins_for(yc, pitch, p["fin_t"], p["hs_h"]) for yc in g["cpu"]["yc"]}
    gap_w = pitch - p["fin_t"]
    # ---- z levels of the package stack (board top = 7)
    zb = g["board"]["z1"]
    z_sub1 = zb + p["sub_t"]; z_die1 = z_sub1 + p["die_t"]; z_tim1 = z_die1 + p["tim1_t"]
    z_lid1 = z_tim1 + p["lid_t"]; z_tim2 = z_lid1 + p["tim2_t"]; z_base = z_tim2 + p["base_t"]; z_fin = z_base + p["fin_h"]
    ZL = dict(zb=zb, z_sub1=z_sub1, z_die1=z_die1, z_tim1=z_tim1, z_lid1=z_lid1, z_tim2=z_tim2, z_base=z_base, z_fin=z_fin)
    d, fw, bd, dm, bf, ps = g["drive"], g["fanwall"], g["board"], g["dimm"], g["baffle"], g["psu"]
    xc = g["cpu"]["xc"]

    # ---- x breaks
    xb = [0, g["XB"], d["x0"], d["x1"], fw["x0"], 0.5 * (fw["x0"] + fw["x1"]), fw["x1"], bd["x0"], bd["x1"],
          xc - p["hs_h"], xc - p["sub_h"], xc - p["lid_h"], xc - p["lid_h"] + p["lid_wall"], xc - p["die_h"], g["XM"],
          xc + p["die_h"], xc + p["lid_h"] - p["lid_wall"], xc + p["lid_h"], xc + p["sub_h"], xc + p["hs_h"],
          dm["x0"], dm["x1"], bf["x0"], bf["x1"], ps["x0"], ps["x1"], g["LX"]]
    xb = merge_breaks(xb, 0.4)

    def hx(m):
        if xc - p["hs_h"] <= m <= xc + p["hs_h"]:
            return (lv["dx_pkg"] if abs(m - xc) < p["lid_h"] else lv["dx_hs"]), 0.0
        if fw["x0"] <= m <= fw["x1"]:
            return 4.0, 0.0
        if m < fw["x1"] + 70 or (dm["x0"] <= m <= dm["x1"]):
            return lv["dx_mid"], 0.0
        return lv["dx_far"], 0.0
    x = fill(xb, hx)

    # ---- y breaks
    yb = [0, g["LY"], bd["y0"], bd["y1"], bf["y0"], bf["y1"]]
    for c in d["yc"]:
        yb += [c - d["w"] / 2, c + d["w"] / 2]
    for c in fw["yc"]:
        yb += [c - fw["size"] / 2, c + fw["size"] / 2]
    for yc in g["cpu"]["yc"]:
        yb += [yc - p["hs_h"], yc + p["hs_h"], yc - p["sub_h"], yc + p["sub_h"], yc - p["lid_h"], yc + p["lid_h"],
               yc - p["lid_h"] + p["lid_wall"], yc + p["lid_h"] - p["lid_wall"], yc - p["die_h"], yc + p["die_h"]]
        for a, b in fins[yc]:
            yb += [a, b]
    for c in dm["yc"]:
        yb += [c - dm["t"] / 2, c + dm["t"] / 2]
    for a, b in ps["y"]:
        yb += [a, b]
    ytol = 0.2 * min(gap_w / lv["n_gap"], p["fin_t"])
    yb = merge_breaks(yb, ytol)
    allfins = [iv for yc in fins for iv in fins[yc]]
    hs_spans = [(yc - p["hs_h"], yc + p["hs_h"]) for yc in g["cpu"]["yc"]]
    dimm_spans = [(c - dm["t"] / 2, c + dm["t"] / 2) for c in dm["yc"]]

    def hy(m):
        for a, b in allfins:
            if a - 1e-9 <= m <= b + 1e-9:
                return p["fin_t"] / lv["n_fin"], 0.0
        for a, b in hs_spans:
            if a <= m <= b:
                return gap_w / lv["n_gap"], g["beta"]
        for a, b in dimm_spans:
            if a - 1e-9 <= m <= b + 1e-9:
                return dm["t"], 0.0
        if any(min(dm["yc"]) - 20 <= m <= max(dm["yc"]) + 20 for _ in [0]) and not any(a <= m <= b for a, b in hs_spans):
            return lv["dy_dimm_gap"], 0.0
        return lv["dy_far"], 0.0
    y = fill(yb, hy)

    # ---- z breaks
    zbk = [0, g["LZ"], bd["z0"], zb, z_sub1, z_die1, z_tim1, z_lid1, z_tim2, z_base, z_fin, zb + dm["h"],
           ps["z0"], ps["z1"], fw["zc"] - fw["size"] / 2, fw["zc"] + fw["size"] / 2]
    for z0 in d["z0"]:
        zbk += [z0, z0 + d["t"]]
    if baffle_on:
        zbk += [bf["z0"], bf["z1"]]
    zbk = merge_breaks(zbk, 0.05)

    def hz(m):
        if bd["z0"] <= m <= zb:
            return (zb - bd["z0"]) / lv["nz_board"], 0.0
        if zb <= m <= z_sub1:
            return p["sub_t"] / lv["nz_sub"], 0.0
        if z_sub1 <= m <= z_die1:
            return p["die_t"] / lv["nz_die"], 0.0
        if z_die1 <= m <= z_tim1 or z_lid1 <= m <= z_tim2:
            return 1.0 / lv["nz_tim"] * 0.15, 0.0
        if z_tim1 <= m <= z_lid1:
            return p["lid_t"] / lv["nz_lid"], 0.0
        if z_tim2 <= m <= z_base:
            return p["base_t"] / lv["nz_base"], 0.0
        if z_base <= m <= z_fin:
            return lv["dz_fin"], 0.0
        return lv["dz_far"], 0.0
    z = fill(zbk, hz)
    return x, y, z, fins, ZL


def classify(x, y, z, fins, ZL, baffle_on):
    g = G
    p, d, fw, bd, dm, bf, ps = g["pkg"], g["drive"], g["fanwall"], g["board"], g["dimm"], g["baffle"], g["psu"]
    xc_, yc_, zc_ = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:]), 0.5 * (z[:-1] + z[1:])
    X, Y, Z = np.meshgrid(xc_, yc_, zc_, indexing="ij")
    ct = np.full(X.shape, AIR, dtype=np.int8)

    def box(x0, x1, y0, y1, z0, z1):
        return (X > x0) & (X < x1) & (Y > y0) & (Y < y1) & (Z > z0) & (Z < z1)

    for yc in d["yc"]:
        for z0 in d["z0"]:
            ct[box(d["x0"], d["x1"], yc - d["w"] / 2, yc + d["w"] / 2, z0, z0 + d["t"])] = DRIVE
    ct[box(fw["x0"], fw["x1"], 0, g["LY"], 0, g["LZ"])] = FANWALL
    for yc in fw["yc"]:
        ct[box(fw["x0"], fw["x1"], yc - fw["size"] / 2, yc + fw["size"] / 2, fw["zc"] - fw["size"] / 2, fw["zc"] + fw["size"] / 2)] = AIR
    ct[box(bd["x0"], bd["x1"], bd["y0"], bd["y1"], bd["z0"], bd["z1"])] = BOARD
    xc = g["cpu"]["xc"]
    for i, yc in enumerate(g["cpu"]["yc"]):
        ct[box(xc - p["sub_h"], xc + p["sub_h"], yc - p["sub_h"], yc + p["sub_h"], ZL["zb"], ZL["z_sub1"])] = SUB
        ct[box(xc - p["lid_h"], xc + p["lid_h"], yc - p["lid_h"], yc + p["lid_h"], ZL["z_sub1"], ZL["z_lid1"])] = LID
        ct[box(xc - p["lid_h"] + p["lid_wall"], xc + p["lid_h"] - p["lid_wall"], yc - p["lid_h"] + p["lid_wall"], yc + p["lid_h"] - p["lid_wall"], ZL["z_sub1"], ZL["z_tim1"])] = CAVITY
        ct[box(xc - p["die_h"], xc + p["die_h"], yc - p["die_h"], yc + p["die_h"], ZL["z_sub1"], ZL["z_die1"])] = DIE1 if i == 0 else DIE2
        ct[box(xc - p["die_h"], xc + p["die_h"], yc - p["die_h"], yc + p["die_h"], ZL["z_die1"], ZL["z_tim1"])] = TIM1
        ct[box(xc - p["hs_h"], xc + p["hs_h"], yc - p["hs_h"], yc + p["hs_h"], ZL["z_lid1"], ZL["z_tim2"])] = GAP
        ct[box(xc - p["lid_h"], xc + p["lid_h"], yc - p["lid_h"], yc + p["lid_h"], ZL["z_lid1"], ZL["z_tim2"])] = TIM2
        hs = HS1 if i == 0 else HS2
        ct[box(xc - p["hs_h"], xc + p["hs_h"], yc - p["hs_h"], yc + p["hs_h"], ZL["z_tim2"], ZL["z_base"])] = hs
        for a, b in fins[yc]:
            ct[box(xc - p["hs_h"], xc + p["hs_h"], a, b, ZL["z_base"], ZL["z_fin"])] = hs
    for c in dm["yc"]:
        ct[box(dm["x0"], dm["x1"], c - dm["t"] / 2, c + dm["t"] / 2, ZL["zb"], ZL["zb"] + dm["h"])] = DIMM
    if baffle_on:
        ct[box(bf["x0"], bf["x1"], bf["y0"], bf["y1"], bf["z0"], bf["z1"])] = BAFFLE
    for a, b in ps["y"]:
        ct[box(ps["x0"], ps["x1"], a, b, ps["z0"], ps["z1"])] = PSU
    return ct, xc_, yc_, zc_


def build_faces(ct, cid, nid, x, y, z, xc_, yc_, zc_, fins, ZL):
    """Face zones incl. marker planes. Normal of the listed nodes points INTO c0."""
    g = G
    ni, nj, nk = ct.shape
    zones = {}

    def add(key, arr):
        if arr.shape[0]:
            zones.setdefault(key, []).append(arr)

    ix_bezel = int(np.argmin(np.abs(x - g["XB"])))
    fw = g["fanwall"]
    ix_fan = int(np.argmin(np.abs(x - 0.5 * (fw["x0"] + fw["x1"]))))
    ix_mark = int(np.argmin(np.abs(x - g["XM"])))
    p = g["pkg"]

    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        P = np.pad(ct, pad)
        C = np.pad(cid, pad)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        L, R = P[tuple(lo)], P[tuple(hi)]
        CL, CR = C[tuple(lo)], C[tuple(hi)]
        idx = np.nonzero((L > 0) | (R > 0))
        I = [idx[0], idx[1], idx[2]]
        l, r = L[idx], R[idx]
        cl, cr = CL[idx], CR[idx]
        if axis == 0:
            def n(a, b): return nid[I[0], I[1] + a, I[2] + b]
        elif axis == 1:
            def n(a, b): return nid[I[0] + b, I[1], I[2] + a]
        else:
            def n(a, b): return nid[I[0] + a, I[1] + b, I[2]]
        n00, n10, n11, n01 = n(0, 0), n(1, 0), n(1, 1), n(0, 1)
        pos = np.stack([n00, n01, n11, n10], axis=1)
        neg = np.stack([n00, n10, n11, n01], axis=1)
        both = (l > 0) & (r > 0)
        same = both & (l == r)
        diff = both & (l != r)
        lonly = (l > 0) & (r == 0)
        ronly = (l == 0) & (r > 0)

        # marker / fan / bezel planes: air-air faces on chosen x-planes
        special = np.zeros(l.shape, dtype=bool)
        if axis == 0:
            airair = same & (l == AIR)
            plane = I[0]
            yv, zv = yc_[I[1]], zc_[I[2]]
            m = airair & (plane == ix_bezel)
            add(("bezel",), np.column_stack([pos[m], cl[m], cr[m]])); special |= m
            for k, yc in enumerate(fw["yc"]):
                m = airair & (plane == ix_fan) & (np.abs(yv - yc) < fw["size"] / 2) & (np.abs(zv - fw["zc"]) < fw["size"] / 2)
                add(("fan", k + 1), np.column_stack([pos[m], cl[m], cr[m]])); special |= m
            onmark = airair & (plane == ix_mark)
            rest = onmark.copy()
            for k, yc in enumerate(g["cpu"]["yc"]):
                m = onmark & (np.abs(yv - yc) < p["hs_h"]) & (zv > ZL["z_base"]) & (zv < ZL["z_fin"])
                add(("hsflow", k + 1), np.column_stack([pos[m], cl[m], cr[m]])); rest &= ~m
            m = rest & (zv > ZL["z_fin"])
            add(("bypass-top",), np.column_stack([pos[m], cl[m], cr[m]])); rest &= ~m
            add(("plane-280",), np.column_stack([pos[rest], cl[rest], cr[rest]]))
            special |= onmark
        for zc in np.unique(l[same & ~special]):
            m = same & ~special & (l == zc)
            add(("interior", int(zc)), np.column_stack([pos[m], cl[m], cr[m]]))
        pairs = np.unique(np.stack([np.minimum(l[diff], r[diff]), np.maximum(l[diff], r[diff])], 1), axis=0)
        for a, b in pairs:
            m = diff & (np.minimum(l, r) == a) & (np.maximum(l, r) == b)
            add(("wall", int(a), int(b)), np.column_stack([pos[m], cl[m], cr[m]]))
        m = lonly.copy()
        if axis == 0:
            sel = m & (I[0] == ni)
            add(("outlet",), np.column_stack([pos[sel], cl[sel], np.zeros(sel.sum(), int)])); m &= ~sel
        for zc in np.unique(l[m]):
            mm = m & (l == zc)
            add(("ext", int(zc)), np.column_stack([pos[mm], cl[mm], np.zeros(mm.sum(), int)]))
        m = ronly.copy()
        if axis == 0:
            sel = m & (I[0] == 0)
            add(("inlet",), np.column_stack([neg[sel], cr[sel], np.zeros(sel.sum(), int)])); m &= ~sel
        for zc in np.unique(r[m]):
            mm = m & (r == zc)
            add(("ext", int(zc)), np.column_stack([neg[mm], cr[mm], np.zeros(mm.sum(), int)]))
    return {k: np.concatenate(v, axis=0) for k, v in zones.items()}


def zone_decl(key):
    if key[0] == "interior":
        return "interior-" + ZNAME[key[1]], "interior", BC_INTERIOR
    if key[0] == "wall":
        return "wall-%s-%s" % (ZNAME[key[1]], ZNAME[key[2]]), "wall", BC_WALL
    if key[0] == "ext":
        return "wall-ext-" + ZNAME[key[1]], "wall", BC_WALL
    if key[0] == "inlet":
        return "inlet", "pressure-inlet", BC_PIN
    if key[0] == "outlet":
        return "outlet", "pressure-outlet", BC_POUT
    if key[0] == "bezel":
        return "bezel", "porous-jump", BC_FANJUMP
    if key[0] == "fan":
        return "fan-%d" % key[1], "fan", BC_FANJUMP
    if key[0] == "hsflow":
        return "hsflow-%d" % key[1], "interior", BC_INTERIOR
    if key[0] in ("bypass-top", "plane-280"):
        return key[0], "interior", BC_INTERIOR
    raise ValueError(key)


def write_msh(path, x, y, z, ct, faces, cell_ranges, title):
    ni, nj, nk = ct.shape
    used = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    occ = ct > 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                used[a:a + ni, b:b + nj, c:c + nk] |= occ
    nn = int(used.sum())
    Xn, Yn, Zn = np.meshgrid(x, y, z, indexing="ij")
    coords = np.column_stack([Xn[used], Yn[used], Zn[used]]) * 1e-3
    ncells = int(occ.sum())
    nfaces = sum(v.shape[0] for v in faces.values())
    with open(path, "w") as f:
        f.write('(0 "%s")\n(2 3)\n' % title)
        f.write("(10 (0 1 %x 0 3))\n(12 (0 1 %x 0))\n(13 (0 1 %x 0))\n" % (nn, ncells, nfaces))
        f.write("(10 (1 1 %x 1 3)(\n" % nn)
        np.savetxt(f, coords, fmt="%.9g")
        f.write("))\n")
        zid, decl = 2, []
        for zc, (first, last) in cell_ranges.items():
            f.write("(12 (%x %x %x 1 4))\n" % (zid, first, last))
            decl.append((zid, ZKIND[zc], ZNAME[zc])); zid += 1
        fid = 1
        for key, arr in faces.items():
            name, ztype, bc = zone_decl(key)
            n = arr.shape[0]
            f.write("(13 (%x %x %x %x 4)(\n" % (zid, fid, fid + n - 1, bc))
            np.savetxt(f, arr, fmt="%x")
            f.write("))\n")
            decl.append((zid, ztype, name)); zid += 1; fid += n
        for zid_, ztype, name in decl:
            f.write("(45 (%d %s %s)())\n" % (zid_, ztype, name))
    return nn, ncells, nfaces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="coarse", choices=LEVELS.keys())
    ap.add_argument("--pitch", type=float, default=3.0)
    ap.add_argument("--no-baffle", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    x, y, z, fins, ZL = build(a.level, a.pitch, not a.no_baffle)
    ct, xc_, yc_, zc_ = classify(x, y, z, fins, ZL, not a.no_baffle)
    ni, nj, nk = ct.shape
    cid = np.zeros(ct.shape, dtype=np.int64)
    ranges, nxt = {}, 1
    for zc in ZORDER:
        m = ct == zc
        n = int(m.sum())
        if n == 0:
            continue
        cid[m] = np.arange(nxt, nxt + n)
        ranges[zc] = (nxt, nxt + n - 1); nxt += n
    used = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    occ = ct > 0
    for aa in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                used[aa:aa + ni, b:b + nj, c:c + nk] |= occ
    nid = np.zeros(used.shape, dtype=np.int64)
    nid[used] = np.arange(1, used.sum() + 1)
    faces = build_faces(ct, cid, nid, x, y, z, xc_, yc_, zc_, fins, ZL)
    nn, ncells, nfaces = write_msh(a.out, x, y, z, ct, faces, ranges,
                                   "Project 3 2U chassis, %s, pitch %g, baffle %s" % (a.level, a.pitch, not a.no_baffle))
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    v = lambda zc: float(vol[ct == zc].sum()) * 1e-9
    P = G["power"]
    fw = G["fanwall"]
    meta = dict(level=a.level, pitch_mm=a.pitch, baffle=not a.no_baffle, nodes=nn, cells=ncells, faces=nfaces,
                grid=dict(ni=ni, nj=nj, nk=nk), cells_per_zone={ZNAME[k]: r[1] - r[0] + 1 for k, r in ranges.items()},
                faces_per_zone={zone_decl(k)[0]: int(f.shape[0]) for k, f in faces.items()},
                fan_area_m2=(fw["size"] * 1e-3) ** 2, n_fans=len(fw["yc"]),
                inlet_area_m2=G["LY"] * G["LZ"] * 1e-6, chassis_mm=[G["LX"], G["LY"], G["LZ"]],
                sources_W_m3=dict(die1=P["cpu"] / v(DIE1), die2=P["cpu"] / v(DIE2), dimm=16 * P["dimm"] / v(DIMM),
                                  drive=8 * P["drive"] / v(DRIVE), psu=2 * P["psu"] / v(PSU)),
                power_W=dict(cpu=P["cpu"], dimm_total=16 * P["dimm"], drive_total=8 * P["drive"], psu_total=2 * P["psu"],
                             total=2 * P["cpu"] + 16 * P["dimm"] + 8 * P["drive"] + 2 * P["psu"]),
                marker_x_mm=G["XM"], z_levels_mm=ZL, seconds=round(time.time() - t0, 1))
    json.dump(meta, open(a.out + ".json", "w"), indent=2)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
