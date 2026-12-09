#!/usr/bin/env python3
"""
make_mesh.py -- Project 6, 2.5D GPU + HBM package (4 GPU dies, 8 HBM stacks) under an air heatsink or a
liquid cold plate. Block-Cartesian hex mesh written directly in Fluent ASCII .msh format (writer and face
builder carried over from project5/make_mesh.py). Built to reproduce the crosstalk-matrix method of
Park et al., ECTC 2026 ("System-Level Thermal Validation of 2.5D Packages in GPU Servers").

Half model: symmetry plane at y = 0 through the package centre (between the two GPU rows). Flow along +x,
gravity along -z. Dimensions in this file are mm; the .msh is in metres.

Floorplan (top view, full package; the half model keeps y >= 0):
        +-----------------------------------------+
        | HBM  |      GPU      |      GPU   | HBM |   outer row   (y = +)
        | HBM  |               |            | HBM |   inner row
        | HBM  |      GPU      |      GPU   | HBM |   inner row   (y = -)
        | HBM  |               |            | HBM |   outer row
        +-----------------------------------------+
   two HBM columns (upstream x-, downstream x+), four stacks each; GPU 2 x 2 in the middle.

Stack (z up):
  air      0 .. dom_z (fluid; --cool air only)
  pcb      140 x 140 x 1.6                     orthotropic (journal)
  sub      85 x 85 x 1.6                       organic substrate, orthotropic 25 / 0.5
  stiff    copper ring on the substrate top, outer 85 x 85, width 8, height stiff_t
  c4       interposer footprint x 0.07         C4 bumps + underfill, k ~ 1
  int      interposer (silicon) x 0.10
  ubump    under each die x 0.03               microbumps + underfill, k ~ 1.5
  gpu_a, gpu_b          two 16 x 22 GPU dies (half model), thickness gpu_t
  hbmb_<col><row>       HBM base (buffer) die, 11 x 11 x 0.10        col u|d (upstream/downstream), row 1|2
  hbmc_<col><row>       HBM 12-high core stack, 11 x 11 x 0.62       orthotropic; kz set TCB vs HCB in the journal
  tim      TIM1 from every die top up to one flat plane (thicker over the HBM by the height mismatch)
  lid      (--lid cu) copper plate over the interposer area + tim2 above it
  hsb/hs   (--cool air) base 160 x 160 x 10 (zone hsb: vapor chamber or Al, set in the journal) + aluminium
           fins along x (zone hs; height 70, --pitch, --fin-t)
  cp       (--cool liquid) copper cold-plate base 100 x 100 x 4; its top face is zone wall-exttop-cp
           (the journal puts the coolant convection BC there). Liquid meshes have NO air cells.

Face zones (air): symmetry (y = 0), inlet (x = 0, velocity-inlet), outlet (x = dom_x, pressure-outlet),
side / bottom / top (symmetry). Two-sided coupled walls wall-<a>-<b> between touching zones; interior-<zone>;
wall-ext-<zone> for solid faces open to nothing (liquid mode: adiabatic in the journal).

Usage: python3 make_mesh.py --cool air --level coarse --out mesh/pk_air_coarse.msh
       python3 make_mesh.py --cool liquid --level coarse --out mesh/pk_liq_coarse.msh
       (also writes <out>.json: zone volumes, die centres, z levels, counts; --check verifies topology)
"""
import argparse
import json
import math
import time

import numpy as np

# ---------------------------------------------------------------- geometry (mm)
GEO = dict(
    dom_x=460.0, dom_hy=90.0, dom_z=135.0,     # ducted: 10 mm side / ~11 mm top bypass around the heatsink
    cx=200.0,
    pcb_hx=70.0, pcb_hy=70.0, pcb_t=1.6, pcb_z0=40.0,
    sub_hx=42.5, sub_hy=42.5, sub_t=1.6,
    stiff_w=8.0, stiff_t=0.9,
    c4_t=0.07, int_t=0.10, ubump_t=0.03,
    gpu_w=16.0, gpu_h=22.0, gap_gpu=0.5,            # one GPU die (x, y) and the gap between the 2 x 2 dies
    hbm_w=11.0, hbm_h=11.0, gap_hbm=1.0,            # one HBM stack (x, y) and the gap between stacks in a column
    gap_hbm_gpu=1.5,                                # x gap between an HBM column and the GPU region
    int_margin=1.0,                                 # interposer overhang beyond the dies
    gpu_t=0.775,                                    # GPU die thickness
    hbmb_t=0.10, hbmc_t=0.62,                       # HBM base die, 12H core stack (JEDEC 12H ~ 0.72 mm total)
    tim_t=0.10,                                     # TIM over the GPU (over the HBM: + height mismatch)
    lid_t=2.0, tim2_t=0.15,                         # --lid cu only
    hs_hx=80.0, hs_hy=80.0, base_t=10.0, fin_h=70.0, fin_t=1.2,   # ~1.2 m2 fin area: hand estimate ~0.025 K/W at 5 m/s
    cp_hx=50.0, cp_hy=50.0, cp_t=4.0,
    beta=1.2,                                       # tanh clustering toward fin walls across a gap
    dx_die=None,
)

# ---------------------------------------------------------------- mesh levels
LEVELS = {
    "coarse": dict(n_gap=3, n_fin=1, dx_pkg=2.0, dx_near=4.0, dx_far0=4.0, dy_far0=3.0,
                   nz_below=6, nz_pcb=2, nz_sub=2, nz_thin=1, nz_int=1, nz_gpu=2, nz_hbmb=1, nz_hbmc=2,
                   nz_tim=1, nz_lid=2, nz_base=3, dz_fin=4.0, nz_above=8, dz_above0=3.0, dz_below0=3.0),
    "medium": dict(n_gap=4, n_fin=2, dx_pkg=1.0, dx_near=2.0, dx_far0=2.0, dy_far0=2.0,
                   nz_below=9, nz_pcb=3, nz_sub=3, nz_thin=1, nz_int=2, nz_gpu=3, nz_hbmb=1, nz_hbmc=3,
                   nz_tim=2, nz_lid=3, nz_base=4, dz_fin=2.5, nz_above=12, dz_above0=2.0, dz_below0=2.0),
    "fine":   dict(n_gap=6, n_fin=3, dx_pkg=0.67, dx_near=1.33, dx_far0=1.33, dy_far0=1.33,
                   nz_below=13, nz_pcb=4, nz_sub=4, nz_thin=2, nz_int=3, nz_gpu=4, nz_hbmb=2, nz_hbmc=4,
                   nz_tim=3, nz_lid=4, nz_base=6, dz_fin=1.67, nz_above=18, dz_above0=1.33, dz_below0=1.33),
}

# zone registry: code -> (name, kind). AIR must be 1 (code 0 = no cell).
ZNAME, ZKIND = {}, {}


def register(name, kind="solid"):
    code = len(ZNAME) + 1
    ZNAME[code], ZKIND[code] = name, kind
    return code


AIR = register("air", "fluid")
PCB, SUB, STIFF, C4, INT, UBUMP = (register(n) for n in ("pcb", "sub", "stiff", "c4", "int", "ubump"))
GPU = {k: register("gpu_" + k) for k in ("a", "b")}                       # a: upstream (x-), b: downstream (x+)
HBMB = {k: register("hbmb_" + k) for k in ("u1", "u2", "d1", "d2")}      # u/d column, 1 inner / 2 outer row
HBMC = {k: register("hbmc_" + k) for k in ("u1", "u2", "d1", "d2")}
TIM, LID, TIM2, HS, CP, HSB = (register(n) for n in ("tim", "lid", "tim2", "hs", "cp", "hsb"))   # hsb: heatsink base (vapor chamber)
TOP_FACE_ZONES = {CP: "cp"}          # +z external faces of these zones get their own face zone (wall-exttop-<zone>)

BC_INTERIOR, BC_WALL, BC_POUT, BC_SYM, BC_VIN = 2, 3, 5, 7, 10


# ---------------------------------------------------------------- 1-D grid helpers (project5)
def graded(a, b, n, beta):
    s = np.linspace(0.0, 1.0, n + 1)
    t = s if beta <= 0 else 0.5 * (1.0 + np.tanh(beta * (2.0 * s - 1.0)) / np.tanh(beta))
    return a + (b - a) * t


def stretched(a, b, h0, n, fine_end):
    L = b - a
    if n <= 1 or h0 * n >= L:
        return np.linspace(a, b, max(n, 1) + 1)
    lo, hi = 1.0, 3.0
    for _ in range(80):
        r = 0.5 * (lo + hi)
        if h0 * (r ** n - 1) / (r - 1) < L:
            lo = r
        else:
            hi = r
    r = 0.5 * (lo + hi)
    h = h0 * r ** np.arange(n)
    h *= L / h.sum()
    pts = np.concatenate([[0.0], np.cumsum(h)])
    return a + pts if fine_end == "lo" else b - pts[::-1]


def merge_breaks(required, tol):
    req = np.sort(np.array(required, dtype=float))
    out = [req[0]]
    for v in req[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return np.array(out)


def n_stretch(L, h0):
    return max(2, int(round(math.log(L / h0 * 0.3 + 1) / math.log(1.15))))


def fin_layout(g, pitch):
    t = g["fin_t"]
    centres, k = [], 0
    while k * pitch + t / 2 <= g["hs_hy"] + 1e-6:
        centres.append(k * pitch)
        k += 1
    fins = [(max(0.0, c - t / 2), c + t / 2) for c in centres]
    gaps = [(fins[i][1], fins[i + 1][0]) for i in range(len(fins) - 1)]
    return fins, gaps


# ---------------------------------------------------------------- floorplan
def floorplan(g):
    """Rectangles (x0, x1, y0, y1) of every die in the half model (y >= 0), absolute mm."""
    cx = g["cx"]
    gx = g["gap_gpu"] / 2
    dies = {}
    dies["gpu_a"] = (cx - gx - g["gpu_w"], cx - gx, g["gap_gpu"] / 2, g["gap_gpu"] / 2 + g["gpu_h"])
    dies["gpu_b"] = (cx + gx, cx + gx + g["gpu_w"], g["gap_gpu"] / 2, g["gap_gpu"] / 2 + g["gpu_h"])
    gpu_region_hx = gx + g["gpu_w"]
    hx0 = gpu_region_hx + g["gap_hbm_gpu"]
    hx1 = hx0 + g["hbm_w"]
    rows = {"1": (g["gap_hbm"] / 2, g["gap_hbm"] / 2 + g["hbm_h"]),
            "2": (g["gap_hbm"] / 2 + g["hbm_h"] + g["gap_hbm"], g["gap_hbm"] / 2 + 2 * g["hbm_h"] + g["gap_hbm"])}
    for col, (x0, x1) in (("u", (cx - hx1, cx - hx0)), ("d", (cx + hx0, cx + hx1))):
        for r, (y0, y1) in rows.items():
            dies["hbm_" + col + r] = (x0, x1, y0, y1)
    int_hx = hx1 + g["int_margin"]
    int_hy = max(rows["2"][1], dies["gpu_a"][3]) + g["int_margin"]
    return dies, int_hx, int_hy


def build_grids(g, lv, pitch, cool, lid):
    dies, int_hx, int_hy = floorplan(g)
    cx = g["cx"]
    fins, gaps = fin_layout(g, pitch) if cool == "air" else ([], [])
    gap_w = pitch - g["fin_t"]
    tol = 0.2 * min(lv["dx_pkg"], gap_w / lv["n_gap"] if cool == "air" else lv["dx_pkg"], g["gap_gpu"])
    cool_hx, cool_hy = (g["hs_hx"], g["hs_hy"]) if cool == "air" else (g["cp_hx"], g["cp_hy"])

    # ---- x
    x_pkg = [cx - cool_hx, cx + cool_hx, cx - g["sub_hx"], cx + g["sub_hx"],
             cx - g["sub_hx"] + g["stiff_w"], cx + g["sub_hx"] - g["stiff_w"], cx - int_hx, cx + int_hx]
    for x0, x1, y0, y1 in dies.values():
        x_pkg += [x0, x1]
    x_near = [cx - g["pcb_hx"], cx + g["pcb_hx"]]
    xb = merge_breaks(x_pkg + x_near, tol)
    x = [0.0]
    x.extend(stretched(0.0, xb[0], lv["dx_far0"], n_stretch(xb[0], lv["dx_far0"]), "hi")[1:].tolist())
    for a, b in zip(xb[:-1], xb[1:]):
        m = 0.5 * (a + b)
        h = lv["dx_pkg"] if (cx - cool_hx - 1e-9 <= m <= cx + cool_hx + 1e-9) else lv["dx_near"]
        if g.get("dx_die") and (cx - int_hx < m < cx + int_hx):
            h = g["dx_die"]
        n = max(1, int(round((b - a) / h)))
        x.extend(np.linspace(a, b, n + 1)[1:].tolist())
    x.extend(stretched(xb[-1], g["dom_x"], lv["dx_far0"], n_stretch(g["dom_x"] - xb[-1], lv["dx_far0"]), "lo")[1:].tolist())
    x = np.array(x)

    # ---- y (half)
    yreq = [0.0, int_hy, g["sub_hy"] - g["stiff_w"], g["sub_hy"], cool_hy, g["pcb_hy"]]
    for x0, x1, y0, y1 in dies.values():
        yreq += [y0, y1]
    for a, b in fins:
        yreq += [a, b]
    yb = merge_breaks(yreq, tol)
    y = [0.0]
    for a, b in zip(yb[:-1], yb[1:]):
        m = 0.5 * (a + b)
        if m < cool_hy:
            in_fin = any(fa - 1e-9 <= a and b <= fb + 1e-9 for fa, fb in fins)
            whole_gap = any(abs(a - ga) < 1e-9 and abs(b - gb) < 1e-9 for ga, gb in gaps)
            in_gap = any(ga - 1e-9 <= a and b <= gb + 1e-9 for ga, gb in gaps)
            if in_fin:
                nf = lv["n_fin"] if (b - a) > 0.75 * g["fin_t"] else max(1, lv["n_fin"] // 2)
                y.extend(np.linspace(a, b, nf + 1)[1:].tolist())
            elif fins and (in_gap or (b - a) < 1.5 * gap_w):
                h = gap_w / lv["n_gap"]
                n = max(1, int(round((b - a) / h)))
                y.extend(graded(a, b, n, g["beta"] if whole_gap else 0.0)[1:].tolist())
            else:
                h = g["dx_die"] if (g.get("dx_die") and m < int_hy) else lv["dx_pkg"]
                n = max(1, int(round((b - a) / h)))
                y.extend(np.linspace(a, b, n + 1)[1:].tolist())
        else:
            n = max(1, int(round((b - a) / lv["dx_near"])))
            y.extend(np.linspace(a, b, n + 1)[1:].tolist())
    if cool == "air":
        y.extend(stretched(yb[-1], g["dom_hy"], lv["dy_far0"], max(3, n_stretch(g["dom_hy"] - yb[-1], lv["dy_far0"])), "lo")[1:].tolist())
    y = np.array(y)

    # ---- z
    zl = {}
    zl["pcb0"] = g["pcb_z0"]
    zl["sub0"] = zl["pcb0"] + g["pcb_t"]
    zl["sub1"] = zl["sub0"] + g["sub_t"]              # substrate top: C4, stiffener start here
    zl["int0"] = zl["sub1"] + g["c4_t"]
    zl["ub0"] = zl["int0"] + g["int_t"]               # interposer top: microbumps
    zl["die0"] = zl["ub0"] + g["ubump_t"]             # die bottoms
    zl["hbmb1"] = zl["die0"] + g["hbmb_t"]            # HBM base die top
    zl["hbm1"] = zl["hbmb1"] + g["hbmc_t"]            # HBM stack top
    zl["gpu1"] = zl["die0"] + g["gpu_t"]              # GPU top
    zl["tim1"] = max(zl["gpu1"], zl["hbm1"]) + g["tim_t"]   # flat TIM top
    zl["stiff1"] = zl["sub1"] + g["stiff_t"]
    if lid == "cu":
        zl["lid1"] = zl["tim1"] + g["lid_t"]
        zl["tim2_1"] = zl["lid1"] + g["tim2_t"]
        zl["cool0"] = zl["tim2_1"]
    else:
        zl["cool0"] = zl["tim1"]
    if cool == "air":
        zl["base1"] = zl["cool0"] + g["base_t"]
        zl["fin1"] = zl["base1"] + g["fin_h"]
    else:
        zl["base1"] = zl["cool0"] + g["cp_t"]
    assert zl["stiff1"] < zl["cool0"] - 1e-9, "stiffener must stay below the cooler base"

    z = stretched(0.0, zl["pcb0"], lv["dz_below0"], lv["nz_below"], "hi").tolist() if cool == "air" else [zl["pcb0"]]
    die_lo, die_hi = sorted([zl["hbm1"], zl["gpu1"]])
    seg = [(zl["pcb0"], zl["sub0"], lv["nz_pcb"]), (zl["sub0"], zl["sub1"], lv["nz_sub"]),
           (zl["sub1"], zl["int0"], lv["nz_thin"]), (zl["int0"], zl["ub0"], lv["nz_int"]),
           (zl["ub0"], zl["die0"], lv["nz_thin"]), (zl["die0"], zl["hbmb1"], lv["nz_hbmb"]),
           (zl["hbmb1"], die_lo, lv["nz_hbmc"]), (die_lo, die_hi, 1), (die_hi, zl["tim1"], lv["nz_tim"])]
    if lid == "cu":
        seg += [(zl["tim1"], zl["lid1"], lv["nz_lid"]), (zl["lid1"], zl["tim2_1"], lv["nz_tim"])]
    seg += [(zl["cool0"], zl["base1"], lv["nz_base"])]
    # the stiffener top must be a grid line
    for a, b, n in seg:
        if n == 0 or b - a < 1e-9:
            continue
        pts = np.linspace(a, b, n + 1)[1:].tolist()
        if a < zl["stiff1"] < b - 1e-9:
            pts = sorted(set(pts + [zl["stiff1"]]))
        z.extend(pts)
    if cool == "air":
        nfin = max(2, int(round(g["fin_h"] / lv["dz_fin"])))
        z.extend(np.linspace(zl["base1"], zl["fin1"], nfin + 1)[1:].tolist())
        z.extend(stretched(zl["fin1"], g["dom_z"], lv["dz_above0"], lv["nz_above"], "lo")[1:].tolist())
    z = np.array(z)
    return x, y, z, fins, gaps, zl, dies, int_hx, int_hy


# ---------------------------------------------------------------- cell classification
def classify(x, y, z, g, fins, zl, dies, int_hx, int_hy, cool, lid):
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    zc = 0.5 * (z[:-1] + z[1:])
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    cx = g["cx"]
    ct = np.full(X.shape, AIR if cool == "air" else 0, dtype=np.int8)

    def box(hx, hy):
        return (np.abs(X - cx) < hx) & (Y < hy)

    def rect(r):
        x0, x1, y0, y1 = r
        return (X > x0) & (X < x1) & (Y > y0) & (Y < y1)

    def layer(a, b):
        return (Z > a) & (Z < b)

    in_sub = box(g["sub_hx"], g["sub_hy"])
    in_stiff = in_sub & ~box(g["sub_hx"] - g["stiff_w"], g["sub_hy"] - g["stiff_w"])
    in_int = box(int_hx, int_hy)
    ct[layer(zl["pcb0"], zl["sub0"]) & box(g["pcb_hx"], g["pcb_hy"])] = PCB
    ct[layer(zl["sub0"], zl["sub1"]) & in_sub] = SUB
    ct[layer(zl["sub1"], zl["stiff1"]) & in_stiff] = STIFF
    ct[layer(zl["sub1"], zl["int0"]) & in_int] = C4
    ct[layer(zl["int0"], zl["ub0"]) & in_int] = INT
    any_die = np.zeros(X.shape, dtype=bool)
    for name, r in dies.items():
        any_die |= rect(r)
    ct[layer(zl["ub0"], zl["die0"]) & any_die] = UBUMP
    for k, code in GPU.items():
        ct[layer(zl["die0"], zl["gpu1"]) & rect(dies["gpu_" + k])] = code
    for k in HBMB:
        r = rect(dies["hbm_" + k])
        ct[layer(zl["die0"], zl["hbmb1"]) & r] = HBMB[k]
        ct[layer(zl["hbmb1"], zl["hbm1"]) & r] = HBMC[k]
    # TIM: from each die top to the flat TIM plane, only over the die footprints
    for k in GPU:
        ct[layer(zl["gpu1"], zl["tim1"]) & rect(dies["gpu_" + k])] = TIM
    for k in HBMB:
        ct[layer(zl["hbm1"], zl["tim1"]) & rect(dies["hbm_" + k])] = TIM
    if lid == "cu":
        ct[layer(zl["tim1"], zl["lid1"]) & in_int] = LID
        ct[layer(zl["lid1"], zl["tim2_1"]) & in_int] = TIM2
    if cool == "air":
        in_hs = box(g["hs_hx"], g["hs_hy"])
        ct[layer(zl["cool0"], zl["base1"]) & in_hs] = HSB
        in_fin_y = np.zeros(yc.shape, dtype=bool)
        for a, b in fins:
            in_fin_y |= (yc > a) & (yc < b)
        ct[layer(zl["base1"], zl["fin1"]) & (np.abs(X - cx) < g["hs_hx"]) & in_fin_y[None, :, None]] = HS
    else:
        ct[layer(zl["cool0"], zl["base1"]) & box(g["cp_hx"], g["cp_hy"])] = CP
    return ct, xc, yc, zc


# ---------------------------------------------------------------- faces (project5, + top-face zones)
def build_faces(ct, cid, nid, box_bc=True):
    """box_bc False (liquid, no air): only y = 0 is a named boundary (symmetry); every other box-edge face is an
    external solid wall.
    zone_key -> (N,6) [v0 v1 v2 v3 c0 c1]; right-hand normal of the listed nodes points INTO c0."""
    zones = {}

    def add(key, arr):
        if arr.shape[0]:
            zones.setdefault(key, []).append(arr)

    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        P = np.pad(ct, pad)
        C = np.pad(cid, pad)
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[axis] = slice(0, -1)
        sl_hi[axis] = slice(1, None)
        L, R = P[tuple(sl_lo)], P[tuple(sl_hi)]
        CL, CR = C[tuple(sl_lo)], C[tuple(sl_hi)]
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

        for zc_ in np.unique(l[same]):
            m = same & (l == zc_)
            add(("interior", int(zc_)), np.column_stack([pos[m], cl[m], cr[m]]))
        pairs = np.unique(np.stack([np.minimum(l[diff], r[diff]), np.maximum(l[diff], r[diff])], 1), axis=0)
        for a, b in pairs:
            m = diff & (np.minimum(l, r) == a) & (np.maximum(l, r) == b)
            add(("wall", int(a), int(b)), np.column_stack([pos[m], cl[m], cr[m]]))

        m = lonly.copy()
        hi_name = {0: "outlet", 1: "side", 2: "top"}[axis]
        sel = m & (I[axis] == ct.shape[axis]) if box_bc else np.zeros(m.shape, dtype=bool)
        add((hi_name,), np.column_stack([pos[sel], cl[sel], np.zeros(sel.sum(), int)]))
        m &= ~sel
        for zc_ in np.unique(l[m]):
            mm = m & (l == zc_)
            key = ("exttop", int(zc_)) if (axis == 2 and int(zc_) in TOP_FACE_ZONES) else ("ext", int(zc_))
            add(key, np.column_stack([pos[mm], cl[mm], np.zeros(mm.sum(), int)]))

        m = ronly.copy()
        lo_name = {0: "inlet", 1: "symmetry", 2: "bottom"}[axis]
        sel = m & (I[axis] == 0) if (box_bc or axis == 1) else np.zeros(m.shape, dtype=bool)
        add((lo_name,), np.column_stack([neg[sel], cr[sel], np.zeros(sel.sum(), int)]))
        m &= ~sel
        for zc_ in np.unique(r[m]):
            mm = m & (r == zc_)
            add(("ext", int(zc_)), np.column_stack([neg[mm], cr[mm], np.zeros(mm.sum(), int)]))
    return {k: np.concatenate(v, axis=0) for k, v in zones.items()}


def zone_name_and_type(key):
    if key[0] == "interior":
        return "interior-" + ZNAME[key[1]], "interior", BC_INTERIOR
    if key[0] == "wall":
        return "wall-%s-%s" % (ZNAME[key[1]], ZNAME[key[2]]), "wall", BC_WALL
    if key[0] == "ext":
        return "wall-ext-" + ZNAME[key[1]], "wall", BC_WALL
    if key[0] == "exttop":
        return "wall-exttop-" + ZNAME[key[1]], "wall", BC_WALL
    if key[0] == "symmetry":
        return "symmetry", "symmetry", BC_SYM
    if key[0] == "inlet":
        return "inlet", "velocity-inlet", BC_VIN
    if key[0] == "outlet":
        return "outlet", "pressure-outlet", BC_POUT
    if key[0] in ("side", "top", "bottom"):
        return key[0], "symmetry", BC_SYM
    raise ValueError(key)


# ---------------------------------------------------------------- writer (project5)
def write_msh(path, x, y, z, ct, faces_by_zone, cell_ranges, title):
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
    nfaces = sum(v.shape[0] for v in faces_by_zone.values())
    with open(path, "w") as f:
        f.write('(0 "%s")\n' % title)
        f.write("(2 3)\n")
        f.write("(10 (0 1 %x 0 3))\n" % nn)
        f.write("(12 (0 1 %x 0))\n" % ncells)
        f.write("(13 (0 1 %x 0))\n" % nfaces)
        f.write("(10 (1 1 %x 1 3)(\n" % nn)
        np.savetxt(f, coords, fmt="%.9g")
        f.write("))\n")
        zid = 2
        zone_decl = []
        for zc_, (first, last) in cell_ranges.items():
            f.write("(12 (%x %x %x 1 4))\n" % (zid, first, last))
            zone_decl.append((zid, ZKIND[zc_], ZNAME[zc_]))
            zid += 1
        fid = 1
        for key, arr in faces_by_zone.items():
            name, ztype, bc = zone_name_and_type(key)
            n = arr.shape[0]
            f.write("(13 (%x %x %x %x 4)(\n" % (zid, fid, fid + n - 1, bc))
            np.savetxt(f, arr, fmt="%x")
            f.write("))\n")
            zone_decl.append((zid, ztype, name))
            zid += 1
            fid += n
        for zid_, ztype, name in zone_decl:
            f.write("(45 (%d %s %s)())\n" % (zid_, ztype, name))
    return nn, ncells, nfaces


def check_topology(faces, ncells):
    """Every cell must appear in exactly 6 faces; every face has c0 > 0; coupled faces have c0 != c1."""
    cnt = np.zeros(ncells + 1, dtype=np.int64)
    for key, arr in faces.items():
        assert (arr[:, 4] > 0).all(), "face with c0 = 0 in %s" % (key,)
        cnt += np.bincount(arr[:, 4], minlength=ncells + 1)
        c1 = arr[:, 5]
        cnt += np.bincount(c1[c1 > 0], minlength=ncells + 1)
        if key[0] in ("interior", "wall") and len(key) > 1 and (c1 > 0).any():
            assert (arr[:, 4] != arr[:, 5]).all(), "degenerate face in %s" % (key,)
    bad = np.nonzero(cnt[1:] != 6)[0]
    assert bad.size == 0, "%d cells with != 6 faces (first %s)" % (bad.size, bad[:5] + 1)
    return True


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cool", default="air", choices=["air", "liquid"])
    ap.add_argument("--lid", default="none", choices=["none", "cu"])
    ap.add_argument("--level", default="coarse", choices=LEVELS.keys())
    ap.add_argument("--pitch", type=float, default=3.0, help="fin pitch, mm (air)")
    ap.add_argument("--fin-t", type=float, default=None, help="fin thickness, mm (air)")
    ap.add_argument("--gpu-t", type=float, default=None, help="GPU die thickness, mm (sets the GPU/HBM height mismatch)")
    ap.add_argument("--tim-t", type=float, default=None, help="TIM thickness over the GPU, mm")
    ap.add_argument("--dx-die", type=float, default=None, help="lateral cell size over the interposer, mm")
    ap.add_argument("--cp-t", type=float, default=None, help="cold-plate base thickness, mm (liquid)")
    ap.add_argument("--check", action="store_true", help="verify face/cell topology before writing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g = dict(GEO)
    if args.fin_t:
        g["fin_t"] = args.fin_t
    if args.gpu_t:
        g["gpu_t"] = args.gpu_t
    if args.tim_t:
        g["tim_t"] = args.tim_t
    g["dx_die"] = args.dx_die
    if args.cp_t:
        g["cp_t"] = args.cp_t
    lv = LEVELS[args.level]
    t0 = time.time()

    x, y, z, fins, gaps, zl, dies, int_hx, int_hy = build_grids(g, lv, args.pitch, args.cool, args.lid)
    assert (np.diff(x) > 1e-9).all() and (np.diff(y) > 1e-9).all() and (np.diff(z) > 1e-9).all(), "non-monotonic grid"
    ct, xc, yc, zc = classify(x, y, z, g, fins, zl, dies, int_hx, int_hy, args.cool, args.lid)
    ni, nj, nk = ct.shape

    cid = np.zeros(ct.shape, dtype=np.int64)
    cell_ranges = {}
    nxt = 1
    for zc_ in sorted(ZNAME):
        m = ct == zc_
        n = int(m.sum())
        if n == 0:
            continue
        cid[m] = np.arange(nxt, nxt + n)
        cell_ranges[zc_] = (nxt, nxt + n - 1)
        nxt += n
    used = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    occ = ct > 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                used[a:a + ni, b:b + nj, c:c + nk] |= occ
    nid = np.zeros(used.shape, dtype=np.int64)
    nid[used] = np.arange(1, used.sum() + 1)

    faces = build_faces(ct, cid, nid, box_bc=(args.cool == "air"))
    if args.check:
        check_topology(faces, nxt - 1)
        print("topology check ok")
    title = "Project 6 2.5D GPU+HBM package, half model, %s cooling, lid %s, %s" % (args.cool, args.lid, args.level)
    nn, ncells, nfaces = write_msh(args.out, x, y, z, ct, faces, cell_ranges, title)

    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    vol_half = {ZNAME[k]: float(vol[ct == k].sum()) * 1e-9 for k in cell_ranges}
    # die centres and top-centre points (m) for the journal's point surfaces
    centres = {}
    for name, (x0, x1, y0, y1) in dies.items():
        ztop = zl["gpu1"] if name.startswith("gpu") else zl["hbm1"]
        centres[name] = dict(x=0.5 * (x0 + x1) * 1e-3, y=0.5 * (y0 + y1) * 1e-3, ztop=ztop * 1e-3,
                             zmid=0.5 * (zl["die0"] + ztop) * 1e-3, footprint_mm=[x1 - x0, y1 - y0])
    n_fins_full = 2 * len(fins) - 1 if fins else 0
    gap_w = args.pitch - g["fin_t"]
    meta = dict(
        cool=args.cool, lid=args.lid, level=args.level, half_model=True, symmetry_plane="y=0",
        pitch_mm=args.pitch, fin_t_mm=g["fin_t"], gap_mm=gap_w, n_fins_full=n_fins_full,
        fin_height_mm=g["fin_h"] if args.cool == "air" else 0.0, base_t_mm=g["base_t"] if args.cool == "air" else g["cp_t"],
        cooler_footprint_mm=[2 * g["hs_hx"], 2 * g["hs_hy"]] if args.cool == "air" else [2 * g["cp_hx"], 2 * g["cp_hy"]],
        cp_top_area_full_m2=(4 * g["cp_hx"] * g["cp_hy"] * 1e-6) if args.cool == "liquid" else 0.0,
        gap_hydraulic_diameter_m=(2 * gap_w * g["fin_h"] / (gap_w + g["fin_h"]) * 1e-3) if args.cool == "air" else None,
        domain_mm=[g["dom_x"], 2 * g["dom_hy"], g["dom_z"]],
        domain_cross_section_full_m2=2 * g["dom_hy"] * g["dom_z"] * 1e-6,
        volumes_full_m3={k: 2 * v for k, v in vol_half.items()},
        gpu_zones=sorted(ZNAME[c] for c in GPU.values() if c in cell_ranges),
        hbmb_zones=sorted(ZNAME[c] for c in HBMB.values() if c in cell_ranges),
        hbmc_zones=sorted(ZNAME[c] for c in HBMC.values() if c in cell_ranges),
        n_gpu_full=4, n_hbm_full=8,
        die_centres_m=centres, interposer_mm=[2 * int_hx, 2 * int_hy], package_mm=[2 * g["sub_hx"], 2 * g["sub_hy"]],
        gpu_t_mm=g["gpu_t"], hbm_t_mm=g["hbmb_t"] + g["hbmc_t"], hbmb_t_mm=g["hbmb_t"], hbmc_t_mm=g["hbmc_t"],
        tim_t_gpu_mm=zl["tim1"] - zl["gpu1"], tim_t_hbm_mm=zl["tim1"] - zl["hbm1"],
        z_levels_mm=zl, cx_m=g["cx"] * 1e-3, cooler_x_range_mm=[g["cx"] - (g["hs_hx"] if args.cool == "air" else g["cp_hx"]), g["cx"] + (g["hs_hx"] if args.cool == "air" else g["cp_hx"])],
        min_dy_gap_mm=float(min(dy[(yc > gaps[0][0]) & (yc < gaps[0][1])])) if gaps else None,
        nodes=nn, cells=ncells, faces=nfaces,
        cells_per_zone={ZNAME[k]: v[1] - v[0] + 1 for k, v in cell_ranges.items()},
        faces_per_zone={zone_name_and_type(k)[0]: int(v.shape[0]) for k, v in faces.items()},
        grid=dict(ni=ni, nj=nj, nk=nk), seconds=round(time.time() - t0, 1),
    )
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: meta[k] for k in ("cool", "lid", "level", "cells", "faces", "cells_per_zone", "faces_per_zone", "tim_t_gpu_mm", "tim_t_hbm_mm", "interposer_mm", "grid", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
