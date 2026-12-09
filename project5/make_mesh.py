#!/usr/bin/env python3
"""
make_mesh.py -- Project 2, air-cooled heatsink on a flip-chip BGA package. Block-Cartesian hex
mesh written directly in Fluent ASCII .msh format (same writer approach as project1/make_mesh.py).

Half model: symmetry plane at y = 0 through the package centre (a fin is centred on y = 0).
Flow along +x, gravity along -z. Dimensions in this file are mm; the .msh is in metres.

Stack (z up), everything centred on x = cx, y = 0:
  air     0 .. dom_z                           (fluid; the whole box minus the solids below)
  pcb     pcb_z0 .. +1.6      100 x 100        orthotropic, k from copper fraction (hs_case.py)
  sub     .. +1.0             35 x 35          organic substrate, orthotropic 25 / 0.5
  die     .. +0.3             12 x 12          silicon, 65 W volumetric source
  tim1    .. +0.1             12 x 12          k = 3
  lid     cup: 2 mm side walls from the substrate top up to the die/TIM1 top, then a 1.5 mm
          plate 30 x 30                        copper (nickel-plated IHS)
  cavity  inside the lid walls, around die+TIM1 (still air modelled as a solid, k = 0.026)
  tim2    .. +0.15            30 x 30          k = 3 (swept 1 / 3 / 6)
  gap     the 0.15 mm layer under the heatsink base outside the TIM2 footprint (still air solid)
  hs      base 60 x 60 x 5 + extruded fins along x, height 40, thickness fin_t, pitch --pitch
          aluminium 6063

Face zones: symmetry (y = 0); far-field faces inlet (x = 0), outlet (x = dom_x), side (y = dom_hy),
bottom (z = 0), top (z = dom_z). With --bc forced: inlet = velocity-inlet, outlet = pressure-outlet,
side/bottom/top = symmetry. With --bc natural: all five = pressure-outlet (openings).
Two-sided coupled walls wall-<a>-<b> between every pair of touching zones; interior-<zone>.

Usage: python3 make_mesh.py --level medium --pitch 3 --bc forced --out mesh/hs_p3_medium_forced.msh
       (also writes <out>.json with dimensions, counts, die power density, fin geometry)
"""
import argparse
import json
import math
import time

import numpy as np

# ---------------------------------------------------------------- geometry (mm)
GEO = dict(
    dom_x=300.0, dom_hy=100.0, dom_z=200.0,
    cx=150.0,
    pcb_hx=50.0, pcb_hy=50.0, pcb_t=1.6, pcb_z0=50.0,
    sub_hx=17.5, sub_hy=17.5, sub_t=1.0,
    die_hx=6.0, die_hy=6.0, die_t=0.3,
    tim1_t=0.1,
    lid_hx=15.0, lid_hy=15.0, lid_t=1.5, lid_wall=2.0,
    tim2_t=0.15,
    hs_hx=30.0, hs_hy=30.0, base_t=5.0, fin_h=40.0, fin_t=1.0,
    die_power_W=65.0,
    beta=1.2,                       # tanh clustering toward fin walls across a gap (0 = uniform)
    hot_frac=0.2,                   # hotspot area fraction of the die (Project 5)
    delam_t=0.0,                    # extra air layer between TIM1 and lid (delamination), mm
    dx_die=None,                    # lateral spacing over the die footprint (None = level dx_pkg)
)

# ---------------------------------------------------------------- mesh levels
# n_gap: cells across a fin gap; n_fin: cells across a full fin; dx_*: target spacings (mm);
# nz_*: cells through layers; dz_fin: spacing along fin height; first-cell sizes for stretching.
LEVELS = {
    "coarse": dict(n_gap=3, n_fin=1, dx_pkg=2.0, dx_near=4.0, dx_far0=4.0, dy_far0=3.0,
                   nz_below=6, nz_pcb=2, nz_sub=2, nz_die=2, nz_tim=1, nz_lid=2, nz_base=3,
                   dz_fin=3.0, nz_above=10, dz_above0=3.0, dz_below0=3.0),
    "medium": dict(n_gap=4, n_fin=2, dx_pkg=1.0, dx_near=2.0, dx_far0=2.0, dy_far0=2.0,
                   nz_below=9, nz_pcb=3, nz_sub=3, nz_die=3, nz_tim=2, nz_lid=3, nz_base=4,
                   dz_fin=2.0, nz_above=16, dz_above0=2.0, dz_below0=2.0),
    "fine":   dict(n_gap=6, n_fin=3, dx_pkg=0.67, dx_near=1.33, dx_far0=1.33, dy_far0=1.33,
                   nz_below=13, nz_pcb=4, nz_sub=4, nz_die=4, nz_tim=3, nz_lid=4, nz_base=6,
                   dz_fin=1.33, nz_above=24, dz_above0=1.33, dz_below0=1.33),
    "xfine":  dict(n_gap=9, n_fin=4, dx_pkg=0.45, dx_near=0.9, dx_far0=0.9, dy_far0=0.9,
                   nz_below=20, nz_pcb=6, nz_sub=6, nz_die=6, nz_tim=4, nz_lid=6, nz_base=9,
                   dz_fin=0.9, nz_above=36, dz_above0=0.9, dz_below0=0.9),
}

# zone codes (Project 5 adds DIEH = hotspot part of the die, TVOID = air-filled part of TIM1)
VOID, AIR, PCB, SUB, DIE, TIM1, LID, CAVITY, TIM2, GAP, HS, DIEH, TVOID = range(13)
ZNAME = {AIR: "air", PCB: "pcb", SUB: "sub", DIE: "die", TIM1: "tim1", LID: "lid",
         CAVITY: "cavity", TIM2: "tim2", GAP: "gap", HS: "hs", DIEH: "dieh", TVOID: "tvoid"}
ZKIND = {k: ("fluid" if k == AIR else "solid") for k in ZNAME}
ZORDER = [AIR, PCB, SUB, DIE, DIEH, TIM1, TVOID, LID, CAVITY, TIM2, GAP, HS]

BC_INTERIOR, BC_WALL, BC_POUT, BC_SYM, BC_VIN = 2, 3, 5, 7, 10


# ---------------------------------------------------------------- 1-D grid helpers
def graded(a, b, n, beta):
    s = np.linspace(0.0, 1.0, n + 1)
    t = s if beta <= 0 else 0.5 * (1.0 + np.tanh(beta * (2.0 * s - 1.0)) / np.tanh(beta))
    return a + (b - a) * t


def stretched(a, b, h0, n, fine_end):
    """n cells on [a,b] with geometric growth away from the fine end (first cell ~h0)."""
    L = b - a
    if n <= 1 or h0 * n >= L:
        return np.linspace(a, b, max(n, 1) + 1)
    lo, hi = 1.0, 3.0
    for _ in range(80):                               # bisection on the growth ratio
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


def fin_layout(g, pitch):
    """Fin centres at k*pitch, k = 0..K, kept fully inside the half base [0, hs_hy]."""
    t = g["fin_t"]
    centres = []
    k = 0
    while k * pitch + t / 2 <= g["hs_hy"] + 1e-6:
        centres.append(k * pitch)
        k += 1
    fins = [(max(0.0, c - t / 2), c + t / 2) for c in centres]      # y intervals (half model)
    gaps = [(fins[i][1], fins[i + 1][0]) for i in range(len(fins) - 1)]
    return fins, gaps


def build_grids(g, lv, pitch):
    fins, gaps = fin_layout(g, pitch)
    gap_w = pitch - g["fin_t"]
    tol = 0.2 * min(gap_w / lv["n_gap"], g["fin_t"] / max(lv["n_fin"], 1), lv["dx_pkg"])
    cx = g["cx"]

    # ---- x: package/heatsink region cells dx_pkg, near region dx_near, stretched far field
    x_pkg = [cx - g["hs_hx"], cx - g["sub_hx"], cx - g["lid_hx"], cx - g["lid_hx"] + g["lid_wall"],
             cx - g["die_hx"], cx + g["die_hx"], cx + g["lid_hx"] - g["lid_wall"], cx + g["lid_hx"],
             cx + g["sub_hx"], cx + g["hs_hx"]] + [cx + sgn * b for b in g.get("mask_breaks", []) for sgn in (-1, 1)]
    x_near = [cx - g["pcb_hx"], cx + g["pcb_hx"]]
    xb_mid = merge_breaks(x_pkg + x_near, tol)
    x = [0.0]
    x.extend(stretched(0.0, xb_mid[0], lv["dx_far0"], max(2, int(round(math.log((xb_mid[0]) / lv["dx_far0"] * 0.3 + 1) / math.log(1.15)))), "hi")[1:].tolist())
    for a, b in zip(xb_mid[:-1], xb_mid[1:]):
        m = 0.5 * (a + b)
        h = lv["dx_pkg"] if (cx - g["hs_hx"] - 1e-9 <= m <= cx + g["hs_hx"] + 1e-9) else lv["dx_near"]
        if g.get("dx_die") and abs(m - cx) < g["die_hx"]:
            h = g["dx_die"]
        n = max(1, int(round((b - a) / h)))
        x.extend(np.linspace(a, b, n + 1)[1:].tolist())
    x.extend(stretched(xb_mid[-1], g["dom_x"], lv["dx_far0"], max(2, int(round(math.log((g["dom_x"] - xb_mid[-1]) / lv["dx_far0"] * 0.3 + 1) / math.log(1.15)))), "lo")[1:].tolist())
    x = np.array(x)

    # ---- y (half): fin lattice + package edges inside [0, hs_hy]; rim to pcb_hy; stretched beyond
    yreq = [0.0, g["die_hy"], g["lid_hy"] - g["lid_wall"], g["lid_hy"], g["sub_hy"], g["hs_hy"], g["pcb_hy"]] + [b for b in g.get("mask_breaks", []) if b > 0]
    for a, b in fins:
        yreq += [a, b]
    yb = merge_breaks(yreq, tol)
    y = [0.0]
    for a, b in zip(yb[:-1], yb[1:]):
        m = 0.5 * (a + b)
        if m < g["hs_hy"]:
            in_fin = any(fa - 1e-9 <= a and b <= fb + 1e-9 for fa, fb in fins)
            whole_gap = any(abs(a - ga) < 1e-9 and abs(b - gb) < 1e-9 for ga, gb in gaps)
            in_gap = any(ga - 1e-9 <= a and b <= gb + 1e-9 for ga, gb in gaps)
            if in_fin:
                nf = lv["n_fin"] if (b - a) > 0.75 * g["fin_t"] else max(1, lv["n_fin"] // 2)
                y.extend(np.linspace(a, b, nf + 1)[1:].tolist())
            elif in_gap or (b - a) < 1.5 * gap_w:
                h = gap_w / lv["n_gap"]
                n = max(1, int(round((b - a) / h)))
                y.extend(graded(a, b, n, g["beta"] if whole_gap else 0.0)[1:].tolist())
            else:
                h = g["dx_die"] if (g.get("dx_die") and m < g["die_hy"]) else lv["dx_pkg"]
                n = max(1, int(round((b - a) / h)))
                y.extend(np.linspace(a, b, n + 1)[1:].tolist())
        else:
            n = max(1, int(round((b - a) / lv["dx_near"])))
            y.extend(np.linspace(a, b, n + 1)[1:].tolist())
    n_far = max(3, int(round(math.log((g["dom_hy"] - yb[-1]) / lv["dy_far0"] * 0.3 + 1) / math.log(1.15))))
    y.extend(stretched(yb[-1], g["dom_hy"], lv["dy_far0"], n_far, "lo")[1:].tolist())
    y = np.array(y)

    # ---- z
    z0 = g["pcb_z0"]
    z1 = z0 + g["pcb_t"]            # pcb top / substrate bottom
    z2 = z1 + g["sub_t"]            # substrate top: die, lid walls, cavity start
    z3 = z2 + g["die_t"]            # die top / tim1 bottom
    z3d = z3 + g["tim1_t"]          # tim1 top (= lid bottom unless delaminated)
    z4 = z3d + g["delam_t"]         # lid plate bottom
    z5 = z4 + g["lid_t"]            # lid top / tim2 bottom
    z6 = z5 + g["tim2_t"]           # tim2 top / heatsink base bottom
    z7 = z6 + g["base_t"]           # base top / fin bottom
    z8 = z7 + g["fin_h"]            # fin top
    z = stretched(0.0, z0, lv["dz_below0"], lv["nz_below"], "hi").tolist()
    for a, b, n in ((z0, z1, lv["nz_pcb"]), (z1, z2, lv["nz_sub"]), (z2, z3, lv["nz_die"]),
                    (z3, z3d, lv["nz_tim"]), (z3d, z4, lv["nz_tim"] if g["delam_t"] > 0 else 0), (z4, z5, lv["nz_lid"]), (z5, z6, lv["nz_tim"]),
                    (z6, z7, lv["nz_base"])):
        if n == 0:
            continue
        z.extend(np.linspace(a, b, n + 1)[1:].tolist())
    nfin = max(2, int(round(g["fin_h"] / lv["dz_fin"])))
    z.extend(np.linspace(z7, z8, nfin + 1)[1:].tolist())
    z.extend(stretched(z8, g["dom_z"], lv["dz_above0"], lv["nz_above"], "lo")[1:].tolist())
    z = np.array(z)
    zl = dict(z0=z0, z1=z1, z2=z2, z3=z3, z3d=z3d, z4=z4, z5=z5, z6=z6, z7=z7, z8=z8)
    return x, y, z, fins, gaps, zl


# ---------------------------------------------------------------- cell classification
def classify(x, y, z, g, fins, zl):
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    zc = 0.5 * (z[:-1] + z[1:])
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    cx = g["cx"]
    ct = np.full(X.shape, AIR, dtype=np.int8)

    def box(hx, hy):
        return (np.abs(X - cx) < hx) & (Y < hy)

    in_pcb, in_sub, in_die, in_lid, in_hs = box(g["pcb_hx"], g["pcb_hy"]), box(g["sub_hx"], g["sub_hy"]), \
        box(g["die_hx"], g["die_hy"]), box(g["lid_hx"], g["lid_hy"]), box(g["hs_hx"], g["hs_hy"])
    import math
    in_lid_inner = box(g["lid_hx"] - g["lid_wall"], g["lid_hy"] - g["lid_wall"])

    def layer(a, b):
        return (Z > a) & (Z < b)

    ct[layer(zl["z0"], zl["z1"]) & in_pcb] = PCB
    ct[layer(zl["z1"], zl["z2"]) & in_sub] = SUB
    cav = layer(zl["z2"], zl["z4"])
    ct[cav & in_lid] = LID                       # lid side walls ...
    ct[cav & in_lid_inner] = CAVITY              # ... enclosing still air ...
    ct[layer(zl["z2"], zl["z3"]) & in_die] = DIE # ... around die + TIM1
    if g.get("hotspot"):
        hh = g["die_hx"] * math.sqrt(g["hot_frac"])
        ct[layer(zl["z2"], zl["z3"]) & box(hh, hh)] = DIEH
    ct[layer(zl["z3"], zl["z3d"]) & in_die] = TIM1
    if g["delam_t"] > 0:
        ct[layer(zl["z3d"], zl["z4"]) & in_die] = TVOID
    mask = g.get("mask")
    if mask:
        kind, frac = mask[0], mask[1]
        dh = g["die_hx"]
        tim = layer(zl["z3"], zl["z3d"]) & in_die
        if kind == "centre":
            a = dh * math.sqrt(frac)
            ct[tim & box(a, a)] = TVOID
        elif kind == "edge":
            b = dh * math.sqrt(1 - frac)
            ct[tim & ~box(b, b)] = TVOID
        elif kind == "corner":
            c = dh * math.sqrt(frac)
            ct[tim & (np.abs(X - cx) > dh - c) & (Y > dh - c)] = TVOID
        elif kind == "random":
            rng = np.random.default_rng(int(mask[2]) if len(mask) > 2 else 0)
            nb = int(round(2 * dh))                    # 1 mm blobs over the full die (2 dh x 2 dh)
            blobs = rng.random((nb, nb)) < frac
            bi = np.clip(((X - cx + dh) // 1.0).astype(int), 0, nb - 1)
            bj = np.clip(((Y + dh) // 1.0).astype(int), 0, nb - 1)   # half model: y >= 0 rows of the full lattice
            ct[tim & blobs[bi, bj]] = TVOID
    ct[layer(zl["z4"], zl["z5"]) & in_lid] = LID
    ct[layer(zl["z5"], zl["z6"]) & in_hs] = GAP
    ct[layer(zl["z5"], zl["z6"]) & in_lid] = TIM2
    ct[layer(zl["z6"], zl["z7"]) & in_hs] = HS
    in_fin_y = np.zeros(yc.shape, dtype=bool)
    for a, b in fins:
        in_fin_y |= (yc > a) & (yc < b)
    ct[layer(zl["z7"], zl["z8"]) & (np.abs(X - cx) < g["hs_hx"]) & in_fin_y[None, :, None]] = HS
    return ct, xc, yc, zc


# ---------------------------------------------------------------- faces
def build_faces(ct, cid, nid, bc_mode):
    """zone_key -> (N,6) [v0 v1 v2 v3 c0 c1]; right-hand normal of the listed nodes points INTO c0."""
    ni, nj, nk = ct.shape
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
        pos = np.stack([n00, n01, n11, n10], axis=1)     # c0 on low side
        neg = np.stack([n00, n10, n11, n01], axis=1)     # c0 on high side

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

        # boundary faces with the cell on the low side (+normal side of the box)
        m = lonly.copy()
        hi_name = {0: "outlet", 1: "side", 2: "top"}[axis]
        sel = m & (I[axis] == ct.shape[axis])
        add((hi_name,), np.column_stack([pos[sel], cl[sel], np.zeros(sel.sum(), int)]))
        m &= ~sel
        for zc_ in np.unique(l[m]):
            mm = m & (l == zc_)
            add(("ext", int(zc_)), np.column_stack([pos[mm], cl[mm], np.zeros(mm.sum(), int)]))

        # boundary faces with the cell on the high side
        m = ronly.copy()
        lo_name = {0: "inlet", 1: "symmetry", 2: "bottom"}[axis]
        sel = m & (I[axis] == 0)
        add((lo_name,), np.column_stack([neg[sel], cr[sel], np.zeros(sel.sum(), int)]))
        m &= ~sel
        for zc_ in np.unique(r[m]):
            mm = m & (r == zc_)
            add(("ext", int(zc_)), np.column_stack([neg[mm], cr[mm], np.zeros(mm.sum(), int)]))
    return {k: np.concatenate(v, axis=0) for k, v in zones.items()}


def zone_name_and_type(key, bc_mode):
    if key[0] == "interior":
        return "interior-" + ZNAME[key[1]], "interior", BC_INTERIOR
    if key[0] == "wall":
        return "wall-%s-%s" % (ZNAME[key[1]], ZNAME[key[2]]), "wall", BC_WALL
    if key[0] == "ext":
        return "wall-ext-" + ZNAME[key[1]], "wall", BC_WALL
    if key[0] == "symmetry":
        return "symmetry", "symmetry", BC_SYM
    if key[0] == "inlet":
        return ("inlet", "velocity-inlet", BC_VIN) if bc_mode == "forced" else ("inlet", "pressure-outlet", BC_POUT)
    if key[0] == "outlet":
        return "outlet", "pressure-outlet", BC_POUT
    if key[0] in ("side", "top", "bottom"):
        return (key[0], "symmetry", BC_SYM) if bc_mode == "forced" else (key[0], "pressure-outlet", BC_POUT)
    raise ValueError(key)


# ---------------------------------------------------------------- writer
def write_msh(path, x, y, z, ct, faces_by_zone, cell_ranges, bc_mode, title):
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
            name, ztype, bc = zone_name_and_type(key, bc_mode)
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


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="medium", choices=LEVELS.keys())
    ap.add_argument("--pitch", type=float, default=3.0, help="fin pitch, mm")
    ap.add_argument("--fin-t", type=float, default=None, help="fin thickness, mm (default %.2f)" % GEO["fin_t"])
    ap.add_argument("--bc", default="forced", choices=["forced", "natural"])
    ap.add_argument("--tim1-t", type=float, default=None, help="TIM1 bond-line thickness, mm")
    ap.add_argument("--dx-die", type=float, default=None, help="lateral cell size over the die footprint, mm")
    ap.add_argument("--hotspot", action="store_true", help="split the die into die + dieh (centre, hot_frac of the area)")
    ap.add_argument("--delam", type=float, default=0.0, help="air layer between TIM1 and lid, mm")
    ap.add_argument("--mask", default="none", help="TIM1 void pattern: none | centre:f | edge:f | corner:f | random:f:seed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g = dict(GEO)
    if args.fin_t:
        g["fin_t"] = args.fin_t
    if args.tim1_t:
        g["tim1_t"] = args.tim1_t
    g["dx_die"] = args.dx_die
    g["hotspot"] = args.hotspot
    g["delam_t"] = args.delam
    g["mask"] = None
    mb = []
    if args.hotspot:
        mb.append(g["die_hx"] * math.sqrt(g["hot_frac"]))
    if args.mask != "none":
        parts = args.mask.split(":")
        g["mask"] = (parts[0], float(parts[1])) + tuple(parts[2:])
        f = float(parts[1])
        if parts[0] == "centre":
            mb.append(g["die_hx"] * math.sqrt(f))
        elif parts[0] == "edge":
            mb.append(g["die_hx"] * math.sqrt(1 - f))
        elif parts[0] == "corner":
            mb.append(g["die_hx"] - g["die_hx"] * math.sqrt(f))
        elif parts[0] == "random":
            mb += [abs(float(k) - g["die_hx"]) for k in range(1, int(2 * g["die_hx"]))]
    g["mask_breaks"] = mb
    lv = LEVELS[args.level]
    t0 = time.time()

    x, y, z, fins, gaps, zl = build_grids(g, lv, args.pitch)
    ct, xc, yc, zc = classify(x, y, z, g, fins, zl)
    ni, nj, nk = ct.shape

    cid = np.zeros(ct.shape, dtype=np.int64)
    cell_ranges = {}
    nxt = 1
    for zc_ in ZORDER:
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

    faces = build_faces(ct, cid, nid, args.bc)
    title = "Project 2 heatsink on package, half model, pitch %g mm, %s, %s bc" % (args.pitch, args.level, args.bc)
    nn, ncells, nfaces = write_msh(args.out, x, y, z, ct, faces, cell_ranges, args.bc, title)

    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    die_vol_half = float(vol[ct == DIE].sum()) * 1e-9
    dieh_vol_half = float(vol[ct == DIEH].sum()) * 1e-9
    tim1_vol_half = float(vol[ct == TIM1].sum()) * 1e-9
    Zc = np.meshgrid(xc, yc, zc, indexing="ij")[2]
    tvoid_vol_half = float(vol[(ct == TVOID) & (Zc < zl["z3d"] + 1e-9)].sum()) * 1e-9
    n_fins_full = 2 * len(fins) - 1
    gap_w = args.pitch - g["fin_t"]
    fin_area_full = n_fins_full * 2 * (2 * g["hs_hx"]) * g["fin_h"] * 1e-6          # both faces, m2
    base_top_exposed = (2 * g["hs_hx"]) * (2 * g["hs_hy"]) * 1e-6 - n_fins_full * (2 * g["hs_hx"]) * g["fin_t"] * 1e-6
    frontal_open = (2 * g["hs_hy"] - n_fins_full * g["fin_t"]) * g["fin_h"] * 1e-6
    meta = dict(
        level=args.level, bc=args.bc, pitch_mm=args.pitch, fin_t_mm=g["fin_t"], gap_mm=gap_w,
        n_fins_full=n_fins_full, fin_height_mm=g["fin_h"], base_t_mm=g["base_t"],
        hs_footprint_mm=[2 * g["hs_hx"], 2 * g["hs_hy"]],
        fin_area_full_m2=fin_area_full, base_top_exposed_m2=base_top_exposed,
        hs_frontal_open_area_full_m2=frontal_open,
        gap_hydraulic_diameter_m=2 * gap_w * g["fin_h"] / (gap_w + g["fin_h"]) * 1e-3,
        die_volume_full_m3=2 * die_vol_half, dieh_volume_full_m3=2 * dieh_vol_half, die_power_full_W=g["die_power_W"],
        source_W_m3=g["die_power_W"] / (2 * (die_vol_half + dieh_vol_half)),
        tim1_t_mm=g["tim1_t"], delam_t_mm=g["delam_t"], hotspot=bool(g.get("hotspot")), hot_frac=g["hot_frac"],
        mask=args.mask, void_fraction_actual=(tvoid_vol_half / (tim1_vol_half + tvoid_vol_half)) if (tim1_vol_half + tvoid_vol_half) > 0 else 0.0,
        dx_die_mm=g["dx_die"],
        domain_mm=[g["dom_x"], 2 * g["dom_hy"], g["dom_z"]],
        domain_cross_section_full_m2=2 * g["dom_hy"] * g["dom_z"] * 1e-6,
        lid_top_centre_m=[g["cx"] * 1e-3, 0.0, zl["z5"] * 1e-3],
        z_levels_mm=zl, hs_x_range_mm=[g["cx"] - g["hs_hx"], g["cx"] + g["hs_hx"]],
        min_dy_gap_mm=float(min(dy[(yc > gaps[0][0]) & (yc < gaps[0][1])])) if gaps else None,
        nodes=nn, cells=ncells, faces=nfaces,
        cells_per_zone={ZNAME[k]: v[1] - v[0] + 1 for k, v in cell_ranges.items()},
        faces_per_zone={zone_name_and_type(k, args.bc)[0]: int(v.shape[0]) for k, v in faces.items()},
        grid=dict(ni=ni, nj=nj, nk=nk), seconds=round(time.time() - t0, 1),
    )
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
