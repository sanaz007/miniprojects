#!/usr/bin/env python3
"""
make_mesh.py -- Project 1 cold plate: block-Cartesian hex mesh written directly in
Fluent ASCII .msh format (no SpaceClaim / Fluent Meshing needed, fully scriptable).

Half model: symmetry plane at x = 0 (through the centre channel). Flow is along +/-y,
so no symmetry in y. Coordinates in the file are metres.

Stack (z, bottom -> top), all centred on x = 0, y = 0:
  die     0.0 -> 0.5 mm   25 x 25 footprint (half: x in [0,12.5])   silicon, 700 W source
  tim1    0.5 -> 0.6 mm   same footprint                             k = 5
  ihs     0.6 -> 2.6 mm   45 x 45                                     copper
  tim2    2.6 -> 2.7 mm   45 x 45                                     k = 5
  plate   2.7 -> 10.7 mm  60 x 60 copper cold plate = base (3) + channel layer (3) + lid (2)
     channel layer 5.7 -> 8.7 mm holds the fluid: parallel channels along y in the 45 x 45
     field, inlet plenum at y in [22.5, 28.5], outlet plenum at y in [-28.5, -22.5],
     inlet / outlet stubs through the lid over x in [0, ~4] (rectangular stand-in for the
     8 mm ID pipes; half-area ~24 mm^2 vs 25.1 mm^2 for a half pipe), extended `stub_ext` mm
     above the lid as fluid-only ducts (adiabatic walls) so the inlet/outlet faces are away
     from the plenum turn (v2 used 10 mm: still ~9 % reversed-flow area at the outlet; v3 = 30 mm).
  v2 also grades cells toward the channel walls (tanh stretching across channel width and
  depth) and snaps the die / stub edges onto existing channel edges so no channel is split.

Zones written:  cell: fluid, die, tim1, ihs, tim2, plate
                face: symmetry, inlet (velocity-inlet), outlet (pressure-outlet),
                      wall-<a>-<b> two-sided coupled walls between zones,
                      wall-ext-<zone> external adiabatic walls, interior-<zone>.

Usage:  python3 make_mesh.py --level medium --w 0.5 --out mesh/cp_w0.5_medium.msh
        (also writes <out>.json with the actual dimensions and counts)
"""
import argparse
import json
import sys
import time

import numpy as np

# ---------------------------------------------------------------- geometry (mm)
GEO = dict(
    die_hx=12.5, die_hy=12.5,          # half widths
    ihs_hx=22.5, ihs_hy=22.5,
    plate_hx=30.0, plate_hy=30.0,
    field_hx=22.5, field_hy=22.5,      # channel field
    plenum_len=6.0,                    # plenum length in y beyond the field
    stub_hx=4.0,                       # inlet/outlet stub half width in x (snapped to a channel edge)
    stub_ext=30.0,                     # duct extension above the lid, mm (fluid only); 10 mm left a recirculation bubble on the outlet face
    beta=1.5,                          # tanh wall-normal grading strength in channels (0 = uniform)
    z_die=0.5, z_tim1=0.1, z_ihs=2.0, z_tim2=0.1, z_base=3.0, z_ch=3.0, z_lid=2.0,
    fin_frac=0.375,                    # fin width / pitch  (0.3 / 0.8 baseline)
)

# ---------------------------------------------------------------- mesh levels
# nx_ch: cells across a channel; nx_fin: cells across a fin; dy_*: target spacing (mm);
# nz_*: cells through each layer; dx_rim: spacing in the solid rim outside the field.
LEVELS = {
    "coarse": dict(nx_ch=4, nx_fin=2, dy_ch=1.0, dy_pl=0.75, dx_rim=1.5,
                   nz_die=2, nz_tim=1, nz_ihs=3, nz_base=3, nz_ch=6, nz_lid=2, nz_ext=15),
    "medium": dict(nx_ch=6, nx_fin=3, dy_ch=0.6, dy_pl=0.5, dx_rim=1.0,
                   nz_die=3, nz_tim=2, nz_ihs=5, nz_base=5, nz_ch=10, nz_lid=3, nz_ext=25),
    "fine":   dict(nx_ch=9, nx_fin=4, dy_ch=0.4, dy_pl=0.35, dx_rim=0.75,
                   nz_die=4, nz_tim=2, nz_ihs=8, nz_base=8, nz_ch=15, nz_lid=4, nz_ext=35),
    "xfine":  dict(nx_ch=13, nx_fin=6, dy_ch=0.27, dy_pl=0.25, dx_rim=0.5,
                   nz_die=6, nz_tim=3, nz_ihs=12, nz_base=12, nz_ch=22, nz_lid=6, nz_ext=50),
}

# zone codes
VOID, FLUID, DIE, TIM1, IHS, TIM2, PLATE = 0, 1, 2, 3, 4, 5, 6
ZNAME = {FLUID: "fluid", DIE: "die", TIM1: "tim1", IHS: "ihs", TIM2: "tim2", PLATE: "plate"}
ZKIND = {FLUID: "fluid", DIE: "solid", TIM1: "solid", IHS: "solid", TIM2: "solid", PLATE: "solid"}

# Fluent boundary-condition type codes for the (13 ...) face sections
BC_INTERIOR, BC_WALL, BC_POUT, BC_SYM, BC_VIN = 2, 3, 5, 7, 10


# ---------------------------------------------------------------- 1-D grids
def channel_edges(w, fin, field_hx):
    """Channel [a,b] intervals along +x. Half channel centred on x=0, then fin, channel, ...
    Stops so that at least one fin width of copper remains before the field edge."""
    ch = [(0.0, w / 2)]
    x = w / 2
    while True:
        a = x + fin
        b = a + w
        if b + fin > field_hx + 1e-9:
            break
        ch.append((a, b))
        x = b
    return ch


def graded(a, b, n, beta):
    """n cells on [a,b], clustered toward both ends with tanh stretching (beta=0 -> uniform)."""
    sgrid = np.linspace(0.0, 1.0, n + 1)
    if beta <= 0:
        t = sgrid
    else:
        t = 0.5 * (1.0 + np.tanh(beta * (2.0 * sgrid - 1.0)) / np.tanh(beta))
    return a + (b - a) * t


def subdivide(breaks, spec_func):
    """breaks: sorted array of required grid lines. spec_func(midpoint) -> (h, beta): each
    interval gets max(1, round(len/h)) cells, graded toward both ends with tanh(beta)."""
    pts = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        h, beta = spec_func(0.5 * (a + b))
        n = max(1, int(round((b - a) / h)))
        pts.extend(graded(a, b, n, beta)[1:].tolist())
    return np.array(pts)


def merge_breaks(required, tol):
    """Sort/unique required grid lines, merging any two closer than tol (keeps the first)."""
    req = np.sort(np.array(required, dtype=float))
    out = [req[0]]
    for v in req[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return np.array(out)


def snap_to_channel_edge(p, chans):
    """If p lies strictly inside a channel, move it to the nearer channel edge."""
    for a, b in chans:
        if a < p < b:
            return a if (p - a) <= (b - p) else b
    return p


def build_grids(g, lv, w):
    fin = w * g["fin_frac"] / (1 - g["fin_frac"])   # fin width for the given channel width
    pitch = w + fin
    chans = channel_edges(w, fin, g["field_hx"])
    tol = 0.25 * min(w / lv["nx_ch"], fin / lv["nx_fin"])
    g = dict(g)
    g["die_hx"] = snap_to_channel_edge(g["die_hx"], chans)
    g["stub_hx"] = snap_to_channel_edge(g["stub_hx"], chans)
    beta = g["beta"]

    # ---- x
    xb = [0.0, g["plate_hx"], g["field_hx"], g["die_hx"], g["ihs_hx"], g["stub_hx"]]
    for a, b in chans:
        xb += [a, b]
    xb = merge_breaks(xb, tol)

    def hx(xm):
        for a, b in chans:
            if a <= xm <= b:
                return w / lv["nx_ch"], beta
        if xm < g["field_hx"]:
            return fin / lv["nx_fin"], 0.0
        return lv["dx_rim"], 0.0

    x = subdivide(xb, hx)

    # ---- y (full length, flow direction)
    fh, ph = g["field_hy"], g["field_hy"] + g["plenum_len"]
    yb = [-g["plate_hy"], -ph, -fh, -g["die_hy"], -g["ihs_hy"], 0.0,
          g["ihs_hy"], g["die_hy"], fh, ph, g["plate_hy"]]
    yb = merge_breaks(yb, tol)

    def hy(ym):
        a = abs(ym)
        if a < fh:
            return lv["dy_ch"], 0.0
        return lv["dy_pl"], 0.0

    y = subdivide(yb, hy)

    # ---- z
    z0 = 0.0
    z1 = z0 + g["z_die"]
    z2 = z1 + g["z_tim1"]
    z3 = z2 + g["z_ihs"]
    z4 = z3 + g["z_tim2"]
    z5 = z4 + g["z_base"]
    z6 = z5 + g["z_ch"]
    z7 = z6 + g["z_lid"]
    z8 = z7 + g["stub_ext"]
    zb = np.array([z0, z1, z2, z3, z4, z5, z6, z7, z8])
    nz = [lv["nz_die"], lv["nz_tim"], lv["nz_ihs"], lv["nz_tim"], lv["nz_base"], lv["nz_ch"], lv["nz_lid"], lv["nz_ext"]]
    betas = [0, 0, 0, 0, 0, beta, 0, 0]
    z = [z0]
    for (a, b), n, bt in zip(zip(zb[:-1], zb[1:]), nz, betas):
        z.extend(graded(a, b, n, bt)[1:].tolist())
    z = np.array(z)
    zl = dict(z1=z1, z2=z2, z3=z3, z4=z4, z5=z5, z6=z6, z7=z7, z8=z8)
    return x, y, z, chans, fin, pitch, zl, g


# ---------------------------------------------------------------- cell classification
def classify(x, y, z, g, chans, zl):
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])
    zc = 0.5 * (z[:-1] + z[1:])
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")
    ct = np.zeros(X.shape, dtype=np.int8)

    in_die = (X < g["die_hx"]) & (np.abs(Y) < g["die_hy"])
    in_ihs = (X < g["ihs_hx"]) & (np.abs(Y) < g["ihs_hy"])
    ct[(Z < zl["z1"]) & in_die] = DIE
    ct[(Z > zl["z1"]) & (Z < zl["z2"]) & in_die] = TIM1
    ct[(Z > zl["z2"]) & (Z < zl["z3"]) & in_ihs] = IHS
    ct[(Z > zl["z3"]) & (Z < zl["z4"]) & in_ihs] = TIM2
    ct[(Z > zl["z4"]) & (Z < zl["z7"])] = PLATE          # whole plate footprint

    in_ch_x = np.zeros(xc.shape, dtype=bool)
    for a, b in chans:
        in_ch_x |= (xc > a) & (xc < b)
    layer = (Z > zl["z5"]) & (Z < zl["z6"])
    fh, ph = g["field_hy"], g["field_hy"] + g["plenum_len"]
    ct[layer & in_ch_x[:, None, None] & (np.abs(Y) < fh)] = FLUID                       # channels
    ct[layer & (X < g["field_hx"]) & (np.abs(Y) > fh) & (np.abs(Y) < ph)] = FLUID       # plena
    ct[(Z > zl["z6"]) & (Z < zl["z8"]) & (X < g["stub_hx"]) & (np.abs(Y) > fh) & (np.abs(Y) < ph)] = FLUID  # stubs + ducts
    return ct, xc, yc, zc


# ---------------------------------------------------------------- faces
def build_faces(ct, cid, nid, yc, nk):
    """Return dict zone_key -> (N,6) int array [v0 v1 v2 v3 c0 c1]. Node order follows the
    Fluent convention: right-hand-rule normal points into c0 (c1 = 0 on boundaries)."""
    ni, nj, nk_ = ct.shape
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
        L, R = P[tuple(sl_lo)], P[tuple(sl_hi)]          # shape: n+1 along axis
        CL, CR = C[tuple(sl_lo)], C[tuple(sl_hi)]

        idx = np.nonzero((L > 0) | (R > 0))
        I = [idx[0], idx[1], idx[2]]                     # I[axis] is the plane index p
        l, r = L[idx], R[idx]
        cl, cr = CL[idx], CR[idx]

        # corner node ids n_ab for the face; (u,v) chosen so e_u x e_v = +e_axis
        if axis == 0:
            def n(a, b): return nid[I[0], I[1] + a, I[2] + b]
        elif axis == 1:
            def n(a, b): return nid[I[0] + b, I[1], I[2] + a]
        else:
            def n(a, b): return nid[I[0] + a, I[1] + b, I[2]]
        n00, n10, n11, n01 = n(0, 0), n(1, 0), n(1, 1), n(0, 1)
        # Fluent convention (verified with /mesh/check in 2024 R1): the right-hand-rule normal
        # of the listed nodes points from c1 towards c0, i.e. INTO c0. So a face whose c0 is on
        # the low side of the plane lists its nodes with the normal pointing to -axis.
        pos = np.stack([n00, n01, n11, n10], axis=1)     # c0 on low side  (normal -axis)
        neg = np.stack([n00, n10, n11, n01], axis=1)     # c0 on high side (normal +axis)

        both = (l > 0) & (r > 0)
        same = both & (l == r)
        diff = both & (l != r)
        lonly = (l > 0) & (r == 0)
        ronly = (l == 0) & (r > 0)

        # interior faces, per cell zone
        for zc_ in np.unique(l[same]):
            m = same & (l == zc_)
            add(("interior", int(zc_)), np.column_stack([pos[m], cl[m], cr[m]]))

        # two-sided walls between different zones
        pairs = np.unique(np.stack([np.minimum(l[diff], r[diff]), np.maximum(l[diff], r[diff])], 1), axis=0)
        for a, b in pairs:
            m = diff & (np.minimum(l, r) == a) & (np.maximum(l, r) == b)
            add(("wall", int(a), int(b)), np.column_stack([pos[m], cl[m], cr[m]]))

        # boundary faces: +normal side (cell on the low side), c0 = cl
        m = lonly.copy()
        if axis == 2:
            top = m & (I[2] == nk) & (l == FLUID)
            yv = yc[I[1]]
            add(("inlet",), np.column_stack([pos[top & (yv > 0)], cl[top & (yv > 0)], np.zeros((top & (yv > 0)).sum(), int)]))
            add(("outlet",), np.column_stack([pos[top & (yv < 0)], cl[top & (yv < 0)], np.zeros((top & (yv < 0)).sum(), int)]))
            m &= ~top
        for zc_ in np.unique(l[m]):
            mm = m & (l == zc_)
            add(("ext", int(zc_)), np.column_stack([pos[mm], cl[mm], np.zeros(mm.sum(), int)]))

        # boundary faces: -normal side (cell on the high side), c0 = cr
        m = ronly.copy()
        if axis == 0:
            sym = m & (I[0] == 0)
            add(("symmetry",), np.column_stack([neg[sym], cr[sym], np.zeros(sym.sum(), int)]))
            m &= ~sym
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
    if key[0] == "inlet":
        return "inlet", "velocity-inlet", BC_VIN
    if key[0] == "outlet":
        return "outlet", "pressure-outlet", BC_POUT
    if key[0] == "symmetry":
        return "symmetry", "symmetry", BC_SYM
    raise ValueError(key)


# ---------------------------------------------------------------- writer
def write_msh(path, x, y, z, ct, faces_by_zone, cell_ranges):
    ni, nj, nk = ct.shape
    used = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    occ = ct > 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                used[a:a + ni, b:b + nj, c:c + nk] |= occ
    nn = int(used.sum())
    Xn, Yn, Zn = np.meshgrid(x, y, z, indexing="ij")
    coords = np.column_stack([Xn[used], Yn[used], Zn[used]]) * 1e-3   # mm -> m

    ncells = int(occ.sum())
    nfaces = sum(v.shape[0] for v in faces_by_zone.values())

    with open(path, "w") as f:
        f.write('(0 "Project 1 cold plate, half model, generated by make_mesh.py")\n')
        f.write("(2 3)\n")
        f.write("(10 (0 1 %x 0 3))\n" % nn)
        f.write("(12 (0 1 %x 0))\n" % ncells)
        f.write("(13 (0 1 %x 0))\n" % nfaces)
        # nodes
        f.write("(10 (1 1 %x 1 3)(\n" % nn)
        np.savetxt(f, coords, fmt="%.9g")
        f.write("))\n")
        # cell zones (hex => no body)
        zid = 2
        zone_decl = []
        for zc_, (first, last) in cell_ranges.items():
            f.write("(12 (%x %x %x 1 4))\n" % (zid, first, last))
            zone_decl.append((zid, ZKIND[zc_], ZNAME[zc_]))
            zid += 1
        # face zones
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


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="medium", choices=LEVELS.keys())
    ap.add_argument("--w", type=float, default=0.5, help="channel width, mm")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g, lv = GEO, LEVELS[args.level]
    t0 = time.time()

    x, y, z, chans, fin, pitch, zl, g = build_grids(g, lv, args.w)
    ct, xc, yc, zc = classify(x, y, z, g, chans, zl)
    ni, nj, nk = ct.shape

    # cell ids: contiguous per zone, C order inside a zone
    cid = np.zeros(ct.shape, dtype=np.int64)
    cell_ranges = {}
    nxt = 1
    for zc_ in (FLUID, DIE, TIM1, IHS, TIM2, PLATE):
        m = ct == zc_
        n = int(m.sum())
        if n == 0:
            continue
        cid[m] = np.arange(nxt, nxt + n)
        cell_ranges[zc_] = (nxt, nxt + n - 1)
        nxt += n

    # node ids: 1..nn over used nodes, C order
    used = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    occ = ct > 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                used[a:a + ni, b:b + nj, c:c + nk] |= occ
    nid = np.zeros(used.shape, dtype=np.int64)
    nid[used] = np.arange(1, used.sum() + 1)

    faces = build_faces(ct, cid, nid, yc, nk)
    nn, ncells, nfaces = write_msh(args.out, x, y, z, ct, faces, cell_ranges)

    # ---- metadata: actual dimensions and derived quantities
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    die_vol_half = float(vol[ct == DIE].sum()) * 1e-9          # m^3
    x_die = g["die_hx"]                                        # actual die half width (snapped)
    inlet_area_half = float(sum(dx[i] * dy[j] for i in range(ni) for j in range(nj)
                               if ct[i, j, nk - 1] == FLUID and yc[j] > 0)) * 1e-6
    n_ch_full = 2 * (len(chans) - 1) + 1
    a_ch = args.w * g["z_ch"] * 1e-6
    dh = 4 * a_ch / (2 * (args.w + g["z_ch"]) * 1e-3)
    meta = dict(
        level=args.level, channel_width_mm=args.w, fin_width_mm=fin, pitch_mm=pitch,
        n_channels_full=n_ch_full, channel_area_m2=a_ch, hydraulic_diameter_m=dh,
        channel_length_mm=2 * g["field_hy"],
        die_half_width_actual_mm=x_die, stub_half_width_actual_mm=g["stub_hx"],
        stub_ext_mm=g["stub_ext"], beta=g["beta"],
        min_dx_channel_mm=float(min(np.diff(x)[(xc > chans[1][0]) & (xc < chans[1][1])])) if len(chans) > 1 else None,
        die_volume_full_m3=2 * die_vol_half,
        die_power_full_W=700.0, source_W_m3=700.0 / (2 * die_vol_half),
        inlet_area_full_m2=2 * inlet_area_half,
        nodes=nn, cells=ncells, faces=nfaces,
        cells_per_zone={ZNAME[k]: v[1] - v[0] + 1 for k, v in cell_ranges.items()},
        faces_per_zone={zone_name_and_type(k)[0]: int(v.shape[0]) for k, v in faces.items()},
        grid=dict(ni=ni, nj=nj, nk=nk),
        seconds=round(time.time() - t0, 1),
    )
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
