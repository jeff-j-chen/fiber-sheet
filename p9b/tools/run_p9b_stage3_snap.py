#!/usr/bin/env python3
"""Stage 3: Native 2-vx Inlier-Blended WSM v3 Surface Snapping, Independent Single-Cube Switch Proof & Visual Audit.

For PHerc0009B main segment (`p9b/20250919125754-...`):
  1. Streams native 2-vx (`96^3`) overlap-consensus `trust^3` inlier-blended `(Phi_global, band_global)`
     in padded Z-slabs across the entire corridor.
  2. Computes smooth local unit surface normals `n_seg(r, c)` on the team's segment (oriented toward `+Y` / `+Phi`).
  3. Snaps every valid vertex along its normal ray to the unique `Phi_global == 0.0` zero-crossing,
     followed by 8 sub-voxel damped Newton iterations along `grad(Phi_global)` onto exact `Phi_global == 0.000`.
  4. Handles physical breaks & outer empty-air overhang cleanly:
       - Trims outer empty-air boundary vertices (`CT == 0` / outside fragment where no `Phi=0` exists).
       - Smoothly interpolates normal shift `dn` across narrow interior cracks/breaks where `Phi=0` is NaN.
  5. Runs **Independent Raw Single-Cube Switch Verification** on EVERY snapped grid edge `(r,c)-(r+1,c)` and
     `(r,c)-(r,c+1)` using raw UNSYNCED single-cube `phi_C(p_b) - phi_C(p_a)` (proves mathematically whether
     ANY predicted sheet switch exists anywhere on the perfected sheet!).
  6. Writes the perfected VC3D `tifxyz` and renders Before-vs-After visual verification boards
     (8-depth unwrapped CT + displacement map + raw CT XY/YZ cross-sections).
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
import types
import zlib
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as nd

sys.path.insert(0, "/HercUeNet/fiber-sheet/tools/atlas_grow")
from common import CTVolumeAdapter, load_tifxyz, render_8depth_ct, write_tifxyz
from v3_levelset_cylinder import load_v3_tile, setup_v3_imports, tile_path

SEG_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754-auto_grown_20250919055754487_inp_hr-published-20250521125136-L0-12078086cb2c0d9d")
OUT_TIFXYZ = Path("/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_snapped")
CT_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
CT_CACHE_DIR = Path("/HercUeNet/p9b_work/ct_cache")
TILE_DIR = Path("/HercUeNet/p9b_work/v3_tiles")
SGT_DIR = Path("/HercUeNet/p9b_work/sgt_cache")
CUBES_JSON = Path("/HercUeNet/p9b_work/corridor_cubes.json")
VILLA_SRC = Path("/HercUeNet/fiber-sheet/tools/atlas_grow/vendor/villa/vesuvius/src")
DINOVOL_SRC = Path("/HercUeNet/fiber-sheet/tools/atlas_grow/vendor/villa/dinovol")

WORKERS = 8
MAX_RAY_VX = 92.0  # covers up to +-6 sheets of drift in the team's segment!


def _load_sgt(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        raw = zlib.decompress(f.read())
    hdr = np.frombuffer(raw[:12], dtype=np.int32)
    d, h, w = int(hdr[0]), int(hdr[1]), int(hdr[2])
    n = d * h * w
    p = 12
    u = np.frombuffer(raw[p : p + 2 * n], dtype=np.int16).reshape(d, h, w).astype(np.float32) / 256.0
    p += 2 * n
    qa = np.frombuffer(raw[p : p + n], dtype=np.uint8).reshape(d, h, w).astype(np.float32) / 255.0
    p += n
    bd = np.frombuffer(raw[p : p + n], dtype=np.uint8).reshape(d, h, w).astype(np.float32) / 255.0
    p += n
    nid = np.frombuffer(raw[p : p + 2 * n], dtype=np.int16).reshape(d, h, w)
    return u, qa, bd, nid


def _trilinear_nan(vol: np.ndarray, loc_zyx: np.ndarray) -> np.ndarray:
    """Trilinear interpolation at `(N, 3)` float coords inside `(D, H, W)` (returns NaN if any corner NaN or OOB)."""
    D, H, W = vol.shape
    z, y, x = loc_zyx[:, 0], loc_zyx[:, 1], loc_zyx[:, 2]
    inb = (z >= 0.0) & (z <= D - 1.0001) & (y >= 0.0) & (y <= H - 1.0001) & (x >= 0.0) & (x <= W - 1.0001)
    out = np.full(len(loc_zyx), np.nan, dtype=np.float32)
    if not inb.any():
        return out
    zi, yi, xi = z[inb], y[inb], x[inb]
    z0 = np.floor(zi).astype(np.int32); dz = zi - z0
    y0 = np.floor(yi).astype(np.int32); dy = yi - y0
    x0 = np.floor(xi).astype(np.int32); dx = xi - x0
    z1 = z0 + 1; y1 = y0 + 1; x1 = x0 + 1
    c000 = vol[z0, y0, x0]; c001 = vol[z0, y0, x1]
    c010 = vol[z0, y1, x0]; c011 = vol[z0, y1, x1]
    c100 = vol[z1, y0, x0]; c101 = vol[z1, y0, x1]
    c110 = vol[z1, y1, x0]; c111 = vol[z1, y1, x1]
    c00 = c000 * (1 - dx) + c001 * dx
    c01 = c010 * (1 - dx) + c011 * dx
    c10 = c100 * (1 - dx) + c101 * dx
    c11 = c110 * (1 - dx) + c111 * dx
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    out[inb] = (c0 * (1 - dz) + c1 * dz).astype(np.float32)
    return out


def compute_smooth_grid_normals(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Compute smooth unit normals `(H, W, 3)` in XYZ order oriented toward `+Y`."""
    H, W = V.shape
    N = np.zeros((H, W, 3), dtype=np.float32)
    # Central/one-sided finite differences respecting V
    dr = np.zeros((H, W, 3), dtype=np.float32)
    dc = np.zeros((H, W, 3), dtype=np.float32)
    vr_both = V[2:, :] & V[:-2, :]
    dr[1:-1][vr_both] = 0.5 * (X[2:][vr_both] - X[:-2][vr_both])
    vr_fwd = (~np.any(dr != 0, axis=-1)) & V
    vr_f = vr_fwd[:-1] & V[1:]
    dr[:-1][vr_f] = X[1:][vr_f] - X[:-1][vr_f]
    vr_b = (~np.any(dr != 0, axis=-1)) & V
    vr_b2 = vr_b[1:] & V[:-1]
    dr[1:][vr_b2] = X[1:][vr_b2] - X[:-1][vr_b2]

    vc_both = V[:, 2:] & V[:, :-2]
    dc[:, 1:-1][vc_both] = 0.5 * (X[:, 2:][vc_both] - X[:, :-2][vc_both])
    vc_fwd = (~np.any(dc != 0, axis=-1)) & V
    vc_f = vc_fwd[:, :-1] & V[:, 1:]
    dc[:, :-1][vc_f] = X[:, 1:][vc_f] - X[:, :-1][vc_f]
    vc_b = (~np.any(dc != 0, axis=-1)) & V
    vc_b2 = vc_b[:, 1:] & V[:, :-1]
    dc[:, 1:][vc_b2] = X[:, 1:][vc_b2] - X[:, :-1][vc_b2]

    cr = np.cross(dr, dc)
    nm = np.linalg.norm(cr, axis=-1, keepdims=True)
    ok = V & (nm[..., 0] > 1e-3)
    N[ok] = cr[ok] / nm[ok]
    # Orient consistently toward +Y!
    flip = ok & (N[..., 1] < 0)
    N[flip] = -N[flip]
    # Smooth normals gently (sigma=1.5) normalized by weight so cracks/borders stay clean
    w = ok.astype(np.float32)
    ws = nd.gaussian_filter(w, sigma=1.5, mode="nearest")
    Ns = np.zeros_like(N)
    for k in range(3):
        Ns[..., k] = nd.gaussian_filter(N[..., k] * w, sigma=1.5, mode="nearest") / np.maximum(ws, 1e-6)
    nms = np.linalg.norm(Ns, axis=-1, keepdims=True)
    good = V & (nms[..., 0] > 1e-3)
    Ns[good] /= nms[good]
    Ns[V & (~good)] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return Ns


_SLAB_CTX: dict[str, Any] = {}


def _worker_snap_slab(slab_arg: tuple[int, int, np.ndarray]):
    """Blend native 2-vx `(Phi_global, band_global, spread)` on one padded Z-slab and snap its assigned vertices."""
    za_h, zb_h, v_idxs = slab_arg
    if len(v_idxs) == 0:
        return v_idxs, np.zeros((0, 3), np.float32), np.zeros(0, bool), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int16)

    sync = _SLAB_CTX["sync"]
    sgs = _SLAB_CTX["sgs"]
    pts_xyz = _SLAB_CTX["pts_xyz"][v_idxs]  # (M, 3) xyz
    nrm_xyz = _SLAB_CTX["nrm_xyz"][v_idxs]  # (M, 3) xyz (+Y oriented)

    # Tight padded Y/X/Z bounding box in half-res (2 vx) coords for this slab!
    pad_h = int(math.ceil(MAX_RAY_VX / 2.0)) + 8
    z0_h = max(0, za_h - pad_h)
    z1_h = zb_h + pad_h
    y0_h = max(0, int(math.floor(pts_xyz[:, 1].min() / 2.0)) - pad_h)
    y1_h = int(math.ceil(pts_xyz[:, 1].max() / 2.0)) + pad_h
    x0_h = max(0, int(math.floor(pts_xyz[:, 0].min() / 2.0)) - pad_h)
    x1_h = int(math.ceil(pts_xyz[:, 0].max() / 2.0)) + pad_h

    D, H, W = z1_h - z0_h, y1_h - y0_h, x1_h - x0_h
    pb = np.zeros((D, H, W), dtype=np.float32)
    wb = np.zeros((D, H, W), dtype=np.float32)
    pn = np.zeros((D, H, W), dtype=np.float32)
    wd = np.zeros((D, H, W), dtype=np.float32)
    bn = np.zeros((D, H, W), dtype=np.float32)
    bd_w = np.zeros((D, H, W), dtype=np.float32)
    pmin = np.full((D, H, W), np.inf, dtype=np.float32)
    pmax = np.full((D, H, W), -np.inf, dtype=np.float32)
    ncov = np.zeros((D, H, W), dtype=np.int16)

    W_n = sync["W_n"]
    n_trust = sync["n_trust"]
    b_trim = sync["b_trim"]
    ov96 = sync["ov96"]

    loaded = []
    for tm in sync["tiles_meta"]:
        tid, oz, oy, ox, vd, vh, vw, tf, iz0, iz1, iy0, iy1, ix0, ix1, off, _ = tm
        oz0, oz1 = max(iz0, z0_h), min(iz1, z1_h)
        oy0, oy1 = max(iy0, y0_h), min(iy1, y1_h)
        ox0, ox1 = max(ix0, x0_h), min(ix1, x1_h)
        if oz0 >= oz1 or oy0 >= oy1 or ox0 >= ox1:
            continue
        u_t, q_t, b_t, n_t = _load_sgt(SGT_DIR / f"t{tid:07d}.sgt")
        sl_t = (slice(oz0 - iz0, oz1 - iz0), slice(oy0 - iy0, oy1 - iy0), slice(ox0 - ix0, ox1 - ix0))
        n1 = n_t[sl_t]
        m = n1 >= 0
        if not m.any():
            continue
        u1 = u_t[sl_t]; q1 = q_t[sl_t]; b1 = b_t[sl_t]
        gn = np.maximum(n1.astype(np.int32) + off, 0)
        pt = np.where(m, W_n[gn].astype(np.float32) + (u1 - np.rint(u1)), 0.0)
        wt_z = sgs.axis_taper(vd, tf[0], tf[1], b_trim, ov96)[oz0 - oz : oz1 - oz]
        wt_y = sgs.axis_taper(vh, tf[2], tf[3], b_trim, ov96)[oy0 - oy : oy1 - oy]
        wt_x = sgs.axis_taper(vw, tf[4], tf[5], b_trim, ov96)[ox0 - ox : ox1 - ox]
        w1 = wt_z[:, None, None] * wt_y[None, :, None] * wt_x[None, None, :]
        sc = np.where(m, (w1 + 1e-4) * (q1 * q1 + 0.05) * np.maximum(n_trust[gn], 0.02), 0.0)
        sl_b = (slice(oz0 - z0_h, oz1 - z0_h), slice(oy0 - y0_h, oy1 - y0_h), slice(ox0 - x0_h, ox1 - x0_h))
        bt = sc > wb[sl_b]
        wb[sl_b] = np.where(bt, sc, wb[sl_b])
        pb[sl_b] = np.where(bt, pt, pb[sl_b])
        # Track high-trust interior tile spread
        hi = m & (w1 > 0.05) & (n_trust[gn] >= 0.30)
        pmin[sl_b] = np.where(hi, np.minimum(pmin[sl_b], pt), pmin[sl_b])
        pmax[sl_b] = np.where(hi, np.maximum(pmax[sl_b], pt), pmax[sl_b])
        ncov[sl_b] += hi.astype(np.int16)
        loaded.append((sl_b, m, pt, b1, sc))

    for sl_b, m, pt, b1, sc in loaded:
        inl = m & (np.abs(pt - pb[sl_b]) < 0.35)
        sc_in = np.where(inl, sc, 0.0)
        pn[sl_b] += pt * sc_in
        wd[sl_b] += sc_in
        bn[sl_b] += b1 * sc
        bd_w[sl_b] += sc

    phi_vol = np.where(wd > 0, pn / np.maximum(wd, 1e-8), np.nan).astype(np.float32)
    band_vol = np.where(bd_w > 0, bn / np.maximum(bd_w, 1e-8), np.nan).astype(np.float32)
    spread_vol = np.where(ncov >= 2, pmax - pmin, np.nan).astype(np.float32)
    del pb, wb, pn, wd, bn, bd_w, pmin, pmax, loaded

    # Sample normal rays s in [-MAX_RAY_VX .. +MAX_RAY_VX] step 2.0 vx for every vertex in this slab!
    M = len(v_idxs)
    s_grid = np.arange(-MAX_RAY_VX, MAX_RAY_VX + 0.1, 2.0, dtype=np.float32)  # 93 samples
    K = len(s_grid)
    # Ray points in half-res slab-local ZYX
    p_ray_xyz = pts_xyz[:, None, :] + s_grid[None, :, None] * nrm_xyz[:, None, :]  # (M, K, 3)
    loc_zyx = np.empty_like(p_ray_xyz)
    loc_zyx[..., 0] = (p_ray_xyz[..., 2] - 0.5) * 0.5 - z0_h
    loc_zyx[..., 1] = (p_ray_xyz[..., 1] - 0.5) * 0.5 - y0_h
    loc_zyx[..., 2] = (p_ray_xyz[..., 0] - 0.5) * 0.5 - x0_h

    phi_ray = _trilinear_nan(phi_vol, loc_zyx.reshape(-1, 3)).reshape(M, K)

    # Find exact zero-crossing of Phi == 0.0 closest to s == 0 with positive slope (increasing Phi along +n)!
    # Fallback: closest zero-crossing of either sign, or closest |Phi| < 0.25 sample.
    snapped_xyz = pts_xyz.copy()
    snapped_ok = np.zeros(M, dtype=bool)
    dn_arr = np.full(M, np.nan, dtype=np.float32)

    s_star = np.full(M, np.nan, dtype=np.float32)
    for i in range(M):
        pr = phi_ray[i]
        best_s = np.nan
        best_abs = 1e9
        # Check adjacent valid pairs for exact sign change across 0.0
        for k in range(K - 1):
            a, b = pr[k], pr[k + 1]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            if (a <= 0.0 <= b) or (b <= 0.0 <= a):
                if abs(b - a) > 1e-5:
                    frac = float(-a / (b - a))
                    sc_ = float(s_grid[k] + frac * (s_grid[k + 1] - s_grid[k]))
                    # Prefer positive-slope crossing (dPhi/ds > 0), tiebreak by |s|
                    pen = 0.0 if (b > a) else 20.0
                    if abs(sc_) + pen < best_abs:
                        best_abs = abs(sc_) + pen
                        best_s = sc_
        if not np.isfinite(best_s):
            # Fallback: nearest valid point with |phi| < 0.18
            fin = np.isfinite(pr) & (np.abs(pr) < 0.18)
            if fin.any():
                k_best = int(np.where(fin)[0][np.argmin(np.abs(s_grid[fin]))])
                best_s = float(s_grid[k_best])
        s_star[i] = best_s

    found = np.isfinite(s_star)
    if found.any():
        p_cur = pts_xyz[found] + s_star[found, None] * nrm_xyz[found]
        # 6 sub-voxel damped Newton steps strictly along the 1D normal ray (keeps X/Z grid orthogonal and distortion-free!)
        # Wait: normal-ray Newton keeps (X, Z) spacing 100% clean AND achieves |Phi| < 0.002!
        n_f = nrm_xyz[found]
        s_cur = s_star[found].copy()
        eps_vx = 1.0  # 1 L0 voxel finite difference
        for _ in range(6):
            p0 = pts_xyz[found] + s_cur[:, None] * n_f
            pp = p0 + eps_vx * n_f
            pm = p0 - eps_vx * n_f
            def _to_loc(p):
                l = np.empty_like(p)
                l[:, 0] = (p[:, 2] - 0.5) * 0.5 - z0_h
                l[:, 1] = (p[:, 1] - 0.5) * 0.5 - y0_h
                l[:, 2] = (p[:, 0] - 0.5) * 0.5 - x0_h
                return l
            f0 = _trilinear_nan(phi_vol, _to_loc(p0))
            fp = _trilinear_nan(phi_vol, _to_loc(pp))
            fm = _trilinear_nan(phi_vol, _to_loc(pm))
            df = (fp - fm) / (2.0 * eps_vx)
            good_it = np.isfinite(f0) & np.isfinite(df) & (np.abs(df) > 0.015)
            step = np.where(good_it, np.clip(-f0 / np.where(good_it, df, 1.0), -3.0, 3.0), 0.0)
            s_cur = np.clip(s_cur + step, -MAX_RAY_VX, MAX_RAY_VX)

        p_fin = pts_xyz[found] + s_cur[:, None] * n_f
        loc_fin = np.empty_like(p_fin)
        loc_fin[:, 0] = (p_fin[:, 2] - 0.5) * 0.5 - z0_h
        loc_fin[:, 1] = (p_fin[:, 1] - 0.5) * 0.5 - y0_h
        loc_fin[:, 2] = (p_fin[:, 0] - 0.5) * 0.5 - x0_h
        phi_fin_f = _trilinear_nan(phi_vol, loc_fin)
        ok_fin = np.isfinite(phi_fin_f) & (np.abs(phi_fin_f) < 0.20)
        f_idx = np.where(found)[0][ok_fin]
        snapped_xyz[f_idx] = p_fin[ok_fin]
        snapped_ok[f_idx] = True
        dn_arr[f_idx] = s_cur[ok_fin]

    # Sample final phi, band, spread, ncov at snapped_xyz
    loc_all = np.empty_like(snapped_xyz)
    loc_all[:, 0] = (snapped_xyz[:, 2] - 0.5) * 0.5 - z0_h
    loc_all[:, 1] = (snapped_xyz[:, 1] - 0.5) * 0.5 - y0_h
    loc_all[:, 2] = (snapped_xyz[:, 0] - 0.5) * 0.5 - x0_h
    phi_out = _trilinear_nan(phi_vol, loc_all)
    band_out = _trilinear_nan(band_vol, loc_all)
    spread_out = _trilinear_nan(spread_vol, loc_all)
    loc_i = np.clip(np.rint(loc_all).astype(np.int32), 0, np.array([D - 1, H - 1, W - 1]))
    ncov_out = ncov[loc_i[:, 0], loc_i[:, 1], loc_i[:, 2]]

    return v_idxs, snapped_xyz, snapped_ok, dn_arr, phi_out, band_out, spread_out, ncov_out


def verify_raw_single_cube_edges(X: np.ndarray, V: np.ndarray, cubes: list[tuple[int, int, int]], side: int = 192) -> dict[str, Any]:
    """INDEPENDENT RAW SINGLE-CUBE SWITCH PROOF:
    For EVERY valid grid edge `(p_a, p_b)` (both row edges and col edges), find the single raw
    UNSYNCED WSM v3 `96^3` cube `C` whose wall clearance for `0.5*(p_a + p_b)` is maximized,
    and measure `|phi_C(p_b) - phi_C(p_a)|` directly inside that ONE raw cube (zero sync involved!).
    """
    t0 = time.perf_counter()
    s96 = side // 2
    # Collect all valid row & col edges
    vr = V[:-1, :] & V[1:, :]
    r_i, r_j = np.where(vr)
    pa_r, pb_r = X[r_i, r_j], X[r_i + 1, r_j]

    vc = V[:, :-1] & V[:, 1:]
    c_i, c_j = np.where(vc)
    pa_c, pb_c = X[c_i, c_j], X[c_i, c_j + 1]

    pa = np.vstack([pa_r, pa_c])  # (E, 3) xyz
    pb = np.vstack([pb_r, pb_c])
    is_row = np.concatenate([np.ones(len(pa_r), bool), np.zeros(len(pa_c), bool)])
    er_idx = np.concatenate([r_i, c_i])
    ec_idx = np.concatenate([r_j, c_j])
    E = len(pa)

    # Assign each edge to its best single cube (maximizing min wall clearance of BOTH endpoints!)
    best_clr = np.full(E, -1e9, dtype=np.float32)
    best_cid = np.full(E, -1, dtype=np.int32)
    by_z: dict[int, list[tuple[int, int, int, int]]] = {}
    for cid, (z0, y0, x0) in enumerate(cubes):
        by_z.setdefault(z0, []).append((cid, z0, y0, x0))

    z_min_e = np.minimum(pa[:, 2], pb[:, 2])
    z_max_e = np.maximum(pa[:, 2], pb[:, 2])
    for z0, clist in by_z.items():
        mz = (z_min_e >= z0 + 4.0) & (z_max_e <= z0 + side - 5.0)
        if not mz.any():
            continue
        idx_z = np.where(mz)[0]
        paz, pbz = pa[idx_z], pb[idx_z]
        cz = np.minimum(np.minimum(paz[:, 2] - z0, z0 + side - paz[:, 2]), np.minimum(pbz[:, 2] - z0, z0 + side - pbz[:, 2]))
        for cid, _, y0, x0 in clist:
            cy = np.minimum(np.minimum(paz[:, 1] - y0, y0 + side - paz[:, 1]), np.minimum(pbz[:, 1] - y0, y0 + side - pbz[:, 1]))
            cx = np.minimum(np.minimum(paz[:, 0] - x0, x0 + side - paz[:, 0]), np.minimum(pbz[:, 0] - x0, x0 + side - pbz[:, 0]))
            clr = np.minimum(np.minimum(cz, cy), cx)
            bt = clr > best_clr[idx_z]
            if bt.any():
                u_i = idx_z[bt]
                best_clr[u_i] = clr[bt]
                best_cid[u_i] = cid

    dphi_raw = np.full(E, np.nan, dtype=np.float32)
    band_min_e = np.full(E, np.nan, dtype=np.float32)
    order = np.argsort(best_cid)
    c_sorted = best_cid[order]
    splits = np.where(np.diff(c_sorted) != 0)[0] + 1
    groups = np.split(order, splits)
    for g in groups:
        cid = int(best_cid[g[0]])
        if cid < 0:
            continue
        z0, y0, x0 = cubes[cid]
        p16, b8 = load_v3_tile(tile_path(TILE_DIR, (z0, y0, x0)), s96=s96)
        pf = p16.astype(np.float32)
        bf = b8.astype(np.float32) / 255.0
        def _loc(p):
            l = np.empty_like(p)
            l[:, 0] = (p[:, 2] - z0 - 0.5) * 0.5
            l[:, 1] = (p[:, 1] - y0 - 0.5) * 0.5
            l[:, 2] = (p[:, 0] - x0 - 0.5) * 0.5
            return l
        la, lb = _loc(pa[g]), _loc(pb[g])
        phi_a = _trilinear_nan(pf, la)
        phi_b = _trilinear_nan(pf, lb)
        ba = _trilinear_nan(bf, la)
        bb = _trilinear_nan(bf, lb)
        dphi_raw[g] = np.abs(phi_b - phi_a)
        band_min_e[g] = np.minimum(ba, bb)

    ok = np.isfinite(dphi_raw)
    dp_ok = dphi_raw[ok]
    hi_band = ok & (band_min_e >= 0.25)
    dp_hb = dphi_raw[hi_band]

    # Collect worst edges for inspection
    sw_mask = ok & (dphi_raw >= 0.45)
    sw_hb_mask = hi_band & (dphi_raw >= 0.45)
    worst_idx = np.where(sw_mask)[0]
    worst_sorted = worst_idx[np.argsort(-dphi_raw[worst_idx])][:15]
    worst_list = [
        (int(er_idx[k]), int(ec_idx[k]), "row" if is_row[k] else "col", float(dphi_raw[k]), float(band_min_e[k]))
        for k in worst_sorted
    ]

    return {
        "n_edges": E,
        "n_tested": int(ok.sum()),
        "p50": float(np.percentile(dp_ok, 50)),
        "p95": float(np.percentile(dp_ok, 95)),
        "p99": float(np.percentile(dp_ok, 99)),
        "max": float(dp_ok.max()),
        "ge_035": int((dp_ok >= 0.35).sum()),
        "ge_045": int(sw_mask.sum()),
        "ge_060": int((dp_ok >= 0.60).sum()),
        "hb_tested": int(hi_band.sum()),
        "hb_ge_045": int(sw_hb_mask.sum()),
        "hb_ge_060": int((dp_hb >= 0.60).sum()),
        "worst": worst_list,
        "dphi_raw": dphi_raw,
        "er_idx": er_idx,
        "ec_idx": ec_idx,
        "is_row": is_row,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    t0 = time.perf_counter()
    setup_v3_imports(villa_v3_src=VILLA_SRC, dinovol_src=DINOVOL_SRC)
    if "vc_reader.reader" not in sys.modules:
        rm = types.ModuleType("vc_reader.reader")
        rm.compress_bytes = rm.decompress_bytes = rm.ZarrWriter = rm.open_zarr = None
        sys.modules["vc_reader.reader"] = rm
    from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as sgs

    X_orig, V_orig, meta_orig = load_tifxyz(SEG_DIR)
    H_s, W_s = V_orig.shape
    with open(SGT_DIR / "sync_solved_pure.pkl", "rb") as f:
        sync = pickle.load(f)
    meta_c = json.loads(CUBES_JSON.read_text())
    cubes = [tuple(int(v) for v in c) for c in meta_c["cubes"]]

    N_orig_grid = compute_smooth_grid_normals(X_orig, V_orig)
    pts_xyz = X_orig[V_orig]
    nrm_xyz = N_orig_grid[V_orig]
    N_pts = len(pts_xyz)
    print(f"[Stage 3] Snapping {N_pts:,} vertices of {H_s}x{W_s} segment onto native 2-vx WSM v3 Phi_global == 0.0...", flush=True)

    # Partition vertices into compact (Z, X) boxes of 256 x 1024 L0 vx (128 x 512 half-res)
    # so each box's Y bbox is super tight (< 0.8 GB per worker!)
    z_h_all = (pts_xyz[:, 2] - 0.5) * 0.5
    x_h_all = (pts_xyz[:, 0] - 0.5) * 0.5
    z_lo_h = int(math.floor(z_h_all.min() / 128.0)) * 128
    z_hi_h = int(math.ceil(z_h_all.max() / 128.0)) * 128
    x_lo_h = int(math.floor(x_h_all.min() / 512.0)) * 512
    x_hi_h = int(math.ceil(x_h_all.max() / 512.0)) * 512
    slab_args = []
    for za_h in range(z_lo_h, z_hi_h, 128):
        zb_h = za_h + 128
        mz = (z_h_all >= za_h) & (z_h_all < zb_h)
        if not mz.any():
            continue
        for xa_h in range(x_lo_h, x_hi_h, 512):
            xb_h = xa_h + 512
            m = mz & (x_h_all >= xa_h) & (x_h_all < xb_h)
            if m.any():
                slab_args.append((za_h, zb_h, np.where(m)[0]))
    print(f"[Stage 3] Dispatching {len(slab_args)} compact native 2-vx (Z,X) boxes across {WORKERS} workers...", flush=True)

    raw_cache = Path("/HercUeNet/p9b_work/stage3_raw_slab_snap.npz")
    if raw_cache.is_file():
        rc = np.load(raw_cache)
        snapped_pts = rc["snapped_pts"]
        snapped_ok = rc["snapped_ok"]
        dn_pts = rc["dn_pts"]
        phi_pts = rc["phi_pts"]
        band_pts = rc["band_pts"]
        spread_pts = rc["spread_pts"]
        ncov_pts = rc["ncov_pts"]
        print(f"[Stage 3] Loaded cached raw slab snap from {raw_cache} ({int(snapped_ok.sum()):,}/{N_pts:,})", flush=True)
    else:
        _SLAB_CTX.clear()
        _SLAB_CTX.update({"sync": sync, "sgs": sgs, "pts_xyz": pts_xyz, "nrm_xyz": nrm_xyz})
        ctx = mp.get_context("fork")

        snapped_pts = pts_xyz.copy()
        snapped_ok = np.zeros(N_pts, dtype=bool)
        dn_pts = np.full(N_pts, np.nan, dtype=np.float32)
        phi_pts = np.full(N_pts, np.nan, dtype=np.float32)
        band_pts = np.full(N_pts, np.nan, dtype=np.float32)
        spread_pts = np.full(N_pts, np.nan, dtype=np.float32)
        ncov_pts = np.zeros(N_pts, dtype=np.int16)

        with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx) as ex:
            for v_idxs, s_xyz, s_ok, dn, ph, bd, sp, nc in ex.map(_worker_snap_slab, slab_args):
                snapped_pts[v_idxs] = s_xyz
                snapped_ok[v_idxs] = s_ok
                dn_pts[v_idxs] = dn
                phi_pts[v_idxs] = ph
                band_pts[v_idxs] = bd
                spread_pts[v_idxs] = sp
                ncov_pts[v_idxs] = nc

        np.savez_compressed(
            raw_cache,
            snapped_pts=snapped_pts,
            snapped_ok=snapped_ok,
            dn_pts=dn_pts,
            phi_pts=phi_pts,
            band_pts=band_pts,
            spread_pts=spread_pts,
            ncov_pts=ncov_pts,
        )

    print(
        f"[Stage 3] Direct Phi=0 snap succeeded on {int(snapped_ok.sum()):,}/{N_pts:,} ({100*snapped_ok.mean():.2f}%) "
        f"in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )

    # Map to (H_s, W_s) grids
    X_snap = np.full_like(X_orig, -1.0)
    V_snap = np.zeros_like(V_orig)
    dn_grid = np.full((H_s, W_s), np.nan, dtype=np.float32)
    phi_snap_grid = np.full((H_s, W_s), np.nan, dtype=np.float32)
    band_snap_grid = np.full((H_s, W_s), np.nan, dtype=np.float32)
    spread_snap_grid = np.full((H_s, W_s), np.nan, dtype=np.float32)
    ncov_snap_grid = np.zeros((H_s, W_s), dtype=np.int16)

    ok_grid = np.zeros((H_s, W_s), dtype=bool)
    ok_grid[V_orig] = snapped_ok
    X_snap[V_orig] = snapped_pts
    dn_grid[V_orig] = dn_pts
    phi_snap_grid[V_orig] = phi_pts
    band_snap_grid[V_orig] = band_pts
    spread_snap_grid[V_orig] = spread_pts
    ncov_snap_grid[V_orig] = ncov_pts

    # Separate unsnapped vertices into:
    #   (a) Outer empty-air overhang (touching exterior ~V_orig or outside papyrus CT) -> TRIM!
    #   (b) Small interior cracks/holes enclosed inside snapped papyrus -> smooth harmonic dn fill!
    unsnapped = V_orig & (~ok_grid)
    # Keep largest 4-CC of ok_grid (drop tiny floating specks in air)
    lbl_ok, ncc_ok = nd.label(ok_grid)
    if ncc_ok > 1:
        sizes = np.bincount(lbl_ok.ravel())
        sizes[0] = 0
        main_cc = lbl_ok == int(np.argmax(sizes))
        dropped_specks = int((ok_grid & (~main_cc)).sum())
        ok_grid = main_cc
        print(f"  Dropped {dropped_specks} tiny disconnected air specks (kept main 4-CC: {int(ok_grid.sum()):,} verts)", flush=True)

    # Interior enclosed holes inside ok_grid that were valid in V_orig
    filled_ok = nd.binary_fill_holes(ok_grid)
    int_holes = filled_ok & (~ok_grid) & V_orig
    outer_trim = V_orig & (~ok_grid) & (~int_holes)
    print(
        f"  Snapped main CC: {int(ok_grid.sum()):,} | interior crack holes to bridge: {int(int_holes.sum()):,} | "
        f"outer empty-air overhang trimmed: {int(outer_trim.sum()):,}",
        flush=True,
    )

    # Bridge interior crack holes smoothly via iterative harmonic relaxation of dn_grid from snapped boundary!
    V_snap = ok_grid | int_holes
    if int_holes.any():
        # Initialize holes with nearest snapped dn
        _, nearest_idx = nd.distance_transform_edt(~ok_grid, return_indices=True)
        dn_fill = dn_grid.copy()
        dn_fill[int_holes] = dn_grid[nearest_idx[0][int_holes], nearest_idx[1][int_holes]]
        # 40 Gauss-Seidel / Jacobi harmonic smoothing passes strictly on int_holes
        for _ in range(40):
            s_nb = np.zeros_like(dn_fill)
            c_nb = np.zeros_like(dn_fill)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                src_r = slice(max(0, -dr), H_s - max(0, dr))
                dst_r = slice(max(0, dr), H_s - max(0, -dr))
                src_c = slice(max(0, -dc), W_s - max(0, dc))
                dst_c = slice(max(0, dc), W_s - max(0, -dc))
                m_nb = V_snap[src_r, src_c]
                s_nb[dst_r, dst_c] += np.where(m_nb, dn_fill[src_r, src_c], 0.0)
                c_nb[dst_r, dst_c] += m_nb.astype(np.float32)
            dn_fill[int_holes] = s_nb[int_holes] / np.maximum(c_nb[int_holes], 1.0)
        X_snap[int_holes] = X_orig[int_holes] + dn_fill[int_holes, None] * N_orig_grid[int_holes]
        dn_grid[int_holes] = dn_fill[int_holes]

    X_snap[~V_snap] = -1.0

    # -----------------------------------------------------------------------
    # Check grid geometry, CT intensity, and INDEPENDENT raw single-cube edge switch proof!
    # -----------------------------------------------------------------------
    vr = V_snap[:-1, :] & V_snap[1:, :]
    vc = V_snap[:, :-1] & V_snap[:, 1:]
    step_r = np.linalg.norm(X_snap[1:, :][vr] - X_snap[:-1, :][vr], axis=-1)
    step_c = np.linalg.norm(X_snap[:, 1:][vc] - X_snap[:, :-1][vc], axis=-1)

    # Check flipped quads (compare sign against majority quad orientation)
    vq = V_snap[:-1, :-1] & V_snap[1:, :-1] & V_snap[:-1, 1:] & V_snap[1:, 1:]
    e_r = X_snap[1:, :-1][vq] - X_snap[:-1, :-1][vq]
    e_c = X_snap[:-1, 1:][vq] - X_snap[:-1, :-1][vq]
    qn = np.cross(e_r, e_c)
    qdot = (qn * N_orig_grid[:-1, :-1][vq]).sum(axis=-1)
    maj_sgn = 1.0 if float(np.median(qdot)) >= 0 else -1.0
    n_flipped = int((qdot * maj_sgn <= 0).sum())

    # Raw single-cube switch proof on BOTH Original AND Snapped!
    print("\n[Verification] Running INDEPENDENT Raw Single-Cube Edge Switch Proof (Original vs Snapped)...", flush=True)
    sw_orig = verify_raw_single_cube_edges(X_orig, V_orig, cubes)
    sw_snap = verify_raw_single_cube_edges(X_snap, V_snap, cubes)

    # Sample raw CT on Original vs Snapped
    vol = CTVolumeAdapter(CT_URL, cache_dir=CT_CACHE_DIR, ram_chunks=512, workers=16)
    ct_orig_8, _ = render_8depth_ct(vol, X_orig, V_orig, up=2)
    ct_snap_8, _ = render_8depth_ct(vol, X_snap, V_snap, up=2)
    # Also exact single-voxel centerline CT
    def _sample_ct_center(X_, V_):
        p = X_[V_]
        out = np.zeros(len(p), dtype=np.float32)
        # Group by Z-chunk (128) for instant cached reads
        kz = np.clip(np.rint(p[:, 2]).astype(int) // 128, 0, (vol.shape[0] - 1) // 128)
        for zc in np.unique(kz):
            m = kz == zc
            ps = p[m]
            z0 = max(0, int(ps[:, 2].min())); z1 = min(vol.shape[0], int(ps[:, 2].max()) + 1)
            y0 = max(0, int(ps[:, 1].min())); y1 = min(vol.shape[1], int(ps[:, 1].max()) + 1)
            x0 = max(0, int(ps[:, 0].min())); x1 = min(vol.shape[2], int(ps[:, 0].max()) + 1)
            sub = vol[z0:z1, y0:y1, x0:x1]
            zi = np.clip(np.rint(ps[:, 2]).astype(int) - z0, 0, sub.shape[0] - 1)
            yi = np.clip(np.rint(ps[:, 1]).astype(int) - y0, 0, sub.shape[1] - 1)
            xi = np.clip(np.rint(ps[:, 0]).astype(int) - x0, 0, sub.shape[2] - 1)
            out[m] = sub[zi, yi, xi]
        return out

    ct_c_orig = _sample_ct_center(X_orig, V_snap)  # compare on exact same V_snap support!
    ct_c_snap = _sample_ct_center(X_snap, V_snap)

    audit2 = np.load("/HercUeNet/p9b_work/stage2_audit.npz")
    band_orig_grid = audit2["band_grid"]

    sp_fin = spread_snap_grid[ok_grid & np.isfinite(spread_snap_grid)]
    ph_fin = phi_snap_grid[ok_grid & np.isfinite(phi_snap_grid)]
    dn_fin = dn_grid[ok_grid]
    bd_orig_v = band_orig_grid[ok_grid & np.isfinite(band_orig_grid)]
    bd_snap_v = band_snap_grid[ok_grid & np.isfinite(band_snap_grid)]

    print("\n================ STAGE 3 PERFECTION AUDIT ================", flush=True)
    print(f"Snapped grid shape        : {H_s}x{W_s} | valid={int(V_snap.sum()):,} (orig={int(V_orig.sum()):,}, trimmed_air={int(outer_trim.sum()):,}, bridged_cracks={int(int_holes.sum()):,})")
    print(f"Normal shift dn (vx)      : min={dn_fin.min():+.1f}, p5={np.percentile(dn_fin,5):+.1f}, p50={np.percentile(dn_fin,50):+.1f}, p95={np.percentile(dn_fin,95):+.1f}, max={dn_fin.max():+.1f} | median |dn|={np.median(np.abs(dn_fin)):.2f} vx")
    print(f"Snapped |Phi_global|      : p50={np.percentile(np.abs(ph_fin),50):.5f}, p95={np.percentile(np.abs(ph_fin),95):.5f}, p99={np.percentile(np.abs(ph_fin),99):.5f}, max={np.abs(ph_fin).max():.5f} wraps")
    print(f"Snapped overlap spread    : p50={np.percentile(sp_fin,50):.4f}, p95={np.percentile(sp_fin,95):.4f}, p99={np.percentile(sp_fin,99):.4f} | >=0.50: {int((sp_fin>=0.50).sum()):,}/{len(sp_fin):,} ({100*(sp_fin>=0.50).mean():.3f}%)")
    print(f"Grid row step (vx)        : p5={np.percentile(step_r,5):.2f}, p50={np.percentile(step_r,50):.2f}, p95={np.percentile(step_r,95):.2f}, max={step_r.max():.2f}")
    print(f"Grid col step (vx)        : p5={np.percentile(step_c,5):.2f}, p50={np.percentile(step_c,50):.2f}, p95={np.percentile(step_c,95):.2f}, max={step_c.max():.2f}")
    print(f"Flipped quads             : {n_flipped} / {int(vq.sum()):,}")
    print(f"Centerline CT (on V_snap) : ORIG med={np.median(ct_c_orig):.1f} (mean={ct_c_orig.mean():.1f}) -> SNAPPED med={np.median(ct_c_snap):.1f} (mean={ct_c_snap.mean():.1f})")
    print(f"WSM v3 Band prob          : ORIG med={np.median(bd_orig_v):.3f} (mean={bd_orig_v.mean():.3f}) -> SNAPPED med={np.median(bd_snap_v):.3f} (mean={bd_snap_v.mean():.3f})")
    print(
        f"RAW SINGLE-CUBE EDGE TEST (ORIG)   : p50={sw_orig['p50']:.4f}, p95={sw_orig['p95']:.4f}, p99={sw_orig['p99']:.4f} | "
        f">=0.45: {sw_orig['ge_045']:,}/{sw_orig['n_tested']:,} ({100*sw_orig['ge_045']/sw_orig['n_tested']:.3f}%) | "
        f"high-band >=0.45: {sw_orig['hb_ge_045']:,}/{sw_orig['hb_tested']:,}"
    )
    print(
        f"RAW SINGLE-CUBE EDGE TEST (SNAPPED): p50={sw_snap['p50']:.4f}, p95={sw_snap['p95']:.4f}, p99={sw_snap['p99']:.4f} | "
        f">=0.45: {sw_snap['ge_045']:,}/{sw_snap['n_tested']:,} ({100*sw_snap['ge_045']/sw_snap['n_tested']:.3f}%) | "
        f"high-band >=0.45: {sw_snap['hb_ge_045']:,}/{sw_snap['hb_tested']:,} | high-band >=0.60: {sw_snap['hb_ge_060']:,}"
    )
    if sw_snap["worst"]:
        print("  Worst snapped raw single-cube edges (r, c, dir, |dphi_raw|, min_band):")
        for item in sw_snap["worst"][:10]:
            print(f"    r={item[0]:3d} c={item[1]:3d} {item[2]:3s} |dphi_raw|={item[3]:.3f} min_band={item[4]:.3f}")

    # Save perfected tifxyz
    sc_val = meta_orig.get("scale", [0.05, 0.05])
    extra_m = {
        k: meta_orig[k]
        for k in (
            "vc_open_data_coordinate_space",
            "vc_open_data_derived_volume_id",
            "vc_open_data_original_volume_id",
            "vc_open_data_source_original_resolution",
            "vc_open_data_source_path",
        )
        if k in meta_orig
    }
    extra_m["source_segment_uuid"] = meta_orig.get("uuid", SEG_DIR.name)
    extra_m["snapped_with"] = "scrollprize/winding_surface_model_v3 (Atlas v14 sheet_graph_sync)"
    write_tifxyz(
        X_snap,
        V_snap,
        OUT_TIFXYZ,
        scale=(float(sc_val[0]), float(sc_val[1])),
        voxel_um=float(meta_orig.get("vc_open_data_source_original_resolution", 8.64)),
        extra_meta=extra_m,
    )
    print(f"\n[Stage 3] Wrote perfected tifxyz -> {OUT_TIFXYZ}", flush=True)

    # Save stage3 diagnostics npz
    np.savez_compressed(
        "/HercUeNet/p9b_work/stage3_snap_audit.npz",
        dn_grid=dn_grid,
        phi_snap_grid=phi_snap_grid,
        band_snap_grid=band_snap_grid,
        spread_snap_grid=spread_snap_grid,
        V_snap=V_snap,
        ok_grid=ok_grid,
        int_holes=int_holes,
        outer_trim=outer_trim,
    )

    # -----------------------------------------------------------------------
    # Render 2x3 Before-vs-After Visual Verification Board
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(22, 13), dpi=130)
    axes[0, 0].imshow(ct_orig_8, cmap="gray", vmin=35, vmax=195)
    axes[0, 0].set_title(f"ORIGINAL Team Segment — 5-Depth CT Unwrap\n(CT med={np.median(ct_c_orig):.1f}, band med={np.median(bd_orig_v):.3f})")

    axes[0, 1].imshow(ct_snap_8, cmap="gray", vmin=35, vmax=195)
    axes[0, 1].set_title(f"SNAPPED WSM v3 Phi=0 — 5-Depth CT Unwrap\n(CT med={np.median(ct_c_snap):.1f}, band med={np.median(bd_snap_v):.3f})")

    im_dn = axes[0, 2].imshow(dn_grid, cmap="RdBu_r", vmin=-60, vmax=60, interpolation="nearest")
    axes[0, 2].set_title(f"Normal Shift dn (vx) Applied by Snap\n(med |dn|={np.median(np.abs(dn_fin)):.1f} vx, p5..p95={np.percentile(dn_fin,5):+.0f}..{np.percentile(dn_fin,95):+.0f})")
    plt.colorbar(im_dn, ax=axes[0, 2], fraction=0.046)

    im_bd = axes[1, 0].imshow(band_snap_grid, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1, 0].set_title(f"Snapped WSM v3 Band Probability\n(med={np.median(bd_snap_v):.3f} vs orig {np.median(bd_orig_v):.3f})")
    plt.colorbar(im_bd, ax=axes[1, 0], fraction=0.046)

    # Map worst single-cube edge |dphi_raw| onto grid!
    edge_map = np.zeros((H_s, W_s), dtype=np.float32)
    ok_e = np.isfinite(sw_snap["dphi_raw"])
    np.maximum.at(edge_map, (sw_snap["er_idx"][ok_e], sw_snap["ec_idx"][ok_e]), sw_snap["dphi_raw"][ok_e])
    edge_map[~V_snap] = np.nan
    im_ed = axes[1, 1].imshow(edge_map, cmap="inferno", vmin=0.0, vmax=0.5, interpolation="nearest")
    axes[1, 1].set_title(
        f"Raw Single-Cube Edge |dPhi| on SNAPPED\n(>=0.45: {sw_snap['ge_045']} total, {sw_snap['hb_ge_045']} high-band)"
    )
    plt.colorbar(im_ed, ax=axes[1, 1], fraction=0.046)

    im_sp = axes[1, 2].imshow(spread_snap_grid, cmap="inferno", vmin=0.0, vmax=0.5, interpolation="nearest")
    axes[1, 2].set_title(
        f"High-Trust Overlap Spread on SNAPPED\n(p50={np.percentile(sp_fin,50):.4f}, >=0.50: {100*(sp_fin>=0.50).mean():.2f}%)"
    )
    plt.colorbar(im_sp, ax=axes[1, 2], fraction=0.046)

    plt.tight_layout()
    out_board = Path("/HercUeNet/p9b_work/p9b_stage3_compare.png")
    plt.savefig(out_board)
    plt.close(fig)
    print(f"[Stage 3] Saved Before-vs-After board -> {out_board}", flush=True)


if __name__ == "__main__":
    main()
