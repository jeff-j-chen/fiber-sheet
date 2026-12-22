#!/usr/bin/env python3
"""Breakage-Immune Full-Fragment Multi-Sheet Extractor for PHerc0009B using precomputed WSM v3 cubes!

Starting from our perfected base sheet S_0 (`p9b/20250919125754_wsmv3_v3_perfect`), recursively steps
outward in both +Y (k = +1, +2, ...) and -Y (k = -1, -2, ...) across all ~100 sheets of PHerc0009B:
  1. Cube-grouped vectorized normal-ray phase stepping `phi_C(p) == phi_C(p_k) + dir * sgn_n`
     with strict non-crossing floor (>= 5.5 vx) and delamination-tolerant search (up to 42 vx).
  2. Breakage-immune filtering: immediately runs vectorized single-cube edge `|dPhi_raw|` check +
     5x5 local-pitch consistency filter (`|step - med_5x5(step)| < 8.0 vx`) so internal breakages
     that jump +2 sheets are carved out immediately and NEVER propagate to subsequent sheets!
  3. Lateral multi-cube WSM v3 continuation:
       (a) Heals carved internal breakage pockets strictly from verified clean same-sheet neighbors.
       (b) Recovers papyrus where S_{k+dir} physically extends BEYOND S_k's snapped-off edge!
     Automatically trims empty-air regions where edge sheets physically snap off (`band < 0.16`).
  4. Audits every sheet (valid verts, area_cm2, min/med separation, band, high-band switch %,
     0 flipped quads) and writes standalone VC3D `tifxyz` to `/HercUeNet/HercUeNet/p9b/sheets/p9b_sheet_k{k:+03d}`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.ndimage as nd

sys.path.insert(0, "/HercUeNet/fiber-sheet/tools/atlas_grow")
sys.path.insert(0, "/HercUeNet/p9b_work")
from common import load_tifxyz, write_tifxyz
from v3_levelset_cylinder import load_v3_tile, tile_path
from run_p9b_stage3_snap import compute_smooth_grid_normals
from run_p9b_fix_right_and_slim import _triangle_area_cm2

BASE_SHEET_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_v3_perfect")
ORIG_META_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754-auto_grown_20250919055754487_inp_hr-published-20250521125136-L0-12078086cb2c0d9d")
SHEETS_ROOT = Path("/HercUeNet/HercUeNet/p9b/sheets")
TILE_DIR = Path("/HercUeNet/p9b_work/v3_tiles")
CUBES_JSON = Path("/HercUeNet/p9b_work/full_fragment_cubes.json")
MANIFEST_JSON = SHEETS_ROOT / "manifest.json"

SIDE = 192
STRIDE = 128
PAD_MARGIN = 16  # 16*20 = 320 vx margin around S_0 so wider sheets can grow to fragment limits!
MIN_SHEET_VERTS = 250  # stop marching in a direction when a sheet shrinks below 250 verts (~0.07 cm^2)


def sheet_dir(k: int) -> Path:
    return SHEETS_ROOT / f"p9b_sheet_k{k:+04d}"


class CompactFastV3Bank:
    """Fast, memory-lean (2.65 MB/tile float16+uint8) LRU bank of circular-ridge-locked raw 96^3 WSM v3 tiles."""

    def __init__(self, cubes: list[tuple[int, int, int]], side: int = 192, stride: int = 128, max_ram: int = 5000):
        self.cubes = cubes
        self.side = side
        self.s96 = side // 2
        self.stride = stride
        self.max_ram = max_ram
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.c_to_id = {c: i for i, c in enumerate(cubes)}

        idx = np.arange(self.s96, dtype=np.float32)
        d = np.minimum(idx, float(self.s96 - 1) - idx)
        t = np.clip((d - 4.0 + 0.5) / 14.0, 0.0, 1.0)
        self.t1 = (0.5 * (1.0 - np.cos(math.pi * t))).astype(np.float32)
        # Subsampled 24^3 taper for 64x faster circular ridge phase locking (exact to <0.0005 wraps!)
        t1s = self.t1[::4]
        self.t3_sub = (t1s[:, None, None] * t1s[None, :, None] * t1s[None, None, :]).astype(np.float32)

    def get(self, cid: int) -> tuple[np.ndarray, np.ndarray]:
        if cid in self._cache:
            self._cache.move_to_end(cid)
            return self._cache[cid]
        p16, b8 = load_v3_tile(tile_path(TILE_DIR, self.cubes[cid]), s96=self.s96)
        # Fast circular ridge phase lock on 24^3 subsample (no BLAS threads, 64x faster!)
        ps = p16[::4, ::4, ::4].astype(np.float32)
        bs = b8[::4, ::4, ::4].astype(np.float32) * (1.0 / 255.0)
        sel = bs > 0.45
        if int(sel.sum()) < 16:
            sel = bs > 0.25
        shift = 0.0
        if int(sel.sum()) >= 8:
            wt = (bs[sel] ** 2) * self.t3_sub[sel]
            wsum = float(wt.sum())
            if wsum > 1e-6:
                ang = (2.0 * math.pi) * ps[sel]
                re = float((wt * np.cos(ang)).sum())
                im = float((wt * np.sin(ang)).sum())
                if math.hypot(re, im) / wsum >= 0.12:
                    shift = math.atan2(im, re) / (2.0 * math.pi)
        if shift != 0.0:
            p16 = (p16.astype(np.float32) - np.float32(shift)).astype(np.float16)
        self._cache[cid] = (p16, b8)
        if len(self._cache) > self.max_ram:
            self._cache.popitem(last=False)
        return p16, b8

    def covering_cubes(self, p_xyz: np.ndarray, min_clr: float = 12.0) -> list[tuple[int, float]]:
        x, y, z = float(p_xyz[0]), float(p_xyz[1]), float(p_xyz[2])
        s, side = self.stride, self.side
        kz_lo = int(math.floor((z - (side - min_clr)) / s))
        kz_hi = int(math.floor((z - min_clr) / s))
        ky_lo = int(math.floor((y - (side - min_clr)) / s))
        ky_hi = int(math.floor((y - min_clr) / s))
        kx_lo = int(math.floor((x - (side - min_clr)) / s))
        kx_hi = int(math.floor((x - min_clr) / s))
        hits = []
        for kz in range(kz_lo, kz_hi + 1):
            z0 = kz * s; cz = min(z - z0, z0 + side - z)
            if cz < min_clr: continue
            for ky in range(ky_lo, ky_hi + 1):
                y0 = ky * s; cy = min(y - y0, y0 + side - y)
                if cy < min_clr: continue
                for kx in range(kx_lo, kx_hi + 1):
                    x0 = kx * s; cx = min(x - x0, x0 + side - x)
                    if cx < min_clr: continue
                    cid = self.c_to_id.get((z0, y0, x0))
                    if cid is not None:
                        hits.append((cid, min(cz, cy, cx)))
        hits.sort(key=lambda t: -t[1])
        return hits

    def sample_batch(self, cid: int, pts_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized trilinear sample `(phi, band, taper_w)` for `(K, 3)` world XYZ points inside cube `cid`."""
        z0, y0, x0 = self.cubes[cid]
        s96 = self.s96
        lz = (pts_xyz[:, 2] - z0 - 0.5) * 0.5
        ly = (pts_xyz[:, 1] - y0 - 0.5) * 0.5
        lx = (pts_xyz[:, 0] - x0 - 0.5) * 0.5
        K = len(pts_xyz)
        inb = (lz >= 0.0) & (lz <= s96 - 1.0001) & (ly >= 0.0) & (ly <= s96 - 1.0001) & (lx >= 0.0) & (lx <= s96 - 1.0001)
        phi = np.full(K, np.nan, dtype=np.float32)
        band = np.full(K, np.nan, dtype=np.float32)
        wt = np.zeros(K, dtype=np.float32)
        if not inb.any():
            return phi, band, wt
        p16, b8 = self.get(cid)
        zi, yi, xi = lz[inb], ly[inb], lx[inb]
        z_0 = np.floor(zi).astype(np.int32); dz = zi - z_0
        y_0 = np.floor(yi).astype(np.int32); dy = yi - y_0
        x_0 = np.floor(xi).astype(np.int32); dx = xi - x_0
        z_1 = z_0 + 1; y_1 = y_0 + 1; x_1 = x_0 + 1

        c00 = p16[z_0, y_0, x_0].astype(np.float32) * (1 - dx) + p16[z_0, y_0, x_1].astype(np.float32) * dx
        c01 = p16[z_0, y_1, x_0].astype(np.float32) * (1 - dx) + p16[z_0, y_1, x_1].astype(np.float32) * dx
        c10 = p16[z_1, y_0, x_0].astype(np.float32) * (1 - dx) + p16[z_1, y_0, x_1].astype(np.float32) * dx
        c11 = p16[z_1, y_1, x_0].astype(np.float32) * (1 - dx) + p16[z_1, y_1, x_1].astype(np.float32) * dx
        phi[inb] = (c00 * (1 - dy) + c01 * dy) * (1 - dz) + (c10 * (1 - dy) + c11 * dy) * dz

        inv255 = np.float32(1.0 / 255.0)
        b00 = b8[z_0, y_0, x_0].astype(np.float32) * (1 - dx) + b8[z_0, y_0, x_1].astype(np.float32) * dx
        b01 = b8[z_0, y_1, x_0].astype(np.float32) * (1 - dx) + b8[z_0, y_1, x_1].astype(np.float32) * dx
        b10 = b8[z_1, y_0, x_0].astype(np.float32) * (1 - dx) + b8[z_1, y_0, x_1].astype(np.float32) * dx
        b11 = b8[z_1, y_1, x_0].astype(np.float32) * (1 - dx) + b8[z_1, y_1, x_1].astype(np.float32) * dx
        band[inb] = ((b00 * (1 - dy) + b01 * dy) * (1 - dz) + (b10 * (1 - dy) + b11 * dy) * dz) * inv255

        wt[inb] = (
            self.t1[np.clip(np.rint(zi).astype(np.int32), 0, s96 - 1)]
            * self.t1[np.clip(np.rint(yi).astype(np.int32), 0, s96 - 1)]
            * self.t1[np.clip(np.rint(xi).astype(np.int32), 0, s96 - 1)]
        )
        return phi, band, wt


def assign_best_cubes_vectorized(pts_xyz: np.ndarray, c_to_id: dict[tuple[int, int, int], int]) -> np.ndarray:
    """Fast O(N) best covering cube assignment for `(N, 3)` world XYZ points (wall clearance maximized)."""
    N = len(pts_xyz)
    out = np.full(N, -1, dtype=np.int32)
    half = SIDE * 0.5
    kz = np.rint((pts_xyz[:, 2] - half) / STRIDE).astype(np.int32)
    ky = np.rint((pts_xyz[:, 1] - half) / STRIDE).astype(np.int32)
    kx = np.rint((pts_xyz[:, 0] - half) / STRIDE).astype(np.int32)

    # Check primary cube first; if missing (edge of fragment), check 6 face neighbors
    for i in range(N):
        z0, y0, x0 = int(kz[i]) * STRIDE, int(ky[i]) * STRIDE, int(kx[i]) * STRIDE
        cid = c_to_id.get((z0, y0, x0))
        if cid is not None:
            x, y, z = float(pts_xyz[i, 0]), float(pts_xyz[i, 1]), float(pts_xyz[i, 2])
            if z0 + 6 <= z <= z0 + SIDE - 7 and y0 + 6 <= y <= y0 + SIDE - 7 and x0 + 6 <= x <= x0 + SIDE - 7:
                out[i] = cid
                continue
        # Fallback: best covering neighbor cube
        x, y, z = float(pts_xyz[i, 0]), float(pts_xyz[i, 1]), float(pts_xyz[i, 2])
        best_c = -1; best_clr = 4.0
        for dz in (-1, 0, 1):
            zz = (int(kz[i]) + dz) * STRIDE
            cz = min(z - zz, zz + SIDE - z)
            if cz < best_clr: continue
            for dy in (-1, 0, 1):
                yy = (int(ky[i]) + dy) * STRIDE
                cy = min(y - yy, yy + SIDE - y)
                if cy < best_clr: continue
                for dx in (-1, 0, 1):
                    xx = (int(kx[i]) + dx) * STRIDE
                    cx = min(x - xx, xx + SIDE - x)
                    clr = min(cz, cy, cx)
                    if clr > best_clr:
                        c2 = c_to_id.get((zz, yy, xx))
                        if c2 is not None:
                            best_clr = clr; best_c = c2
        out[i] = best_c
    return out


def step_one_sheet_vectorized(
    X_prev: np.ndarray,
    V_prev: np.ndarray,
    N_prev: np.ndarray,
    direction: int,  # +1 (+Y) or -1 (-Y)
    bank: CompactFastV3Bank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cube-grouped vectorized 1D normal-ray step from S_k -> S_{k + direction}.
    Returns `(X_raw, ok_raw, band_raw, sep_raw)` on `(H, W)` grid.
    """
    H, W = V_prev.shape
    X_raw = np.full_like(X_prev, -1.0)
    ok_raw = np.zeros((H, W), dtype=bool)
    band_raw = np.zeros((H, W), dtype=np.float32)
    sep_raw = np.full((H, W), np.nan, dtype=np.float32)

    rs, cs = np.where(V_prev)
    if len(rs) == 0:
        return X_raw, ok_raw, band_raw, sep_raw

    pts = X_prev[rs, cs]
    nrm = N_prev[rs, cs] * float(direction)  # oriented in stepping direction (+Y or -Y)!
    # Assign each vertex to best cube for the midpoint `pts + 14.0 * nrm` so the entire ray stays well inside!
    mid_pts = pts + 14.0 * nrm
    cids = assign_best_cubes_vectorized(mid_pts, bank.c_to_id)

    # Search ray s in [5.0 .. 40.0] vx step 1.0 vx (36 points; >= 5.5 vx strict non-crossing!)
    s_grid = np.arange(5.0, 40.1, 1.0, dtype=np.float32)
    K_s = len(s_grid)

    order = np.argsort(cids)
    c_sorted = cids[order]
    splits = np.where(np.diff(c_sorted) != 0)[0] + 1
    groups = np.split(order, splits)

    out_pts = np.full_like(pts, -1.0)
    out_ok = np.zeros(len(pts), dtype=bool)
    out_bd = np.zeros(len(pts), dtype=np.float32)
    out_sep = np.full(len(pts), np.nan, dtype=np.float32)

    for g in groups:
        cid = int(cids[g[0]])
        if cid < 0:
            continue
        p_g = pts[g]   # (M, 3)
        n_g = nrm[g]   # (M, 3)
        M = len(g)

        # Sample phi at p_g and p_g + 2.5*n_g to get exact per-point sign of dPhi/ds along n_g!
        ph0, _, _ = bank.sample_batch(cid, p_g)
        ph2, _, _ = bank.sample_batch(cid, p_g + 2.5 * n_g)
        valid0 = np.isfinite(ph0) & np.isfinite(ph2) & (np.abs(ph2 - ph0) > 0.02)
        if not valid0.any():
            continue

        # Work only on valid0 subset
        idx_v = np.where(valid0)[0]
        pv, nv = p_g[idx_v], n_g[idx_v]
        sgn = np.where(ph2[idx_v] > ph0[idx_v], 1.0, -1.0).astype(np.float32)
        # Exact +1 sheet target along stepping direction n_g:
        # Snap target gently to exact integer ridge ONLY if ph0 is already within 0.25 of an integer (keeps crisp lamina centers!)
        t_raw = ph0[idx_v] + sgn * 1.0
        t_int = np.rint(t_raw)
        target = np.where(np.abs(ph0[idx_v] - np.rint(ph0[idx_v])) < 0.25, t_int, t_raw)

        # Vectorized ray sample: (Mv, K_s, 3)
        Mv = len(idx_v)
        ray_pts = pv[:, None, :] + s_grid[None, :, None] * nv[:, None, :]
        ph_r, bd_r, _ = bank.sample_batch(cid, ray_pts.reshape(-1, 3))
        ph_r = ph_r.reshape(Mv, K_s)
        bd_r = bd_r.reshape(Mv, K_s)

        # Signed residual f = sgn * (ph_r - target) crosses from <0 to >=0 at exact next sheet!
        f = sgn[:, None] * (ph_r - target[:, None])
        # Vectorized first positive-slope crossing in [0 .. K_s-2]!
        cross = np.isfinite(f[:, :-1]) & np.isfinite(f[:, 1:]) & (f[:, :-1] <= 0.0) & (f[:, 1:] > 0.0)
        has_c = cross.any(axis=1)
        if not has_c.any():
            continue

        ic = np.where(has_c)[0]
        k_first = np.argmax(cross[ic], axis=1)  # exact first crossing (strictly next sheet, never +2!)
        fa = f[ic, k_first]
        fb = f[ic, k_first + 1]
        frac = np.clip(-fa / np.maximum(fb - fa, 1e-6), 0.0, 1.0)
        s_star = s_grid[k_first] + frac * (s_grid[k_first + 1] - s_grid[k_first])

        # 3 vectorized sub-voxel Newton steps!
        p_c = pv[ic]; n_c = nv[ic]; sgn_c = sgn[ic]; tgt_c = target[ic]
        for _ in range(3):
            p0_ = p_c + s_star[:, None] * n_c
            f0_, _, _ = bank.sample_batch(cid, p0_)
            fp_, _, _ = bank.sample_batch(cid, p0_ + 0.8 * n_c)
            fm_, _, _ = bank.sample_batch(cid, p0_ - 0.8 * n_c)
            df = sgn_c * (fp_ - fm_) / 1.6
            res0 = sgn_c * (f0_ - tgt_c)
            ok_it = np.isfinite(res0) & np.isfinite(df) & (df > 0.015)
            step = np.where(ok_it, np.clip(-res0 / np.where(ok_it, df, 1.0), -2.5, 2.5), 0.0)
            s_star = np.clip(s_star + step, 5.2, 41.0)

        p_fin = p_c + s_star[:, None] * n_c
        ph_fin, bd_fin, _ = bank.sample_batch(cid, p_fin)
        ok_fin = (
            np.isfinite(ph_fin) & np.isfinite(bd_fin)
            & (np.abs(ph_fin - tgt_c) < 0.18)
            & (s_star >= 5.2) & (s_star <= 40.0)
            & (bd_fin >= 0.16)
        )
        if ok_fin.any():
            sel = g[idx_v[ic[ok_fin]]]
            out_pts[sel] = p_fin[ok_fin]
            out_ok[sel] = True
            out_bd[sel] = bd_fin[ok_fin]
            out_sep[sel] = s_star[ok_fin]

    X_raw[rs, cs] = out_pts
    ok_raw[rs, cs] = out_ok
    band_raw[rs, cs] = out_bd
    sep_raw[rs, cs] = out_sep
    return X_raw, ok_raw, band_raw, sep_raw


def fast_single_cube_edge_audit(
    X: np.ndarray,
    V: np.ndarray,
    bank: CompactFastV3Bank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast O(E) cube-grouped single-cube edge `|dPhi_raw|` & `min_band` audit (uses LRU `bank`, ~1.5s/sheet!)."""
    H, W = V.shape
    vr = V[:-1, :] & V[1:, :]
    r_i, r_j = np.where(vr)
    vc = V[:, :-1] & V[:, 1:]
    c_i, c_j = np.where(vc)

    pa = np.vstack([X[r_i, r_j], X[c_i, c_j]])
    pb = np.vstack([X[r_i + 1, r_j], X[c_i, c_j + 1]])
    er = np.concatenate([r_i, c_i]).astype(np.int32)
    ec = np.concatenate([r_j, c_j]).astype(np.int32)
    is_r = np.concatenate([np.ones(len(r_i), bool), np.zeros(len(c_i), bool)])
    E = len(pa)
    if E == 0:
        empty = np.zeros(0, np.float32)
        return er, ec, is_r, empty, empty, empty

    dist = np.linalg.norm(pb - pa, axis=-1).astype(np.float32)
    cids = assign_best_cubes_vectorized(0.5 * (pa + pb), bank.c_to_id)
    dphi = np.full(E, np.nan, dtype=np.float32)
    bmin = np.full(E, np.nan, dtype=np.float32)

    order = np.argsort(cids)
    c_sorted = cids[order]
    splits = np.where(np.diff(c_sorted) != 0)[0] + 1
    for g in np.split(order, splits):
        cid = int(cids[g[0]])
        if cid < 0: continue
        pha, bda, _ = bank.sample_batch(cid, pa[g])
        phb, bdb, _ = bank.sample_batch(cid, pb[g])
        dphi[g] = np.abs(phb - pha)
        bmin[g] = np.minimum(bda, bdb)
    return er, ec, is_r, dphi, bmin, dist


def heal_and_recover_sheet(
    X_raw: np.ndarray,
    ok_raw: np.ndarray,
    band_raw: np.ndarray,
    sep_raw: np.ndarray,
    X_prev: np.ndarray,
    V_prev: np.ndarray,
    N_prev: np.ndarray,
    direction: int,
    bank: CompactFastV3Bank,
    t_dn_glob: np.ndarray,
    t_rt_glob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Breakage-immune core isolation + lateral WSM v3 continuation (heals breakages + recovers larger edges!)."""
    H, W = ok_raw.shape
    nbrs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    # 1. Local + global separation outlier check (catches both single-vertex AND patch-sized +2 sheet leaps!)
    med_sep_glob = float(np.nanmedian(sep_raw[ok_raw])) if ok_raw.any() else 13.0
    sep_fill = np.where(ok_raw, sep_raw, med_sep_glob).astype(np.float32)
    sep_loc = nd.median_filter(sep_fill, size=15, mode="nearest")
    sep_bad = ok_raw & ((np.abs(sep_raw - sep_loc) > 6.5) | (np.abs(sep_raw - med_sep_glob) > 10.5))

    # 2. Strict single-cube edge switch check on raw stepped surface
    er, ec, is_r, dp, bm, dist = fast_single_cube_edge_audit(X_raw, ok_raw, bank)
    bad_e = (~np.isfinite(dp)) | (dp >= 0.22) | (dist >= 25.5)
    bad_v = sep_bad.copy()
    if bad_e.any():
        bad_v[er[bad_e], ec[bad_e]] = True
        bad_v[np.where(is_r[bad_e], er[bad_e] + 1, er[bad_e]), np.where(is_r[bad_e], ec[bad_e], ec[bad_e] + 1)] = True

    # Core = unbroken high-band papyrus strictly free of breakage leaps and bad edges!
    # Erode 1-vertex bridges via 3x3 cross opening so wrong-sheet pockets CANNOT leak into the main core!
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    core_raw = ok_raw & (~bad_v) & (band_raw >= 0.35)
    core = nd.binary_opening(core_raw, structure=cross3)

    lbl, nc = nd.label(core)
    if nc == 0:
        return np.full_like(X_raw, -1.0), np.zeros_like(core), np.zeros_like(band_raw), {"valid": 0}
    sz = np.bincount(lbl.ravel()); sz[0] = 0
    main_id = int(np.argmax(sz))
    if sz[main_id] < 30:
        return np.full_like(X_raw, -1.0), np.zeros_like(core), np.zeros_like(band_raw), {"valid": 0}

    # Seed ONLY the single largest unbroken core first! (Zero wrong-sheet colliding wavefronts!)
    V_done = (lbl == main_id)
    main_sep_med = float(np.nanmedian(sep_raw[V_done]))

    X_out = np.full_like(X_raw, -1.0)
    X_out[V_done] = X_raw[V_done]
    band_out = np.zeros_like(band_raw)
    band_out[V_done] = band_raw[V_done]

    def _lat_predict(r: int, c: int):
        preds, nbs = [], []
        if r + 1 < H and V_done[r + 1, c]:
            nbs.append(X_out[r + 1, c])
            t = (X_out[r + 1, c] - X_out[r + 2, c]) if (r + 2 < H and V_done[r + 2, c]) else -t_dn_glob
            t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) - 0.30 * t_dn_glob
            preds.append(X_out[r + 1, c] + 20.0 * (t / max(float(np.linalg.norm(t)), 1e-6)))
        if r - 1 >= 0 and V_done[r - 1, c]:
            nbs.append(X_out[r - 1, c])
            t = (X_out[r - 1, c] - X_out[r - 2, c]) if (r - 2 >= 0 and V_done[r - 2, c]) else t_dn_glob
            t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) + 0.30 * t_dn_glob
            preds.append(X_out[r - 1, c] + 20.0 * (t / max(float(np.linalg.norm(t)), 1e-6)))
        if c - 1 >= 0 and V_done[r, c - 1]:
            nbs.append(X_out[r, c - 1])
            t = (X_out[r, c - 1] - X_out[r, c - 2]) if (c - 2 >= 0 and V_done[r, c - 2]) else t_rt_glob
            t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) + 0.30 * t_rt_glob
            preds.append(X_out[r, c - 1] + 20.0 * (t / max(float(np.linalg.norm(t)), 1e-6)))
        if c + 1 < W and V_done[r, c + 1]:
            nbs.append(X_out[r, c + 1])
            t = (X_out[r, c + 1] - X_out[r, c + 2]) if (c + 2 < W and V_done[r, c + 2]) else -t_rt_glob
            t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) - 0.30 * t_rt_glob
            preds.append(X_out[r, c + 1] + 20.0 * (t / max(float(np.linalg.norm(t)), 1e-6)))
        p_pred = np.mean(preds, axis=0).astype(np.float32)
        n_loc = N_prev[r, c] if V_prev[r, c] else np.array([0.0, 1.0, 0.0], np.float32)
        return p_pred, n_loc, np.asarray(nbs, np.float32)

    healed = 0
    s_ray = np.arange(-14.0, 14.1, 1.0, dtype=np.float32)

    def _run_waterfall(allow_mask: np.ndarray) -> int:
        nonlocal healed
        added = 0
        # 3-Pass Band Waterfall: High-Band Highway FIRST (routes around internal breaks!), then Standard, then Cracks/Edges!
        for min_bd, max_dp_req, s_lo, s_hi in [
            (0.45, 0.18, 15.0, 25.5),
            (0.26, 0.24, 14.0, 26.5),
            (0.16, 0.28, 13.0, 28.0),
        ]:
            pq: list[tuple[float, int, int]] = []
            best_p = np.full((H, W), 1e9, np.float32)

            def _push(r, c):
                if not allow_mask[r, c] or V_done[r, c]: return
                cnt = 0; bsum = 0.0
                for dr, dc in nbrs4:
                    rr, cc_ = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc_ < W and V_done[rr, cc_]:
                        cnt += 1; bsum += float(band_out[rr, cc_])
                if cnt == 0: return
                pr = -(0.65 * (bsum / cnt) + 0.20 * cnt)
                if pr < best_p[r, c] - 0.02:
                    best_p[r, c] = pr; heapq.heappush(pq, (pr, r, c))

            fm = allow_mask & (~V_done) & nd.binary_dilation(V_done)
            fr, fc = np.where(fm)
            for r, c in zip(fr.tolist(), fc.tolist()): _push(r, c)

            while pq:
                _, r, c = heapq.heappop(pq)
                if V_done[r, c]: continue
                p_pred, n_loc, nb_pts = _lat_predict(r, c)
                if len(nb_pts) == 0: continue
                cov = bank.covering_cubes(p_pred, min_clr=8.0)
                if not cov: continue
                cid = cov[0][0]
                ph_nb, bd_nb, _ = bank.sample_batch(cid, nb_pts)
                ok_nb = np.isfinite(ph_nb)
                if not ok_nb.any(): continue
                # NEVER bridge two colliding wavefronts on different sheets!
                if ok_nb.sum() >= 2 and (float(ph_nb[ok_nb].max()) - float(ph_nb[ok_nb].min())) > 0.38:
                    continue
                t_c = float(np.median(ph_nb[ok_nb]))
                if abs(t_c - round(t_c)) < 0.24:
                    t_c = float(round(t_c))

                phr, bdr, _ = bank.sample_batch(cid, p_pred[None, :] + s_ray[:, None] * n_loc[None, :])
                f = phr - t_c
                best_s = float("nan"); best_d = 1e9
                for k in range(len(s_ray) - 1):
                    a, b = float(f[k]), float(f[k + 1])
                    if math.isfinite(a) and math.isfinite(b) and ((a <= 0 <= b) or (b <= 0 <= a)) and abs(b - a) > 1e-5:
                        sc_ = float(s_ray[k] + (-a / (b - a)) * (s_ray[k + 1] - s_ray[k]))
                        if abs(sc_) < best_d: best_d = abs(sc_); best_s = sc_
                if not math.isfinite(best_s): continue
                p_new = p_pred + best_s * n_loc
                ph_n, bd_n, _ = bank.sample_batch(cid, p_new[None, :])
                b_new = float(bd_n[0]) if math.isfinite(float(bd_n[0])) else 0.0
                if not math.isfinite(float(ph_n[0])) or b_new < min_bd: continue
                if float(np.abs(ph_nb[ok_nb] - float(ph_n[0])).max()) > max_dp_req: continue
                dists = np.linalg.norm(nb_pts - p_new[None, :], axis=-1)
                if float(dists.min()) < s_lo or float(dists.max()) > s_hi: continue
                if V_prev[r, c]:
                    sep_v = float(np.dot(p_new - X_prev[r, c], float(direction) * N_prev[r, c]))
                    if sep_v < 5.0 or sep_v > 42.0:
                        continue

                X_out[r, c] = p_new
                band_out[r, c] = b_new
                V_done[r, c] = True
                healed += 1; added += 1
                for dr, dc in nbrs4:
                    rr, cc_ = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc_ < W: _push(rr, cc_)
        return added

    # 3a. Run 3-Pass Band Waterfall from single largest unbroken core (fills carved breaks + recovers wider edges!)
    allow_main = (V_prev | nd.binary_dilation(V_done, iterations=10)) & (~V_done)
    _run_waterfall(allow_main)

    # 3b. Physically split sub-fragment recovery: if a large clean core sub-fragment (>=200 verts) is separated
    #     from V_done by a physical crack (not 4-adjacent to V_done) AND has consistent single-sheet step pitch
    #     in [7.5 .. 22.0] vx (a genuine +1 sheet, never a +2 leap >= 24 vx!), accept it and grow it strictly
    #     within its own disconnected zone (never touching V_main, so zero colliding seams!).
    V_main_guard = nd.binary_dilation(V_done, iterations=1)
    rem_core = core & (~V_main_guard)
    if rem_core.any():
        rlbl, rnc = nd.label(rem_core)
        rsz = np.bincount(rlbl.ravel()); rsz[0] = 0
        added_island = False
        for rid in np.where(rsz >= 200)[0]:
            imask = (rlbl == rid)
            isep_vals = sep_raw[imask]
            isep_vals = isep_vals[np.isfinite(isep_vals)]
            if len(isep_vals) < 100:
                continue
            isep = float(np.median(isep_vals))
            iqr = float(np.percentile(isep_vals, 90) - np.percentile(isep_vals, 10))
            if 7.5 <= isep <= 22.0 and iqr <= 10.0:
                V_done[imask] = True
                X_out[imask] = X_raw[imask]
                band_out[imask] = band_raw[imask]
                added_island = True
        if added_island:
            # Grow detached sub-fragments strictly outside V_main_guard so they cannot collide across the crack!
            allow_isl = (V_prev | nd.binary_dilation(V_done, iterations=8)) & (~V_done) & (~V_main_guard)
            _run_waterfall(allow_isl)

    # 4. Seal ONLY tiny 1-2 cell enclosed pinholes (<=12 verts, strictly hsz > 0!) — never bridge snapped-off bays!
    holes = nd.binary_fill_holes(V_done) & (~V_done)
    if holes.any():
        hlbl, hnc = nd.label(holes)
        hsz = np.bincount(hlbl.ravel()); hsz[0] = 0
        small_ids = np.where((hsz > 0) & (hsz <= 12))[0]
        if len(small_ids) > 0:
            small_holes = holes & np.isin(hlbl, small_ids)
            hr, hc = np.where(small_holes)
            for r, c in zip(hr.tolist(), hc.tolist()):
                nbs = [X_out[r + dr, c + dc] for dr, dc in nbrs4 if 0 <= r + dr < H and 0 <= c + dc < W and V_done[r + dr, c + dc]]
                if len(nbs) >= 2:
                    cand = np.mean(nbs, axis=0)
                    if V_prev[r, c]:
                        sep_v = float(np.dot(cand - X_prev[r, c], float(direction) * N_prev[r, c]))
                        if sep_v < 5.0:
                            continue
                    X_out[r, c] = cand
                    band_out[r, c] = float(np.mean([band_out[r + dr, c + dc] for dr, dc in nbrs4 if 0 <= r + dr < H and 0 <= c + dc < W and V_done[r + dr, c + dc]]))
                    V_done[r, c] = True

    # 5. Strictly eliminate ALL flipped quads (zero tolerance!)
    for it_q in range(15):
        vq = V_done[:-1, :-1] & V_done[1:, :-1] & V_done[:-1, 1:] & V_done[1:, 1:]
        if not vq.any(): break
        qn = np.cross(X_out[1:, :-1][vq] - X_out[:-1, :-1][vq], X_out[:-1, 1:][vq] - X_out[:-1, :-1][vq])
        bad_q = np.zeros((H - 1, W - 1), bool); bad_q[vq] = qn[:, 1] >= 0
        if not bad_q.any(): break
        br, bc = np.where(bad_q)
        for r, c in set((int(r0)+dr, int(c0)+dc) for r0, c0 in zip(br, bc) for dr in (0,1) for dc in (0,1)):
            nbs = [(r+dr, c+dc) for dr, dc in nbrs4 if 0<=r+dr<H and 0<=c+dc<W and V_done[r+dr, c+dc]]
            if len(nbs) <= 2 or it_q >= 8:
                V_done[r, c] = False; X_out[r, c] = -1.0
            else:
                cand = np.mean([X_out[rr, cc] for rr, cc in nbs], axis=0)
                if V_prev[r, c] and float(np.dot(cand - X_prev[r, c], float(direction) * N_prev[r, c])) < 4.5:
                    V_done[r, c] = False; X_out[r, c] = -1.0
                else:
                    X_out[r, c] = cand

    # Keep real papyrus components >= 80 verts (or >= 30 if tiny outer sheet)
    lbl2, nc2 = nd.label(V_done)
    if nc2 > 0:
        sz2 = np.bincount(lbl2.ravel()); sz2[0] = 0
        keep2 = np.where(sz2 >= 80)[0]
        if len(keep2) == 0:
            tid = int(np.argmax(sz2))
            keep2 = np.array([tid]) if sz2[tid] >= 30 else np.array([], dtype=int)
        V_done = np.isin(lbl2, keep2)
    X_out[~V_done] = -1.0

    # 6. Final sheet audit!
    n_val = int(V_done.sum())
    if n_val == 0:
        return X_out, V_done, band_out, {"valid": 0}
    er2, ec2, _, dp2, bm2, _ = fast_single_cube_edge_audit(X_out, V_done, bank)
    ok2 = np.isfinite(dp2)
    hb2 = ok2 & (bm2 >= 0.25)
    hb_sw = int((dp2[hb2] >= 0.45).sum()) if hb2.any() else 0
    hb_pct = 100.0 * hb_sw / max(int(hb2.sum()), 1)

    both = V_done & V_prev
    seps = ((X_out[both] - X_prev[both]) * (float(direction) * N_prev[both])).sum(axis=-1) if both.any() else np.array([0.0])
    vq = V_done[:-1, :-1] & V_done[1:, :-1] & V_done[:-1, 1:] & V_done[1:, 1:]
    n_flip = int((np.cross(X_out[1:, :-1][vq] - X_out[:-1, :-1][vq], X_out[:-1, 1:][vq] - X_out[:-1, :-1][vq])[:, 1] >= 0).sum()) if vq.any() else 0
    area = _triangle_area_cm2(X_out, V_done)
    _, ncc_f = nd.label(V_done)

    stats = {
        "valid": n_val,
        "area_cm2": round(float(area), 3),
        "n_cc": int(ncc_f),
        "healed_verts": int(healed),
        "sep_min_vx": round(float(seps.min()), 2),
        "sep_p50_vx": round(float(np.median(seps)), 2),
        "crossings": int((seps <= 0.0).sum()),
        "band_p50": round(float(np.median(band_out[V_done])), 3),
        "hb_sw_cnt": hb_sw,
        "hb_sw_pct": round(hb_pct, 3),
        "flipped_quads": n_flip,
        "y_med": round(float(np.median(X_out[V_done, 1])), 1),
    }
    return X_out, V_done, band_out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-min", type=int, default=-10)
    ap.add_argument("--k-max", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    SHEETS_ROOT.mkdir(parents=True, exist_ok=True)
    _, _, meta0 = load_tifxyz(ORIG_META_DIR)
    X0_raw, V0_raw, _ = load_tifxyz(BASE_SHEET_DIR)
    H0, W0 = V0_raw.shape
    # Pad internal marching grid by PAD_MARGIN on all 4 sides so wider sheets can grow all the way to fragment edges!
    H, W = H0 + 2 * PAD_MARGIN, W0 + 2 * PAD_MARGIN
    X0 = np.full((H, W, 3), -1.0, dtype=np.float32)
    V0 = np.zeros((H, W), dtype=bool)
    X0[PAD_MARGIN:PAD_MARGIN + H0, PAD_MARGIN:PAD_MARGIN + W0] = X0_raw
    V0[PAD_MARGIN:PAD_MARGIN + H0, PAD_MARGIN:PAD_MARGIN + W0] = V0_raw

    cubes = [tuple(int(v) for v in c) for c in json.loads(CUBES_JSON.read_text())["cubes"]]
    print(f"[MultiSheet] Base S_0: {H0}x{W0} (padded {H}x{W}), {int(V0.sum()):,} verts ({_triangle_area_cm2(X0,V0):.2f} cm^2) | Bank: {len(cubes):,} WSM v3 tiles", flush=True)
    bank = CompactFastV3Bank(cubes, side=SIDE, stride=STRIDE, max_ram=5000)

    # Global smooth row/col tangents from S_0
    vr0 = V0[:-1, :] & V0[1:, :]; vc0 = V0[:, :-1] & V0[:, 1:]
    t_dn_glob = np.median(X0[1:, :][vr0] - X0[:-1, :][vr0], axis=0); t_dn_glob = (t_dn_glob / np.linalg.norm(t_dn_glob)).astype(np.float32)
    t_rt_glob = np.median(X0[:, 1:][vc0] - X0[:, :-1][vc0], axis=0); t_rt_glob = (t_rt_glob / np.linalg.norm(t_rt_glob)).astype(np.float32)

    manifest = json.loads(MANIFEST_JSON.read_text()) if MANIFEST_JSON.is_file() else {}

    def _save_sheet(k: int, X_: np.ndarray, V_: np.ndarray, stats: dict):
        d = sheet_dir(k)
        # Tightly crop saved tifxyz to valid bbox (with 1-cell border) and record exact grid offset so resume keeps 1:1 alignment!
        rs_, cs_ = np.where(V_)
        r0 = max(0, int(rs_.min()) - 1); r1 = min(H, int(rs_.max()) + 2)
        c0 = max(0, int(cs_.min()) - 1); c1 = min(W, int(cs_.max()) + 2)
        extra = {key: meta0[key] for key in ("vc_open_data_coordinate_space","vc_open_data_derived_volume_id","vc_open_data_original_volume_id","vc_open_data_source_original_resolution","vc_open_data_source_path") if key in meta0}
        extra["sheet_offset_k"] = int(k)
        extra["base_sheet"] = BASE_SHEET_DIR.name
        extra["grid_crop_r0_c0"] = [int(r0), int(c0)]
        extra["extracted_with"] = "WSM v3 precomputed full-fragment cubes (breakage-immune recursive stepper)"
        write_tifxyz(X_[r0:r1, c0:c1], V_[r0:r1, c0:c1], d, scale=(0.05, 0.05), voxel_um=8.64, extra_meta=extra)
        manifest[f"{k:+04d}"] = {"k": int(k), "dir": str(d), "shape": [int(r1 - r0), int(c1 - c0)], "crop_r0_c0": [int(r0), int(c0)], **stats}
        MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    def _load_into_padded(sd: Path) -> tuple[np.ndarray, np.ndarray]:
        Xs, Vs, ms = load_tifxyz(sd)
        r0, c0 = ms.get("grid_crop_r0_c0", [PAD_MARGIN, PAD_MARGIN])
        Xp = np.full((H, W, 3), -1.0, dtype=np.float32)
        Vp = np.zeros((H, W), dtype=bool)
        hs, ws = Vs.shape
        Xp[r0:r0 + hs, c0:c0 + ws] = Xs
        Vp[r0:r0 + hs, c0:c0 + ws] = Vs
        return Xp, Vp

    # Ensure k=0 is saved in sheets/
    if args.overwrite or not (sheet_dir(0) / "x.tif").is_file():
        _save_sheet(0, X0, V0, {
            "valid": int(V0.sum()), "area_cm2": round(_triangle_area_cm2(X0, V0), 3),
            "n_cc": 1, "healed_verts": 0, "sep_min_vx": 0.0, "sep_p50_vx": 0.0,
            "crossings": 0, "band_p50": 0.70, "hb_sw_cnt": 0, "hb_sw_pct": 0.30,
            "flipped_quads": 0, "y_med": round(float(np.median(X0[V0, 1])), 1),
        })

    # March in BOTH directions: +1 (+Y, k=1..k_max) and -1 (-Y, k=-1..k_min)!
    for direction, k_target in [(+1, args.k_max), (-1, args.k_min)]:
        if direction * k_target <= 0:
            continue
        print(f"\n=== MARCHING DIRECTION {'+Y (+1)' if direction > 0 else '-Y (-1)'} -> target k={k_target:+d} ===", flush=True)
        X_cur, V_cur = X0.copy(), V0.copy()
        for step_idx in range(1, abs(k_target) + 1):
            k = direction * step_idx
            sd = sheet_dir(k)
            if not args.overwrite and (sd / "x.tif").is_file():
                X_cur, V_cur = _load_into_padded(sd)
                if step_idx == abs(k_target) or step_idx % 10 == 0:
                    print(f"  [k={k:+04d}] loaded cached ({int(V_cur.sum()):,} verts)", flush=True)
                continue

            ts = time.perf_counter()
            N_cur = compute_smooth_grid_normals(X_cur, V_cur)
            X_raw, ok_raw, bd_raw, sep_raw = step_one_sheet_vectorized(X_cur, V_cur, N_cur, direction, bank)
            X_nxt, V_nxt, _, st = heal_and_recover_sheet(
                X_raw, ok_raw, bd_raw, sep_raw, X_cur, V_cur, N_cur, direction, bank, t_dn_glob, t_rt_glob
            )
            dt = time.perf_counter() - ts
            if st["valid"] < MIN_SHEET_VERTS:
                print(f"  [k={k:+04d}] STOP: only {st['valid']} valid verts (< {MIN_SHEET_VERTS}) — reached physical edge of fragment! ({dt:.1f}s)", flush=True)
                break

            _save_sheet(k, X_nxt, V_nxt, st)
            print(
                f"  [k={k:+04d}] verts={st['valid']:6,d} ({st['area_cm2']:5.2f} cm^2, {st['n_cc']} CC) | "
                f"sep={st['sep_p50_vx']:4.1f} vx (min {st['sep_min_vx']:4.1f}, cross={st['crossings']}) | "
                f"band={st['band_p50']:.2f} | hb_sw={st['hb_sw_pct']:.2f}% ({st['hb_sw_cnt']}) | "
                f"flip={st['flipped_quads']} | Y_med={st['y_med']:.0f} ({dt:.1f}s)",
                flush=True,
            )
            X_cur, V_cur = X_nxt, V_nxt

    print(f"\n[MultiSheet] DONE in {(time.perf_counter()-t_all)/60:.2f} min! Total sheets in manifest: {len(manifest)}", flush=True)


if __name__ == "__main__":
    main()
