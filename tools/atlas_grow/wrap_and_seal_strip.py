#!/usr/bin/env python3
"""Fast Full-Wrap Strip Extender & Seamless Hairpin Seam Solver powered by AtlasSurfaceModel.

Takes a horizontal strip `tifxyz` (either a single piece OR two pieces separated by a hairpin
seam gap, like PHerc0125 `comb`) and:
  1. **Bidirectional Outer Extension (`EncodedCubeCache` + Cube-Affinity Scheduling):**
     - Extends BOTH the leftmost edge (leftwards) and the rightmost edge (rightwards, around the
       lower leg of the scroll oval) strictly within the strip's row/Z band, keeping 100% of
       original vertices bit-for-bit frozen.
     - Uses an orientation-aware single-winding closure guard (`dot(n_q, n_ref) >= +0.55` for
       two-wrap stacking + `dist < 6.5 vx` physical collision barrier) so opposite-normal legs
       pass 100% freely while the meeting ends stop cleanly at exactly 1 wrap offset at the far
       hairpin corner!
     - Applies vertical fiber-direction frame locking (`frame[0]` steered toward verified vertical
       fibers) so horizontal & vertical papyrus fibers stay consistent (~0.0 deg) all the way around.
  2. **Seamless Hairpin Seam Solver (True 3D Arc-Length Respecting, Zero Warping):**
     - If the input has a vertical seam gap between two components (`CC1` left, `CC2` right),
       traces the exact 3D papyrus hairpin path on every row using Atlas `band_p` + sign-invariant
       `normal_zyx` tangent-lock + CT lamina crest + cross-row Z coherence.
     - Measures the true median 3D arc length `L(r)` around the hairpin and applies a single rigid
       integer column shift `dc_shift` to `CC2` so grid spacing matches physical 3D distance
       (`~20.0 vx/col`) with ZERO warping or stretching of either side!
     - Places equally spaced arc-length bridge vertices across the seam and applies a gentle
       `+-1.2 vx` normal CT centerline snap to newly generated vertices only.
  3. **Full Quantitative + 4-Panel Visual Verification PNG** (unwrapped 8-depth CT + Sobel fiber
     consistency audit, zoomed seam unwrap, full XY oval slice, and zoomed hairpin cross-sections).
"""
from __future__ import annotations

import argparse
import heapq
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from common import (
    CTVolumeAdapter,
    EncodedCubeCache,
    add_common_io_args,
    load_atlas_model,
    load_tifxyz,
    lock_frame_to_vertical_fiber,
    render_8depth_ct,
    sample_enc_nearest_gpu,
    sample_enc_trilinear,
    seal_flat_5vx_pinholes,
    smooth_ct_resnap,
    upsample_coarse_to_5vx,
    wrap_model_thermal_governor,
    write_tifxyz,
)


# ---------------------------------------------------------------------------
# 1. Orientation-aware same-normal two-wrap collision guard
# ---------------------------------------------------------------------------

def query_same_normal_two_wrap(
    ov_idx,
    query_pts: np.ndarray,
    query_rc: np.ndarray,
    query_n: np.ndarray,
    *,
    max_dist_vx: float = 22.0,
    min_normal_vx: float = 5.5,
    min_grid_dist: float = 28.0,
    max_grid_dist: float = 6000.0,
    min_normal_dot: float = 0.55,
    spacing: float = 5.0,
    k: int = 12,
) -> np.ndarray:
    """Detect same-normal concentric second-wrap stacking while letting opposite-normal legs pass freely."""
    m = len(query_pts)
    hit = np.zeros(m, dtype=bool)
    if m == 0 or (ov_idx._main_tree is None and ov_idx._buf_tree is None):
        return hit

    for tree, pts_ref, rc_ref, n_ref in (
        (ov_idx._main_tree, ov_idx._main_pts, ov_idx._main_rc, ov_idx._main_n),
        (ov_idx._buf_tree, ov_idx._buf_pts_cat, ov_idx._buf_rc_cat, ov_idx._buf_n_cat),
    ):
        if tree is None or len(rc_ref) == 0:
            continue
        kk = min(k, len(rc_ref))
        dists, idxs = tree.query(query_pts, k=kk, distance_upper_bound=max_dist_vx)
        if kk == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        valid = np.isfinite(dists) & (idxs < len(rc_ref))
        if not valid.any():
            continue
        qi, ki = np.where(valid)
        ri = idxs[qi, ki]
        d_pair = dists[qi, ki]
        dr = query_rc[qi, 0].astype(np.float32) - rc_ref[ri, 0].astype(np.float32)
        dc = query_rc[qi, 1].astype(np.float32) - rc_ref[ri, 1].astype(np.float32)
        gdist = np.hypot(dr, dc)
        m_g = (gdist >= min_grid_dist) & (gdist <= max_grid_dist) & (d_pair >= min_normal_vx)
        if not m_g.any():
            continue
        nq, nr = qi[m_g], ri[m_g]
        ndot = (query_n[nq] * n_ref[nr]).sum(axis=-1)
        m_same = ndot >= min_normal_dot
        if not m_same.any():
            continue
        nq, nr = nq[m_same], nr[m_same]
        dp = query_pts[nq] - pts_ref[nr]
        dn = np.abs((dp * n_ref[nr]).sum(axis=-1))
        dtan = np.sqrt(np.maximum(0.0, (dp * dp).sum(axis=-1) - dn * dn))
        gd_s = gdist[m_g][m_same]
        max_tan = np.minimum(0.50 * spacing * gd_s, 0.90 * dn)
        m_st = (dn >= min_normal_vx) & (dn <= max_dist_vx) & (dtan <= max_tan)
        if m_st.any():
            hit[nq[m_st]] = True
    return hit


# ---------------------------------------------------------------------------
# 2. Sobel H/V Fiber Orientation Audit (for verification board)
# ---------------------------------------------------------------------------

def compute_sobel_fiber_audit(img: np.ndarray, mask: np.ndarray, *, up: int = 3, block_coarse: int = 16):
    sm = nd.gaussian_filter(np.where(mask, img, float(np.median(img[mask])) if mask.any() else 100.0).astype(np.float32), sigma=1.1)
    gy, gx = np.gradient(sm)
    w = (gx * gx + gy * gy) * mask
    ph = np.arctan2(gy, gx)
    c4, s4 = np.cos(4.0 * ph), np.sin(4.0 * ph)
    tot = float(w.sum())
    glob_ang = math.degrees(math.atan2(float((w * s4).sum()), float((w * c4).sum())) / 4.0) if tot > 1e-4 else 0.0

    bsz = block_coarse * up
    Hb, Wb = img.shape
    blocks = []
    for y0 in range(0, Hb - bsz // 2, bsz):
        y1 = min(Hb, y0 + bsz)
        for x0 in range(0, Wb - bsz // 2, bsz):
            x1 = min(Wb, x0 + bsz)
            bm = mask[y0:y1, x0:x1]
            if bm.mean() < 0.55:
                continue
            bw = w[y0:y1, x0:x1]
            bt = float(bw.sum())
            if bt < 1e-3:
                continue
            re = float((bw * c4[y0:y1, x0:x1]).sum())
            im = float((bw * s4[y0:y1, x0:x1]).sum())
            coh = math.hypot(re, im) / bt
            if coh < 0.08:
                continue
            ang = math.degrees(math.atan2(im, re) / 4.0)
            blocks.append({"r0": y0 // up, "c0": x0 // up, "sz": block_coarse, "ang": ang, "coh": coh})
    return glob_ang, blocks, gx, gy


# ---------------------------------------------------------------------------
# 3. Seamless 3D Atlas-Guided Hairpin Seam Solver (True Arc-Length Respecting)
# ---------------------------------------------------------------------------

def _trace_leg_to_apex(
    enc_cache: EncodedCubeCache,
    vol_ct: CTVolumeAdapter,
    p_start_xyz: np.ndarray,
    t_start_xyz: np.ndarray,
    *,
    max_steps: int = 38,
    step_vx: float = 2.5,
) -> np.ndarray:
    """Follow the local Atlas `band_p + normal` tangent ridge from an edge vertex toward the hairpin apex."""
    side = enc_cache.side
    p = p_start_xyz.astype(np.float64).copy()
    t = t_start_xyz.astype(np.float64).copy()
    t /= max(float(np.linalg.norm(t)), 1e-9)
    path = [p.copy()]
    offs = np.linspace(-3.5, 3.5, 15)

    for _ in range(max_steps):
        p_zyx = p[::-1]
        c0_t = enc_cache.cube_origin(p_zyx)
        enc = enc_cache.get(c0_t)
        if enc is None:
            break
        c0 = np.array(c0_t, dtype=np.float64)
        p_loc = p_zyx - c0
        if (p_loc < 6.0).any() or (p_loc > side - 7.0).any():
            break

        # Sample Atlas normal & phase at current point
        n_zyx = sample_enc_nearest_gpu(enc["normal_zyx"], p_loc, side).astype(np.float64)
        ph_prev = float(sample_enc_trilinear(enc["phase"], p_loc[None], (side, side, side))[0, 0])
        n_xy = np.array([n_zyx[2], n_zyx[1]], dtype=np.float64)
        if np.linalg.norm(n_xy) > 0.25:
            n_xy /= np.linalg.norm(n_xy)
            t_cand = np.array([-n_xy[1], n_xy[0], 0.0], dtype=np.float64)
            if float(np.dot(t_cand[:2], t[:2])) < 0:
                t_cand = -t_cand
            if float(np.dot(t_cand[:2], t[:2])) > 0.35:
                t_new = 0.30 * t + 0.70 * np.array([t_cand[0], t_cand[1], t[2]])
                t_new /= max(float(np.linalg.norm(t_new)), 1e-9)
                t = t_new

        pa = p + step_vx * t
        n_perp = np.array([-t[1], t[0], 0.0], dtype=np.float64)
        np_n = float(np.linalg.norm(n_perp))
        if np_n > 1e-6:
            n_perp /= np_n
        cands_xyz = pa[None, :] + offs[:, None] * n_perp[None, :]
        cands_loc = cands_xyz[:, ::-1] - c0[None, :]
        in_b = ((cands_loc >= 4.0) & (cands_loc <= side - 5.0)).all(axis=-1)
        if not in_b.any():
            break
        c_loc_ok = cands_loc[in_b]
        c_xyz_ok = cands_xyz[in_b]
        o_ok = offs[in_b]
        bp_c = sample_enc_trilinear(enc["band_p"], c_loc_ok, (side, side, side))[:, 0]
        ph_c = sample_enc_trilinear(enc["phase"], c_loc_ok, (side, side, side))[:, 0]
        ct_c = vol_ct.sample_points_zyx(c_xyz_ok[:, ::-1]).astype(np.float64) / 255.0
        scores = 0.72 * bp_c + 0.28 * ct_c - 1.4 * np.maximum(0.0, np.abs(ph_c - ph_prev) - 0.14) - 0.025 * (o_ok ** 2)
        bi = int(np.argmax(scores))
        p_next = c_xyz_ok[bi]
        dp = p_next - p
        if float(np.linalg.norm(dp)) > 0.5:
            t = 0.40 * t + 0.60 * (dp / np.linalg.norm(dp))
            t /= max(float(np.linalg.norm(t)), 1e-9)
        p = p_next
        path.append(p.copy())
    return np.asarray(path, dtype=np.float64)


def _resample_polyline_arclength(pts: np.ndarray, n_interior: int) -> np.ndarray:
    """Sample `n_interior` equally-spaced interior points strictly between `pts[0]` and `pts[-1]`."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-6 or n_interior <= 0:
        return np.empty((0, 3), dtype=np.float64)
    targets = np.linspace(0.0, total, n_interior + 2)[1:-1]
    out = np.empty((n_interior, 3), dtype=np.float64)
    for ch in range(3):
        out[:, ch] = np.interp(targets, s, pts[:, ch])
    return out


def solve_hairpin_seam_true_arclength(
    X: np.ndarray,
    V: np.ndarray,
    G: np.ndarray,
    M1: np.ndarray,
    M2: np.ndarray,
    enc_cache: EncodedCubeCache,
    vol_ct: CTVolumeAdapter,
    *,
    target_step_vx: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Solve the 3D hairpin bridge between `M1` (left CC) and `M2` (right CC) with true 1:1 arc-length spacing!

    1. Traces Atlas-guided ridges forward from `M1`'s right edge and backward from `M2`'s left edge
       on every row until they converge at the hairpin apex.
    2. Applies cross-row smoothing to the apex trajectory so local cracks never cause kinks.
    3. Computes the true 3D arc length `L(r)` around the hairpin on every row, shifts `M2` rigidly
       by the single integer `dc_shift = round(median(L(r)/20 - (c2 - c1)))` so there is ZERO
       compression or warping, and resamples each row's bridge at exact `~20 vx/col` spacing!
    """
    H, W = V.shape
    t0 = time.time()

    # Step A: find facing edge pairs (c1, c2) on each row
    rows_info = []
    for r in range(H):
        c1s = np.where(M1[r])[0]
        c2s = np.where(M2[r])[0]
        if len(c1s) >= 2 and len(c2s) >= 2:
            c1, c2 = int(c1s[-1]), int(c2s[0])
            if c2 <= c1:
                continue
            pL = X[r, c1].copy()
            pR = X[r, c2].copy()
            # Smooth tangent over last 2-3 valid cols
            c1_prev = c1s[max(0, len(c1s) - 3)]
            c2_next = c2s[min(len(c2s) - 1, 2)]
            tL = pL - X[r, c1_prev]
            tL /= max(float(np.linalg.norm(tL)), 1e-9)
            tR_in = pR - X[r, c2_next]  # points INTO the hairpin apex (opposite to +col!)
            tR_in /= max(float(np.linalg.norm(tR_in)), 1e-9)
            rows_info.append((r, c1, c2, pL, pR, tL, tR_in))

    if not rows_info:
        return X, V, G, {"bridged_rows": 0, "dc_shift": 0}

    print(f"[seam] Tracing true 3D hairpin curves across {len(rows_info)} rows...", flush=True)

    # Step B: trace both legs into the hairpin apex on every row & find exact meeting point
    raw_curves: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}  # r -> (pts_L_to_apex, pts_apex_to_R, apex_xyz)
    apex_rows = []
    apex_pts = []

    for r, c1, c2, pL, pR, tL, tR_in in rows_info:
        d_straight = float(np.linalg.norm(pR - pL))
        if d_straight > 220.0:
            # Skip extreme partial bottom/top ragged rows where one side ended 10+ cols early
            continue
        # Only trace as far as reasonable past the furthermost endpoint
        path_L = _trace_leg_to_apex(enc_cache, vol_ct, pL, tL, max_steps=34, step_vx=2.5)
        path_R = _trace_leg_to_apex(enc_cache, vol_ct, pR, tR_in, max_steps=34, step_vx=2.5)

        # Find pair (i, j) where path_L[i] and path_R[j] come closest (with mild preference for
        # advancing into the hairpin rather than shortcutting right at i=0, j=0)
        Dmat = np.linalg.norm(path_L[:, None, :] - path_R[None, :, :], axis=-1)
        # Penalize zero-extension shortcut if the two tangents point almost opposite (hairpin!)
        if float(np.dot(tL[:2], tR_in[:2])) > 0.50:
            # Both point in roughly the same apex direction (+X): penalize meeting behind the tip
            ii = np.arange(len(path_L))[:, None]
            jj = np.arange(len(path_R))[None, :]
            # Small bonus for advancing at least 2 steps (5 vx) when gap is a hairpin
            pen = np.where((ii + jj) < 3, 6.0, 0.0)
            score_mat = Dmat + pen + 0.08 * (ii + jj)
        else:
            score_mat = Dmat
        bi, bj = np.unravel_index(int(np.argmin(score_mat)), score_mat.shape)
        p_ap = 0.5 * (path_L[bi] + path_R[bj])
        apex_rows.append(r)
        apex_pts.append(p_ap)
        raw_curves[r] = (path_L[: bi + 1], path_R[: bj + 1][::-1], p_ap)

    if len(apex_rows) < 3:
        print("[seam] Too few valid hairpin rows to bridge cleanly.", flush=True)
        return X, V, G, {"bridged_rows": 0, "dc_shift": 0}

    # Step C: cross-row vertical coherence smoothing of the hairpin apex & full 3D curves
    apex_arr = np.asarray(apex_pts, dtype=np.float64)
    # Outlier-robust median + gaussian smoothing of apex XY along rows
    apex_sm = apex_arr.copy()
    for ch in (0, 1):
        med = nd.median_filter(apex_arr[:, ch], size=min(5, len(apex_arr)), mode="nearest")
        apex_sm[:, ch] = nd.gaussian_filter1d(med, sigma=1.4, mode="nearest")
    apex_by_r = {r: apex_sm[idx] for idx, r in enumerate(apex_rows)}

    # Build final smooth, monotonic-Z, tangent-aligned 3D hairpin curves & measure TRUE arc lengths!
    final_curves: dict[int, tuple[int, int, np.ndarray, float]] = {}
    arc_deltas = []
    arc_lengths = []
    for r, c1, c2, pL, pR, tL, tR_in in rows_info:
        if r not in raw_curves:
            continue
        pL_leg, pR_leg, p_ap_raw = raw_curves[r]
        p_ap = apex_by_r[r].copy()
        p_ap[2] = 0.5 * (pL[2] + pR[2])
        # Shift leg endpoints gently toward smoothed apex so rows stay vertically coherent!
        shift_ap = p_ap - p_ap_raw
        nL = max(len(pL_leg) - 1, 1)
        wL = np.linspace(0.0, 1.0, len(pL_leg))[:, None]
        legL = pL_leg + wL * shift_ap[None, :]
        wR = np.linspace(1.0, 0.0, len(pR_leg))[:, None]
        legR = pR_leg + wR * shift_ap[None, :]

        # Combine pL -> apex -> pR, smoothly blend Z linearly with arc-length to eliminate any Z kink!
        pts_full = np.vstack([legL, p_ap[None, :], legR])
        # Remove tiny duplicate steps
        segs = np.linalg.norm(np.diff(pts_full, axis=0), axis=-1)
        keep = np.concatenate([[True], segs > 0.25])
        pts_full = pts_full[keep]
        if len(pts_full) < 3:
            pts_full = np.vstack([pL, p_ap, pR])
        # Smooth XY slightly while pinning exact endpoints pL, pR
        if len(pts_full) >= 5:
            sm_xy = pts_full.copy()
            for ch in (0, 1):
                sm_xy[:, ch] = nd.gaussian_filter1d(pts_full[:, ch], sigma=1.2, mode="nearest")
            sm_xy[0] = pL
            sm_xy[-1] = pR
            pts_full = sm_xy
        # Exact smooth linear Z transition across arc length from pL[2] to pR[2]
        s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_full, axis=0), axis=-1))])
        L_arc = float(s_cum[-1])
        if L_arc > 1e-6:
            pts_full[:, 2] = pL[2] + (s_cum / L_arc) * (pR[2] - pL[2])
        pts_full[0] = pL
        pts_full[-1] = pR

        final_curves[r] = (c1, c2, pts_full, L_arc)
        arc_lengths.append(L_arc)
        arc_deltas.append((L_arc / target_step_vx) - float(c2 - c1))

    # Step D: rigid integer column shift for M2 to match TRUE 3D arc length (ZERO warping!)
    med_delta = float(np.median(arc_deltas))
    dc_shift = int(round(med_delta))
    # Never allow M2 to collide with M1 on any bridged row
    min_gap = min(c2 - c1 for c1, c2, _, _ in final_curves.values())
    if min_gap + dc_shift < 2:
        dc_shift = 2 - min_gap

    print(
        f"[seam] Hairpin true 3D arc length: med={np.median(arc_lengths):.1f} vx "
        f"[{np.min(arc_lengths):.1f}..{np.max(arc_lengths):.1f}] | "
        f"median (L/20 - dcol)={med_delta:+.2f} -> rigid M2 shift dc_shift={dc_shift:+d} cols!",
        flush=True,
    )

    # Assemble new canvas with M1 frozen, M2 rigidly shifted by dc_shift, and bridge cols populated!
    W_new = max(W, W + dc_shift)
    c_off_m1 = 0
    if dc_shift < 0:
        # Still keep everything >= 0
        c_off_m1 = 0
    X_out = np.full((H, W_new, 3), np.nan, dtype=np.float64)
    V_out = np.zeros((H, W_new), dtype=bool)
    G_out = np.zeros((H, W_new), dtype=np.uint16)

    # Place M1 bit-exact
    r1, c1_idx = np.where(M1)
    X_out[r1, c1_idx + c_off_m1] = X[r1, c1_idx]
    V_out[r1, c1_idx + c_off_m1] = True
    G_out[r1, c1_idx + c_off_m1] = G[r1, c1_idx]

    # Place M2 bit-exact rigidly shifted by dc_shift
    r2, c2_idx = np.where(M2)
    c2_new = c2_idx + dc_shift
    ok2 = (c2_new >= 0) & (c2_new < W_new)
    X_out[r2[ok2], c2_new[ok2]] = X[r2[ok2], c2_idx[ok2]]
    V_out[r2[ok2], c2_new[ok2]] = True
    G_out[r2[ok2], c2_new[ok2]] = G[r2[ok2], c2_idx[ok2]]

    # Fill seamless arc-length bridge vertices!
    n_bridge_verts = 0
    bridge_mask = np.zeros((H, W_new), dtype=bool)
    bridge_steps = []
    for r, (c1, c2, pts_full, L_arc) in final_curves.items():
        c2s = c2 + dc_shift
        n_int = c2s - c1 - 1
        if n_int <= 0:
            continue
        interp_pts = _resample_polyline_arclength(pts_full, n_int)
        for k_i in range(n_int):
            col_k = c1 + 1 + k_i
            if not V_out[r, col_k]:
                X_out[r, col_k] = interp_pts[k_i]
                V_out[r, col_k] = True
                G_out[r, col_k] = 3
                bridge_mask[r, col_k] = True
                n_bridge_verts += 1
        bridge_steps.append(L_arc / float(c2s - c1))

    # Gentle cross-row smoothing on bridge columns ONLY (never touches M1 or M2!) for crisp vertical fibers
    if bridge_mask.any():
        for _ in range(3):
            br, bc = np.where(bridge_mask)
            X_upd = X_out[br, bc].copy()
            for idx_b, (rb, cb) in enumerate(zip(br, bc)):
                nbrs = []
                if rb > 0 and V_out[rb - 1, cb]:
                    nbrs.append(X_out[rb - 1, cb])
                if rb + 1 < H and V_out[rb + 1, cb]:
                    nbrs.append(X_out[rb + 1, cb])
                if len(nbrs) == 2:
                    mid_v = 0.5 * (nbrs[0] + nbrs[1])
                    # Only smooth gently in XY (keep Z strictly monotonic/clean)
                    X_upd[idx_b, :2] = 0.70 * X_out[rb, cb, :2] + 0.30 * mid_v[:2]
            X_out[br, bc] = X_upd

        # Gentle +-1.2 vx CT lamina centerline snap on bridge vertices only
        X_out, med_snap = smooth_ct_resnap(vol_ct, X_out, V_out, mask=bridge_mask, max_shift=1.2, smooth_sigma=1.2)
    else:
        med_snap = 0.0

    # Trim empty outer columns
    ac = np.where(V_out.any(axis=0))[0]
    X_out = X_out[:, ac[0] : ac[-1] + 1]
    V_out = V_out[:, ac[0] : ac[-1] + 1]
    G_out = G_out[:, ac[0] : ac[-1] + 1]

    info = {
        "bridged_rows": len(final_curves),
        "bridge_verts": n_bridge_verts,
        "dc_shift": dc_shift,
        "med_arc_vx": float(np.median(arc_lengths)),
        "med_step_vx": float(np.median(bridge_steps)) if bridge_steps else 0.0,
        "p95_step_vx": float(np.percentile(bridge_steps, 95)) if bridge_steps else 0.0,
        "med_snap_vx": med_snap,
        "elapsed_s": time.time() - t0,
    }
    print(
        f"[seam] Sealed {info['bridged_rows']} rows (+{n_bridge_verts} bridge verts, dc_shift={dc_shift:+d}) | "
        f"col step med={info['med_step_vx']:.2f} vx p95={info['p95_step_vx']:.2f} vx | "
        f"CT snap={med_snap:.2f} vx in {info['elapsed_s']:.1f}s!",
        flush=True,
    )
    return X_out, V_out, G_out, info


# ---------------------------------------------------------------------------
# 4. Verification Board Renderer
# ---------------------------------------------------------------------------

def render_wrap_verification_board(
    vol_ct: CTVolumeAdapter,
    X: np.ndarray,
    V: np.ndarray,
    G: np.ndarray,
    X_orig: np.ndarray,
    V_orig: np.ndarray,
    out_png: Path,
    title: str,
    seam_col: int | None = None,
    z_xy: int | None = None,
) -> dict:
    H, W = V.shape
    pts = X[V]
    if z_xy is None:
        z_xy = int(round(float(np.median(pts[:, 2]))))

    up = 3
    img, mask = render_8depth_ct(vol_ct, X, V, up=up)
    glob_ang, blocks, gx, gy = compute_sobel_fiber_audit(img, mask, up=up, block_coarse=16)
    abs_a = np.array([abs(b["ang"]) for b in blocks]) if blocks else np.zeros(1)
    pct_le8 = float((abs_a <= 8.0).mean() * 100.0)
    ang_p50 = float(np.median(abs_a))
    ang_p90 = float(np.percentile(abs_a, 90))

    u8 = np.clip((img - 45.0) * (255.0 / 160.0), 0, 255).astype(np.uint8)
    im_ct = Image.fromarray(np.stack([u8, u8, u8], axis=-1))
    dr_ct = ImageDraw.Draw(im_ct)
    for b in blocks:
        aa = abs(b["ang"])
        col = (40, 235, 90) if aa <= 6.0 else ((255, 220, 40) if aa <= 14.0 else (255, 55, 55))
        y0, x0 = b["r0"] * up, b["c0"] * up
        y1, x1 = (b["r0"] + b["sz"]) * up - 1, (b["c0"] + b["sz"]) * up - 1
        dr_ct.rectangle([x0, y0, x1, y1], outline=col, width=1)
        if aa > 7.5:
            dr_ct.text((x0 + 2, y0 + 2), f"{b['ang']:+.0f}", fill=col)

    # Seam zoom unwrap (full 4x resolution!)
    if seam_col is not None:
        sc0 = max(0, seam_col - 26)
        sc1 = min(W, seam_col + 28)
        s_img, _ = render_8depth_ct(vol_ct, X, V, 0, H, sc0, sc1, up=4)
        su8 = np.clip((s_img - 45.0) * (255.0 / 160.0), 0, 255).astype(np.uint8)
        im_seam = Image.fromarray(np.stack([su8, su8, su8], axis=-1))
        dr_s = ImageDraw.Draw(im_seam)
        sx_line = (seam_col - sc0) * 4
        dr_s.line([(sx_line, 0), (sx_line, im_seam.height)], fill=(255, 80, 255), width=1)
    else:
        im_seam = Image.new("RGB", (200, 180), (20, 20, 24))

    sc_w = min(1.0, 1650.0 / max(im_ct.width, 1))
    sw, sh = max(1, int(im_ct.width * sc_w)), max(1, int(im_ct.height * sc_w))
    im_ct = im_ct.resize((sw, sh), Image.BILINEAR)

    # Full XY oval slice at z_xy
    x0_b = max(0, int(pts[:, 0].min()) - 280)
    x1_b = min(vol_ct.shape[2], int(pts[:, 0].max()) + 280)
    y0_b = max(0, int(pts[:, 1].min()) - 280)
    y1_b = min(vol_ct.shape[1], int(pts[:, 1].max()) + 280)
    ds_xy = max(1, int(np.ceil(max(y1_b - y0_b, x1_b - x0_b) / 920.0)))
    YY, XX = np.meshgrid(np.arange(y0_b, y1_b, ds_xy), np.arange(x0_b, x1_b, ds_xy), indexing="ij")
    xy_u8 = vol_ct.sample_points_zyx(np.column_stack([np.full(YY.size, z_xy), YY.ravel(), XX.ravel()])).reshape(YY.shape)
    xy_rgb = np.stack([xy_u8, xy_u8, xy_u8], axis=-1)

    def _draw_pts(rgb_arr, pts_3d, col, x0_, y0_, ds_, rad=1):
        m = np.abs(pts_3d[:, 2] - z_xy) < 22.0
        for px, py in pts_3d[m, :2]:
            ix = int((px - x0_) / ds_); iy = int((py - y0_) / ds_)
            if rad <= iy < rgb_arr.shape[0] - rad and rad <= ix < rgb_arr.shape[1] - rad:
                rgb_arr[iy - rad : iy + rad + 1, ix - rad : ix + rad + 1] = col

    _draw_pts(xy_rgb, X[V & (G == 2)], [0, 255, 110], x0_b, y0_b, ds_xy, rad=2)    # Lime = newly extended
    _draw_pts(xy_rgb, X_orig[V_orig], [255, 210, 40], x0_b, y0_b, ds_xy, rad=2)    # Yellow = original comb
    _draw_pts(xy_rgb, X[V & (G == 3)], [255, 50, 255], x0_b, y0_b, ds_xy, rad=2)   # Magenta = seamless hairpin bridge
    im_xy = Image.fromarray(xy_rgb)

    # Right hairpin XY zoom (1:1 voxel resolution!)
    pts_br = X[V & (G == 3)]
    if len(pts_br):
        hx, hy = int(np.median(pts_br[:, 0])), int(np.median(pts_br[:, 1]))
    else:
        hx, hy = int(pts[:, 0].max()), int(np.median(pts[:, 1]))
    rx0, rx1, ry0, ry1 = max(0, hx - 160), min(vol_ct.shape[2], hx + 160), max(0, hy - 120), min(vol_ct.shape[1], hy + 120)
    YYr, XXr = np.meshgrid(np.arange(ry0, ry1), np.arange(rx0, rx1), indexing="ij")
    ru8 = vol_ct.sample_points_zyx(np.column_stack([np.full(YYr.size, z_xy), YYr.ravel(), XXr.ravel()])).reshape(YYr.shape)
    rrgb = np.stack([ru8, ru8, ru8], axis=-1)
    _draw_pts(rrgb, X_orig[V_orig], [255, 210, 40], rx0, ry0, 1, rad=1)
    _draw_pts(rrgb, X[V & (G == 3)], [255, 50, 255], rx0, ry0, 1, rad=2)
    im_rh = Image.fromarray(rrgb)

    # Left corner XY zoom (1:1 or 2:1)
    lx, ly = int(pts[:, 0].min()) + 120, int(np.median(pts[pts[:, 0] < pts[:, 0].min() + 300, 1]))
    lx0, lx1, ly0, ly1 = max(0, lx - 260), min(vol_ct.shape[2], lx + 300), max(0, ly - 200), min(vol_ct.shape[1], ly + 220)
    lds = 2
    YYl, XXl = np.meshgrid(np.arange(ly0, ly1, lds), np.arange(lx0, lx1, lds), indexing="ij")
    lu8 = vol_ct.sample_points_zyx(np.column_stack([np.full(YYl.size, z_xy), YYl.ravel(), XXl.ravel()])).reshape(YYl.shape)
    lrgb = np.stack([lu8, lu8, lu8], axis=-1)
    _draw_pts(lrgb, X[V & (G == 2)], [0, 255, 110], lx0, ly0, lds, rad=1)
    _draw_pts(lrgb, X_orig[V_orig], [255, 210, 40], lx0, ly0, lds, rad=1)
    im_lh = Image.fromarray(lrgb)

    # Compose board
    mid_h = max(im_seam.height, im_rh.height, im_lh.height)
    mid_w = im_seam.width + im_rh.width + im_lh.width + 40
    tot_w = max(sw, im_xy.width, mid_w) + 20
    tot_h = 28 + sh + 28 + mid_h + 28 + im_xy.height + 16
    canv = Image.new("RGB", (tot_w, tot_h), (10, 10, 14))
    dr = ImageDraw.Draw(canv)
    dr.text(
        (10, 6),
        f"{title} | Sobel <=8deg: {pct_le8:.0f}% p50={ang_p50:.1f} p90={ang_p90:.1f} glob={glob_ang:+.2f}deg",
        fill=(140, 255, 180),
    )
    canv.paste(im_ct, (10, 28))

    y_mid = 28 + sh + 8
    dr.text((10, y_mid), "4x Unwrap Zoom: Healed Right Hairpin Seam", fill=(255, 160, 255))
    canv.paste(im_seam, (10, y_mid + 20))
    x_rh = 20 + im_seam.width
    dr.text((x_rh, y_mid), f"Right Hairpin XY Z={z_xy} (Yel=orig, Mag=bridge)", fill=(255, 160, 255))
    canv.paste(im_rh, (x_rh, y_mid + 20))
    x_lh = x_rh + im_rh.width + 10
    dr.text((x_lh, y_mid), f"Left Corner 1-Wrap Closure Z={z_xy} (Yel=orig, Lime=ext)", fill=(140, 255, 180))
    canv.paste(im_lh, (x_lh, y_mid + 20))

    y_xy = y_mid + 20 + mid_h + 8
    dr.text((10, y_xy), f"Full Oval XY Slice Z={z_xy} (Yellow=comb, Magenta=healed hairpin, Lime=extended wrap)", fill=(255, 255, 140))
    canv.paste(im_xy, (10, y_xy + 20))
    canv.save(out_png)
    print(f"Saved verification board: {out_png}", flush=True)
    return {"sobel_glob": glob_ang, "sobel_p50": ang_p50, "sobel_p90": ang_p90, "sobel_le8": pct_le8, "n_blocks": len(blocks)}


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Fast full-wrap bidirectional strip extender + seamless true-arclength hairpin solver.")
    add_common_io_args(ap)
    ap.add_argument("--in-tifxyz", required=True, help="Input strip VC3D tifxyz (read-only)")
    ap.add_argument("--out-tifxyz", required=True, help="Output wrapped & seam-healed VC3D tifxyz")
    ap.add_argument("--stride", type=int, default=20, help="Tile stride in 5-vx cells (default: 20 = 100 vx)")
    ap.add_argument("--pad-left-coarse", type=int, default=60, help="Coarse column margin left of input (default: 60 = 1200 vx)")
    ap.add_argument("--pad-right-coarse", type=int, default=180, help="Coarse column margin right of input (default: 180 = 3600 vx)")
    ap.add_argument("--max-tiles", type=int, default=600, help="Max accepted extension tiles (default: 600)")
    ap.add_argument("--fiber-lock-blend", type=float, default=0.40, help="Vertical fiber-axis lock blend (default: 0.40)")
    ap.add_argument("--no-seam-seal", action="store_true", help="Skip hairpin seam bridging even if 2 CCs are present")
    ap.add_argument("--preview", default=None, help="Output 4-panel verification PNG path")
    args = ap.parse_args()

    import torch

    t0 = time.time()
    X0, V0, _ = load_tifxyz(args.in_tifxyz)
    H, W = V0.shape
    pts0 = X0[V0]
    z_min_s, z_max_s = float(pts0[:, 2].min()), float(pts0[:, 2].max())
    print(f"Loaded {args.in_tifxyz}: shape=({H},{W}), valid={int(V0.sum()):,}, Z=[{z_min_s:.1f}..{z_max_s:.1f}]", flush=True)

    # Identify connected components (detect hairpin seam split automatically!)
    lbl0, nc0 = nd.label(V0)
    cc_sizes = sorted([(int((lbl0 == i).sum()), i) for i in range(1, nc0 + 1)], reverse=True)
    has_split_seam = len(cc_sizes) >= 2 and cc_sizes[1][0] >= 100
    seam_c_lo, seam_c_hi = None, None
    if has_split_seam:
        # Order the two main components left-to-right by median column
        id_a, id_b = cc_sizes[0][1], cc_sizes[1][1]
        ma_c = float(np.where(lbl0 == id_a)[1].mean())
        mb_c = float(np.where(lbl0 == id_b)[1].mean())
        left_id, right_id = (id_a, id_b) if ma_c < mb_c else (id_b, id_a)
        M1_orig = lbl0 == left_id
        M2_orig = lbl0 == right_id
        seam_c_lo = int(np.where(M1_orig)[1].max())
        seam_c_hi = int(np.where(M2_orig)[1].min())
        print(
            f"Detected 2-piece split strip: Left CC={int(M1_orig.sum()):,} (cols 0..{seam_c_lo}), "
            f"Right CC={int(M2_orig.sum()):,} (cols {seam_c_hi}..{W-1})",
            flush=True,
        )
    else:
        M1_orig = V0.copy()
        M2_orig = np.zeros_like(V0)

    # Verified vertical fiber axis from input rows (in ZYX!)
    ev = V0[1:, :] & V0[:-1, :]
    dv_all = np.median((X0[1:, :] - X0[:-1, :])[ev], axis=0)
    v_ref_zyx = np.array([dv_all[2], dv_all[1], dv_all[0]], dtype=np.float32)
    v_ref_zyx /= max(float(np.linalg.norm(v_ref_zyx)), 1e-9)

    vol_ct = CTVolumeAdapter(
        args.ct,
        zarr_level=args.zarr_level,
        z_min=args.z_min,
        z_max=args.z_max,
        cache_dir=args.ct_cache,
        io_sleep_s=args.io_sleep,
    )
    model = load_atlas_model(
        checkpoint=args.checkpoint,
        device=args.device,
        vesuvius_src=args.vesuvius_src,
        dinovol_src=args.dinovol_src,
        compile_encoder=args.compile,
    )
    wrap_model_thermal_governor(model, rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to)
    dev = torch.device(args.device)
    enc_cache = EncodedCubeCache(
        model,
        vol_ct,
        dev,
        cube_stride=args.cube_stride,
        vram_cubes=args.vram_cubes,
        ram_cubes=args.ram_cubes,
        disk_dir=args.enc_cache,
        min_ct_std=8.0,
    )

    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import (
        _SelfOverlapIndex,
        _estimate_winding_from_overlap,
        _grid_normals_np,
        _snap_anchor_to_same_winding,
        align_frame_to_normal,
        align_patch_uv_to_overlap,
        filter_patch_local_geometry,
        fit_local_frame_from_grid,
        keep_connected_component,
        make_blend_window,
        untangle_tangential_pinwheels,
    )

    # Upsample input onto padded 5-vx horizontal canvas (strictly locked to strip row band!)
    pad_tb = 8
    pad_l = int(args.pad_left_coarse)
    pad_r = int(args.pad_right_coarse)
    P5_orig, V5_orig, pr5, pc5 = upsample_coarse_to_5vx(
        X0, V0, pad_top=pad_tb, pad_bot=pad_tb, pad_left=pad_l, pad_right=pad_r
    )
    H5, W5 = V5_orig.shape
    r_band_min = pr5
    r_band_max = pr5 + (H - 1) * 4

    # Allowed outer extension mask: strictly LEFT of left edge OR RIGHT of right edge (and inside row band)!
    # Never let outer growth bleed into the interior hairpin seam gap (Stage 2 solves the seam cleanly!).
    ext_roi = np.zeros((H5, W5), dtype=bool)
    ext_roi[r_band_min : r_band_max + 1, : pc5 + 8] = True                              # left outer edge
    ext_roi[r_band_min : r_band_max + 1, pc5 + (W - 1) * 4 - 8 :] = True                # right outer edge
    if has_split_seam:
        # Also block a safety corridor around the seam from outer support contamination
        seam_5_lo = pc5 + (seam_c_lo - 4) * 4
        seam_5_hi = pc5 + (seam_c_hi + 4) * 4
        ext_roi[:, seam_5_lo : seam_5_hi + 1] = False

    pts_sum = np.where(V5_orig[..., None], P5_orig * 50.0, 0.0)
    w_sum = np.where(V5_orig, 50.0, 0.0)

    # Seed orientation-aware global _SelfOverlapIndex (10-vx stride)
    on, on_ok = _grid_normals_np(P5_orig, V5_orig)
    ov_idx = _SelfOverlapIndex(merge_every=24)
    sub2 = np.zeros_like(V5_orig); sub2[::2, ::2] = True
    orr, occ = np.where(V5_orig & on_ok & sub2)
    ov_idx.add_vertices(
        P5_orig[orr, occ].astype(np.float32),
        np.stack([orr, occ], axis=-1).astype(np.float32),
        on[orr, occ].astype(np.float32),
    )
    print(f"Seeded global 10-vx _SelfOverlapIndex with {len(orr):,} vertices.", flush=True)

    gf = int(model.fine_grid); half = gf // 2; side = int(model.cube_side)
    win = make_blend_window(gf, power=2.0, border_cells=1).astype(np.float64)
    S = int(args.stride)
    sr = r_band_min + (r_band_max - r_band_min) // 2
    sc = pc5 + ((W - 1) * 4) // 2
    r_off_lat = sr % S
    c_off_lat = sc % S
    n_kr = (H5 - r_off_lat - 1) // S + 1
    n_kc = (W5 - c_off_lat - 1) // S + 1

    def tile_center(kr: int, kc: int) -> tuple[int, int]:
        return kr * S + r_off_lat, kc * S + c_off_lat

    def est_tile_cube(kr: int, kc: int) -> tuple[int, int, int] | None:
        rc, cc = tile_center(kr, kc)
        ra0, rb0 = rc - half, rc + half + 1
        ca0, cb0 = cc - half, cc + half + 1
        sub_w = w_sum[ra0:rb0, ca0:cb0]
        sub_v = sub_w >= 0.05
        if not sub_v.any():
            return None
        p_sub = pts_sum[ra0:rb0, ca0:cb0][sub_v] / sub_w[sub_v, None]
        return enc_cache.cube_origin(p_sub.mean(axis=0))

    def tile_priority(kr: int, kc: int):
        rc, cc = tile_center(kr, kc)
        if not (max(half, r_band_min - 8) <= rc <= min(H5 - half - 1, r_band_max + 8) and half <= cc < W5 - half):
            return None
        ra0, rb0 = rc - half, rc + half + 1
        ca0, cb0 = cc - half, cc + half + 1
        sub_v = w_sum[ra0:rb0, ca0:cb0] >= 0.05
        sub_roi = ext_roi[ra0:rb0, ca0:cb0]
        n_val = int(sub_v.sum())
        n_emp = int(((~sub_v) & sub_roi).sum())
        if n_val < 90 or n_emp < 40:
            return None
        # Push outer frontier outward steadily column-by-column
        dist_edge = min(abs(cc - pc5), abs(cc - (pc5 + (W - 1) * 4)))
        return (dist_edge // S, abs(rc - sr) // S, -n_val)

    pq = []
    queued = set()
    accepted_set = set()
    attempted_cnt = Counter()
    last_support: dict[tuple[int, int], int] = {}
    reasons = Counter()
    for kr in range(n_kr):
        for kc in range(n_kc):
            pr = tile_priority(kr, kc)
            if pr is not None:
                heapq.heappush(pq, (pr, kr, kc))
                queued.add((kr, kc))
    print(f"[Stage 1: Extend] Initial outer-edge queue: {len(pq)} tiles (stride={S} [{S*5} vx], cube_stride={args.cube_stride} vx)", flush=True)

    decode_time_s = 0.0

    def run_outer_tile(kr: int, kc: int):
        nonlocal decode_time_s
        rc, cc = tile_center(kr, kc)
        ra0, rb0 = rc - half, rc + half + 1
        ca0, cb0 = cc - half, cc + half + 1
        cur_w_all = w_sum[ra0:rb0, ca0:cb0]
        cur_v_all = cur_w_all >= 0.05
        sub_roi = ext_roi[ra0:rb0, ca0:cb0]

        # Isolate connected component closest to tile center
        cur_v = cur_v_all.copy()
        lbl_c, nc_c = nd.label(cur_v)
        if nc_c > 1:
            rr_c, cc_c = np.where(cur_v)
            d2_c = (rr_c - half) ** 2 + (cc_c - half) ** 2
            best_cid = int(lbl_c[rr_c[int(np.argmin(d2_c))], cc_c[int(np.argmin(d2_c))]])
            cur_v = lbl_c == best_cid
        cur_w = np.where(cur_v, cur_w_all, 0.0)
        if int(cur_v.sum()) < 80:
            return False, "low_support", 0
        if int(((~cur_v_all) & sub_roi).sum()) < 25:
            return False, "already_full", 0

        cur_p = np.where(cur_v[..., None], pts_sum[ra0:rb0, ca0:cb0] / np.maximum(cur_w[..., None], 1e-8), 0.0)
        fit = fit_local_frame_from_grid(cur_p, cur_v, cur_w, (half, half), radius=16, max_center_dist=16)
        if fit is None:
            return False, "no_local_frame", 0
        anchor_glob, frame = fit

        c0_tup = enc_cache.cube_origin(anchor_glob)
        c0 = np.array(c0_tup, dtype=int)
        enc = enc_cache.get(c0_tup)
        if enc is None:
            return False, "empty_ct", 0

        t_d0 = time.perf_counter()
        ov_rr, ov_cc = np.where(cur_v)
        ov_pts = cur_p[ov_rr, ov_cc] - c0[None, :]
        ov_d2 = ((ov_rr - half) ** 2 + (ov_cc - half) ** 2).astype(np.float32)
        w_est = _estimate_winding_from_overlap(enc, ov_pts, ov_d2, dev)
        if w_est is None:
            return False, "no_winding_est", 0
        phi_t, emb_t = w_est
        phi_val = float(phi_t.item())
        emb_np = emb_t.detach().float().cpu().numpy().reshape(-1)

        anc_loc = _snap_anchor_to_same_winding(enc, (anchor_glob - c0).astype(np.float32), frame[2], phi_t, emb_t, dev)
        n_anc = sample_enc_nearest_gpu(enc["normal_zyx"], anc_loc, side)
        fr_al = align_frame_to_normal(frame, n_anc, blend=0.72, max_deg=60.0)
        if args.fiber_lock_blend > 0:
            fr_al = lock_frame_to_vertical_fiber(fr_al, v_ref_zyx, blend=args.fiber_lock_blend)

        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
            dec = model.decode_windings(
                enc,
                torch.zeros(1, dtype=torch.long, device=dev),
                torch.from_numpy(anc_loc[None]).to(dev, dtype=torch.float32),
                torch.from_numpy(fr_al[None]).to(dev, dtype=torch.float32),
                phi_m=phi_t.view(1),
                emb_m=emb_t.view(1, -1),
            )
        p_loc = dec["pts_33"][0].float().cpu().numpy()
        val_p = torch.sigmoid(dec["valid_33"][0].float()).cpu().numpy()
        decode_time_s += time.perf_counter() - t_d0

        v_loc = (val_p >= 0.38) & ((p_loc >= 6.0) & (p_loc <= side - 7.0)).all(axis=-1)
        if int(v_loc.sum()) < 45:
            return False, "too_few_valid", 0

        v_pts = p_loc[v_loc]
        ph_v = sample_enc_trilinear(enc["phase"], v_pts, (side, side, side))[:, 0]
        bp_v = sample_enc_trilinear(enc["band_p"], v_pts, (side, side, side))[:, 0]
        em_v = sample_enc_trilinear(enc["embedding"], v_pts, (side, side, side))
        em_v /= np.maximum(np.linalg.norm(em_v, axis=-1, keepdims=True), 1e-6)
        ok_w = (np.abs(ph_v - phi_val) <= 0.34) & ((em_v @ emb_np) >= 0.52) & (bp_v >= 0.06)
        v_new = np.zeros_like(v_loc); v_new[v_loc] = ok_w
        v_loc = keep_connected_component(v_new, cur_v, (half, half))
        if int(v_loc.sum()) < 45:
            return False, "winding_filtered", 0

        p_loc = untangle_tangential_pinwheels(p_loc, v_loc, n_iters=10)
        enc_n_grid = sample_enc_nearest_gpu(enc["normal_zyx"], p_loc, side)
        q_ctr = 0.25 * (p_loc[:-1, :-1] + p_loc[1:, :-1] + p_loc[:-1, 1:] + p_loc[1:, 1:])
        q_bp = sample_enc_nearest_gpu(enc["band_p"], q_ctr, side)
        v_loc = filter_patch_local_geometry(
            p_loc, v_loc, fr_al[2],
            max_edge=9.4, min_edge=1.4,
            enc_normals_zyx=enc_n_grid, min_enc_normal_cos=0.46, max_edge_normal_slope=0.58,
            quad_band_p=q_bp, min_quad_band_p=0.06,
        )
        v_loc = keep_connected_component(v_loc, cur_v, (half, half))
        if int(v_loc.sum()) < 45:
            return False, "geom_filtered", 0

        p_glob = p_loc + c0[None, None, :]
        p_glob, v_loc, _, _ = align_patch_uv_to_overlap(p_glob, v_loc, cur_p, cur_v, n_iters=5, ridge=18.0, max_disp=4.2)
        v_loc = keep_connected_component(v_loc, cur_v, (half, half))

        ov = v_loc & cur_v
        if int(ov.sum()) < 28:
            return False, "low_overlap", 0
        diff = p_glob[ov] - cur_p[ov]
        d3 = np.linalg.norm(diff, axis=-1)
        dn = np.abs(diff @ fr_al[2])
        if float(np.median(dn)) > 2.5 or float(np.percentile(dn, 90)) > 4.6 or float(np.median(d3)) > 11.5:
            return False, "ov_err", 0

        # Strict horizontal strip confinement + outer ROI lock
        z_ok = (p_glob[..., 0] >= z_min_s - 45.0) & (p_glob[..., 0] <= z_max_s + 45.0)
        new_m = v_loc & (~cur_v_all) & sub_roi & z_ok
        if int(new_m.sum()) < 20:
            return False, "no_new_area", 0
        v_loc = (v_loc & cur_v) | new_m

        # Orientation-aware single-wrap guard:
        #   - Direct collision (<6.5 vx) prevents sheet self-intersection,
        #   - Same-normal two-wrap stacking (dot >= +0.55) stops cleanly at 1 wrap offset at the far corner,
        #   - Opposite-normal legs across the oval (dot < 0) pass 100% freely!
        p_nrm, _ = _grid_normals_np(p_glob, v_loc)
        nr_, nc_ = np.where(new_m)
        q_pts = p_glob[nr_, nc_].astype(np.float32)
        q_rc = np.stack([ra0 + nr_, ca0 + nc_], axis=-1).astype(np.float32)
        q_n = p_nrm[nr_, nc_].astype(np.float32)
        hit_s, _, _, _, _ = ov_idx.query_nonlocal_collisions(
            q_pts, q_rc, q_n,
            dist_thresh_vx=6.5, min_grid_dist=8.0,
            check_two_wrap=False, spacing=5.0,
        )
        hit_w = query_same_normal_two_wrap(
            ov_idx, q_pts, q_rc, q_n,
            max_dist_vx=22.0, min_normal_vx=5.5,
            min_grid_dist=28.0, max_grid_dist=6000.0, min_normal_dot=0.55, spacing=5.0,
        )
        bad_c = hit_s | hit_w
        if bad_c.any():
            new_m[nr_[bad_c], nc_[bad_c]] = False
            v_loc[nr_[bad_c], nc_[bad_c]] = False
            v_loc = keep_connected_component(v_loc, cur_v, (half, half))
            new_m = v_loc & (~cur_v_all) & sub_roi & z_ok
            if int(new_m.sum()) < 20:
                return False, ("loop_closed" if hit_s.any() else "same_norm_wrap"), 0

        p_loc_crop = p_glob - c0[None, None, :]
        d_wall = np.minimum(p_loc_crop - 6.0, (side - 7.0) - p_loc_crop).min(axis=-1)
        taper = np.clip(d_wall / 12.0, 0.0, 1.0)
        w_add = np.where(v_loc & (~V5_orig[ra0:rb0, ca0:cb0]) & sub_roi & z_ok, win * (0.5 - 0.5 * np.cos(np.pi * taper)), 0.0)
        pts_sum[ra0:rb0, ca0:cb0] += w_add[..., None] * p_glob
        w_sum[ra0:rb0, ca0:cb0] += w_add

        nr2, nc2 = np.where(new_m)
        if len(nr2):
            keep2 = ((ra0 + nr2) % 2 == 0) & ((ca0 + nc2) % 2 == 0)
            if not keep2.any():
                keep2[::4] = True
            nr2s, nc2s = nr2[keep2], nc2[keep2]
            ov_idx.add_vertices(
                p_glob[nr2s, nc2s].astype(np.float32),
                np.stack([ra0 + nr2s, ca0 + nc2s], axis=-1).astype(np.float32),
                p_nrm[nr2s, nc2s].astype(np.float32),
            )
        return True, "ok", int(len(nr2))

    def pop_next():
        if args.cube_stride > 0 and (enc_cache._active_key is not None or enc_cache._vram):
            for idx in range(min(len(pq), 48)):
                _, kr_c, kc_c = pq[idx]
                if (kr_c, kc_c) in accepted_set or attempted_cnt[(kr_c, kc_c)] >= 2:
                    continue
                c0_e = est_tile_cube(kr_c, kc_c)
                if c0_e is not None and enc_cache.is_hot(c0_e):
                    it = pq.pop(idx)
                    heapq.heapify(pq)
                    return it
        return heapq.heappop(pq)

    att = 0; acc = 0; new_5vx = 0
    while pq and acc < args.max_tiles:
        _, kr, kc = pop_next()
        queued.discard((kr, kc))
        if (kr, kc) in accepted_set or attempted_cnt[(kr, kc)] >= 2:
            continue
        rc_t, cc_t = tile_center(kr, kc)
        cur_sup = int((w_sum[rc_t - half : rc_t + half + 1, cc_t - half : cc_t + half + 1] >= 0.05).sum())
        if (kr, kc) in last_support and cur_sup < last_support[(kr, kc)] + 60:
            continue
        if pq:
            c0_pf = est_tile_cube(pq[0][1], pq[0][2])
            if c0_pf is not None and not enc_cache.is_warm(c0_pf):
                vol_ct.prefetch_cube(c0_pf, side=side)
        att += 1
        ok, reason, n_new = run_outer_tile(kr, kc)
        if reason not in ("low_support", "no_local_frame"):
            attempted_cnt[(kr, kc)] += 1
            last_support[(kr, kc)] = cur_sup
        reasons[reason] += 1
        if ok:
            acc += 1
            accepted_set.add((kr, kc))
            new_5vx += n_new
            for dkr in (-2, -1, 0, 1, 2):
                for dkc in (-2, -1, 0, 1, 2):
                    nk = (kr + dkr, kc + dkc)
                    if nk not in accepted_set and nk not in queued and attempted_cnt[nk] < 2:
                        pr = tile_priority(*nk)
                        if pr is not None:
                            heapq.heappush(pq, (pr, nk[0], nk[1]))
                            queued.add(nk)
        if att % 20 == 0 or not pq or acc == args.max_tiles:
            el = time.time() - t0
            vc_cur = np.where((w_sum >= 0.05).any(axis=0))[0]
            span_c = (int(vc_cur[-1] - vc_cur[0]) // 4) if len(vc_cur) else 0
            print(
                f"  [extend] att={att} acc={acc} pq={len(pq)} width~{span_c} cols new_5vx=+{new_5vx:,} "
                f"({att/max(el,1e-3):.2f} t/s, {el:.1f}s) | {enc_cache.stats_str()} | top={reasons.most_common(4)}",
                flush=True,
            )

    # Extract coarse 20-vx extended grid (keeping original input vertices 100% bit-exact!)
    V5_new = (w_sum >= 0.05) & (~V5_orig)
    P5_fin = np.where(V5_orig[..., None], P5_orig, np.where(V5_new[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0))
    V5_fin = V5_orig | V5_new
    vr5, vc5 = np.where(V5_fin)
    r5a, r5b = max(0, int(vr5.min()) - 4), min(H5, int(vr5.max()) + 5)
    c5a, c5b = max(0, int(vc5.min()) - 4), min(W5, int(vc5.max()) + 5)
    p_sub, v_sub, fh, _ = seal_flat_5vx_pinholes(P5_fin[r5a:r5b, c5a:c5b].astype(np.float32), V5_fin[r5a:r5b, c5a:c5b], max_cells=96, min_normal_cos=0.84)
    P5_fin[r5a:r5b, c5a:c5b] = p_sub
    V5_fin[r5a:r5b, c5a:c5b] = v_sub

    Hp = H + 2 * pad_tb
    Wp = W + pad_l + pad_r
    X_ext = np.full((Hp, Wp, 3), np.nan, dtype=np.float64)
    V_ext = np.zeros((Hp, Wp), dtype=bool)
    G_ext = np.zeros((Hp, Wp), dtype=np.uint16)

    Xc = P5_fin[::4, ::4, ::-1].astype(np.float64)
    Vc = V5_fin[::4, ::4]
    X_ext[Vc] = Xc[Vc]
    V_ext |= Vc
    G_ext[Vc] = 2

    orig_mask = np.zeros_like(V_ext)
    orig_mask[pad_tb : pad_tb + H, pad_l : pad_l + W] = V0
    X_ext[pad_tb : pad_tb + H, pad_l : pad_l + W] = np.where(V0[..., None], X0, X_ext[pad_tb : pad_tb + H, pad_l : pad_l + W])
    V_ext[pad_tb : pad_tb + H, pad_l : pad_l + W] |= V0
    G_ext[orig_mask] = 1

    # Crease guard on newly extended vertices only (<= 42 vx)
    for _ in range(4):
        er = V_ext[1:, :] & V_ext[:-1, :] & (np.linalg.norm(X_ext[1:, :] - X_ext[:-1, :], axis=-1) > 42.0)
        ec = V_ext[:, 1:] & V_ext[:, :-1] & (np.linalg.norm(X_ext[:, 1:] - X_ext[:, :-1], axis=-1) > 42.0)
        bad = np.zeros_like(V_ext)
        bad[1:, :] |= er; bad[:-1, :] |= er; bad[:, 1:] |= ec; bad[:, :-1] |= ec
        drop = bad & (~orig_mask)
        if not drop.any():
            break
        V_ext[drop] = False; X_ext[drop] = np.nan; G_ext[drop] = 0

    # Gentle CT centerline re-snap on newly extended vertices only
    added_ext = V_ext & (~orig_mask)
    if added_ext.any():
        X_ext, sh_ext = smooth_ct_resnap(vol_ct, X_ext, V_ext, mask=added_ext, max_shift=1.2, smooth_sigma=1.5)
        print(f"[Stage 1: Extend] Added +{int(added_ext.sum()):,} coarse verts (CT resnap={sh_ext:.2f} vx)", flush=True)

    # Crop to valid bbox before Stage 2
    ar = np.where(V_ext.any(axis=1))[0]; ac = np.where(V_ext.any(axis=0))[0]
    r_crop0, c_crop0 = int(ar[0]), int(ac[0])
    X_ext = X_ext[r_crop0 : ar[-1] + 1, c_crop0 : ac[-1] + 1]
    V_ext = V_ext[r_crop0 : ar[-1] + 1, c_crop0 : ac[-1] + 1]
    G_ext = G_ext[r_crop0 : ar[-1] + 1, c_crop0 : ac[-1] + 1]

    # Stage 2: Seamless True-Arc-Length Hairpin Seam Solver (if input had a 2-piece split!)
    seam_col_vis = None
    seam_info = {}
    if has_split_seam and not args.no_seam_seal:
        lbl_e, nc_e = nd.label(V_ext)
        # Map the two extended halves back from original M1/M2 seed positions
        r1_s, c1_s = np.where(M1_orig)
        r2_s, c2_s = np.where(M2_orig)
        id1 = int(lbl_e[pad_tb + r1_s[len(r1_s) // 2] - r_crop0, pad_l + c1_s[len(c1_s) // 2] - c_crop0])
        id2 = int(lbl_e[pad_tb + r2_s[len(r2_s) // 2] - r_crop0, pad_l + c2_s[len(c2_s) // 2] - c_crop0])
        if id1 > 0 and id2 > 0 and id1 != id2:
            M1_ext = lbl_e == id1
            M2_ext = lbl_e == id2
            seam_col_vis = int(np.where(M1_ext)[1].max()) + 2
            X_fin, V_fin, G_fin, seam_info = solve_hairpin_seam_true_arclength(
                X_ext, V_ext, G_ext, M1_ext, M2_ext, enc_cache, vol_ct, target_step_vx=20.0
            )
        else:
            X_fin, V_fin, G_fin = X_ext, V_ext, G_ext
    else:
        X_fin, V_fin, G_fin = X_ext, V_ext, G_ext

    enc_cache.flush()

    # Keep largest connected component if tiny specks exist
    lbl_f, nc_f = nd.label(V_fin)
    if nc_f > 1:
        sz_f = np.bincount(lbl_f.ravel())[1:]
        keep_ids = [i + 1 for i, s in enumerate(sz_f) if s >= 100]
        if keep_ids:
            V_fin = np.isin(lbl_f, keep_ids)
            X_fin[~V_fin] = np.nan
            G_fin[~V_fin] = 0

    write_tifxyz(X_fin, V_fin, args.out_tifxyz, gen=G_fin, voxel_um=args.voxel_um)

    # Full quantitative audit!
    pts_f = X_fin[V_fin]
    er = np.linalg.norm(X_fin[1:, :] - X_fin[:-1, :], axis=-1)[V_fin[1:, :] & V_fin[:-1, :]]
    ec = np.linalg.norm(X_fin[:, 1:] - X_fin[:, :-1], axis=-1)[V_fin[:, 1:] & V_fin[:, :-1]]
    lbl_fin, nc_fin = nd.label(V_fin)
    # Closure check between leftmost 8 cols and rightmost 8 cols!
    m_l = V_fin.copy(); m_l[:, 8:] = False
    m_r = V_fin.copy(); m_r[:, :-8] = False
    if m_l.any() and m_r.any():
        d_lr, _ = cKDTree(X_fin[m_r]).query(X_fin[m_l], k=1)
        close_min, close_med = float(d_lr.min()), float(np.median(d_lr))
    else:
        close_min = close_med = float("nan")
    ct_med = float(np.median(vol_ct.sample_points_zyx(pts_f[::2, ::-1])))

    sob = {}
    if args.preview:
        ttl = (
            f"{Path(args.out_tifxyz).name}: {V_fin.shape} valid={int(V_fin.sum()):,} (+{int(V_fin.sum())-int(V0.sum()):,}) | "
            f"CCs={nc_fin} | ends d3={close_min:.1f}vx (med {close_med:.1f}vx) | CT={ct_med:.0f}"
        )
        sob = render_wrap_verification_board(
            vol_ct, X_fin, V_fin, G_fin, X0, V0, Path(args.preview), ttl, seam_col=seam_col_vis
        )

    el_tot = time.time() - t0
    print(f"\n=== FINAL WRAP & SEAM AUDIT: {Path(args.out_tifxyz).name} ({el_tot:.1f}s) ===", flush=True)
    print(f"  Shape     : {V_fin.shape}, valid={int(V_fin.sum()):,} (orig={int(V0.sum()):,}, +{int(V_fin.sum())-int(V0.sum()):,}), 4-CCs={nc_fin}", flush=True)
    print(f"  BBox      : X=[{pts_f[:,0].min():.0f}..{pts_f[:,0].max():.0f}] Y=[{pts_f[:,1].min():.0f}..{pts_f[:,1].max():.0f}] Z=[{pts_f[:,2].min():.0f}..{pts_f[:,2].max():.0f}]", flush=True)
    print(f"  Edges     : row med={np.median(er):.2f} p95={np.percentile(er,95):.2f} | col med={np.median(ec):.2f} p95={np.percentile(ec,95):.2f}", flush=True)
    print(f"  End Gap   : left-end <-> right-end min={close_min:.1f} vx, med={close_med:.1f} vx (1 wrap ~10-14 vx!)", flush=True)
    print(f"  Cache     : {enc_cache.stats_str()} | decode={decode_time_s:.1f}s | CT_med={ct_med:.1f}", flush=True)
    if seam_info:
        print(f"  Seam      : {seam_info}", flush=True)
    if sob:
        print(f"  Sobel Fib : glob={sob['sobel_glob']:+.2f} deg | |ang| p50={sob['sobel_p50']:.1f} p90={sob['sobel_p90']:.1f} | <=8deg={sob['sobel_le8']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
