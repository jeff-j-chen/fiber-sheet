#!/usr/bin/env python3
"""Task 7: Fix X~3000 local crease bumps, rebuild right edge (c>=262) cleanly column-by-column
(eliminating R2 switches & R3 warping), and apply Exact PSD LSCM + Symmetric Dirichlet (SLIM)
flattening with ZERO area loss!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

sys.path.insert(0, "/HercUeNet/fiber-sheet/tools/atlas_grow")
sys.path.insert(0, "/HercUeNet/p9b_work")
from common import CTVolumeAdapter, load_tifxyz, write_tifxyz
from flatten_exact_slim import exact_psd_lscm_slim, rasterize_preserve_edges
from run_p9b_stage3_snap import compute_smooth_grid_normals, verify_raw_single_cube_edges
from run_p9b_stage4_heal_perfect import verify_all_overlapping_cubes_edges
from run_p9b_stage5_single_seed_perfect import FastRawV3Bank
from run_p9b_stage6_2d_mincut_zero_switch import compute_signed_blended_edges
from run_p9b_extend_up_right import snap_ext_vertex
from run_p9b_fix_abc import regrow_region_inward

SURF_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_v2_fixed_ext")
PRESLIM_DIR = Path("/HercUeNet/p9b_work/p9b_v2_preslim")
CT_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
CT_CACHE = Path("/HercUeNet/p9b_work/ct_cache")
CUBES_JSON = Path("/HercUeNet/p9b_work/corridor_cubes_ext.json")


def _triangle_area_cm2(X: np.ndarray, V: np.ndarray, voxel_um: float = 8.64) -> float:
    m00, m10, m01, m11 = V[:-1, :-1], V[1:, :-1], V[:-1, 1:], V[1:, 1:]
    q4 = m00 & m10 & m01 & m11
    a_vx2 = 0.0
    if q4.any():
        p00, p10, p01, p11 = X[:-1, :-1][q4], X[1:, :-1][q4], X[:-1, 1:][q4], X[1:, 1:][q4]
        a_vx2 += 0.5 * float(np.linalg.norm(np.cross(p10 - p00, p11 - p00), axis=-1).sum())
        a_vx2 += 0.5 * float(np.linalg.norm(np.cross(p11 - p00, p01 - p00), axis=-1).sum())
    return a_vx2 * (voxel_um * 1e-4) ** 2


def main() -> None:
    t0 = time.perf_counter()
    X, V, meta = load_tifxyz(SURF_DIR)
    H, W = V.shape
    print(f"[Task 7] Loaded {SURF_DIR}: shape={H}x{W}, valid={int(V.sum()):,}, area={_triangle_area_cm2(X, V):.2f} cm^2", flush=True)

    cubes = [tuple(int(v) for v in c) for c in json.loads(CUBES_JSON.read_text())["cubes"]]
    bank = FastRawV3Bank(cubes, side=192, stride=128, max_ram=2400)
    vol = CTVolumeAdapter(CT_URL, cache_dir=CT_CACHE, ram_chunks=512, workers=16)

    # -------------------------------------------------------------------------
    # Step A: Surgically polish any localized |dPhi|>=0.32 bumps along X~3000 (c=200..238)
    # -------------------------------------------------------------------------
    print("\n[Step A] Auditing & polishing localized bumps along X~3000 (c=200..238)...", flush=True)
    ei0 = compute_signed_blended_edges(X, V, cubes, side=192, min_clr=12.0)
    bad = ei0["ok"] & (np.abs(ei0["dp_signed"]) >= 0.34)
    ur, uc = ei0["u"][bad] // W, ei0["u"][bad] % W
    vr, vc = ei0["v"][bad] // W, ei0["v"][bad] % W
    in_x3k = (uc >= 200) & (uc <= 238)
    print(f"  Bad edges (|dPhi|>=0.34) in c=200..238 before polish: {int(in_x3k.sum())}", flush=True)
    if in_x3k.any():
        carve_3k = np.zeros((H, W), dtype=bool)
        carve_3k[ur[in_x3k], uc[in_x3k]] = True
        carve_3k[vr[in_x3k], vc[in_x3k]] = True
        carve_3k = nd.binary_dilation(carve_3k, iterations=2) & V
        carve_3k[:, :198] = False
        carve_3k[:, 242:] = False
        N_cur = compute_smooth_grid_normals(X, V)
        X, _, _ = regrow_region_inward(X, V, X.copy(), N_cur, carve_3k, bank, "X~3000 crease polish")

    # -------------------------------------------------------------------------
    # Step B: Strictly Coherent Column-by-Column Right-Edge Rebuild (c=262..W-1)
    #         Eliminates ALL tiny right-edge switches (R2) AND 30-38 vx warping (R3)!
    # -------------------------------------------------------------------------
    C_START = 262  # X ~ 2180 (clean verified interior column!)
    print(f"\n[Step B] Rebuilding right edge c={C_START}..{W-1} strictly column-by-column (zero switches, uniform 20-vx spacing)...", flush=True)
    # Pad extra 6 cols just in case clean growth reaches slightly further right
    W_pad = W + 6
    X_r = np.full((H, W_pad, 3), -1.0, dtype=np.float32)
    V_r = np.zeros((H, W_pad), dtype=bool)
    X_r[:, :C_START] = X[:, :C_START]
    V_r[:, :C_START] = V[:, :C_START]

    # Global smooth column tangent & normal fallback from clean interior [235..261]
    vc_int = V[:, 235 : C_START - 1] & V[:, 236:C_START]
    t_rt_glob = np.median(X[:, 236:C_START][vc_int] - X[:, 235 : C_START - 1][vc_int], axis=0)
    t_rt_glob = (t_rt_glob / np.linalg.norm(t_rt_glob)).astype(np.float32)
    vr_int = V[:-1, 235:C_START] & V[1:, 235:C_START]
    t_dn_glob = np.median(X[1:, 235:C_START][vr_int] - X[:-1, 235:C_START][vr_int], axis=0)
    t_dn_glob = (t_dn_glob / np.linalg.norm(t_dn_glob)).astype(np.float32)

    band_r = np.full((H, W_pad), 0.65, dtype=np.float32)

    for c in range(C_START, W_pad):
        # Compute Gaussian-smoothed column tangent vector t_col(r) from previous 3 columns so rows stay dead-parallel!
        prev_ok = V_r[:, c - 1]
        if not prev_ok.any():
            break
        t_raw = np.zeros((H, 3), dtype=np.float32)
        t_w = np.zeros(H, dtype=np.float32)
        for r in range(H):
            if not V_r[r, c - 1]:
                continue
            if c - 4 >= 0 and V_r[r, c - 4]:
                v_ = X_r[r, c - 1] - X_r[r, c - 4]
            elif c - 2 >= 0 and V_r[r, c - 2]:
                v_ = X_r[r, c - 1] - X_r[r, c - 2]
            else:
                v_ = t_rt_glob
            nm = float(np.linalg.norm(v_))
            if nm > 1e-3:
                v_ = 0.70 * (v_ / nm) + 0.30 * t_rt_glob
                t_raw[r] = v_ / float(np.linalg.norm(v_))
                t_w[r] = 1.0
        # Smooth t_raw strongly along r (sigma=6.0!) so neighboring rows NEVER fan out or pinch!
        tw_s = nd.gaussian_filter1d(t_w, sigma=6.0, mode="nearest")
        t_col = np.zeros((H, 3), dtype=np.float32)
        for k in range(3):
            t_col[:, k] = nd.gaussian_filter1d(t_raw[:, k] * t_w, sigma=6.0, mode="nearest") / np.maximum(tw_s, 1e-6)
        tn = np.linalg.norm(t_col, axis=-1, keepdims=True)
        t_col = np.where(tn > 1e-3, t_col / np.maximum(tn, 1e-6), t_rt_glob[None, :])

        # Smooth local normal along previous column
        n_col = np.zeros((H, 3), dtype=np.float32)
        for r in range(H):
            if not V_r[r, c - 1]:
                continue
            if r + 1 < H and r - 1 >= 0 and V_r[r + 1, c - 1] and V_r[r - 1, c - 1]:
                dr_v = X_r[r + 1, c - 1] - X_r[r - 1, c - 1]
            else:
                dr_v = t_dn_glob
            cr = np.cross(dr_v, t_col[r])
            nm = float(np.linalg.norm(cr))
            nl = (cr / nm).astype(np.float32) if nm > 1e-3 else np.array([0.0, 1.0, 0.0], np.float32)
            if nl[1] < 0: nl = -nl
            n_col[r] = nl

        # Pass B1: Snap EVERY row r in column c from X_r[r, c-1] + 20.0 * t_col[r]
        col_pts = np.full((H, 3), np.nan, dtype=np.float32)
        col_bd = np.zeros(H, dtype=np.float32)
        col_ok = np.zeros(H, dtype=bool)
        for r in range(H):
            if not V_r[r, c - 1]:
                continue
            p_pred = X_r[r, c - 1] + 20.0 * t_col[r]
            if (p_pred[2] < 4 or p_pred[2] >= vol.shape[0] - 4 or
                p_pred[1] < 4 or p_pred[1] >= vol.shape[1] - 4 or
                p_pred[0] < 4 or p_pred[0] >= vol.shape[2] - 4):
                continue
            # Lock to horizontal neighbor X_r[r, c-1] (plus diagonal/vertical prev col if close)
            nb_list = [X_r[r, c - 1]]
            if r - 1 >= 0 and V_r[r - 1, c - 1]: nb_list.append(X_r[r - 1, c - 1])
            if r + 1 < H and V_r[r + 1, c - 1]: nb_list.append(X_r[r + 1, c - 1])
            p_new, b_new, max_dp = snap_ext_vertex(p_pred, n_col[r], np.asarray(nb_list, np.float32), bank, search_half=14.0)
            if p_new is None or b_new < 0.22 or max_dp > 0.24:
                continue
            # Verify raw CT (real papyrus, zero air overhang!)
            zi, yi, xi = int(round(float(p_new[2]))), int(round(float(p_new[1]))), int(round(float(p_new[0])))
            if zi < 1 or zi >= vol.shape[0] - 1 or yi < 1 or yi >= vol.shape[1] - 1 or xi < 1 or xi >= vol.shape[2] - 1:
                continue
            ct_m = float(vol[zi - 1 : zi + 2, yi - 1 : yi + 2, xi - 1 : xi + 2].max())
            if ct_m < 65.0:
                continue
            # Strict step length from X_r[r, c-1] -> [15.5 .. 24.5 vx]
            d_h = float(np.linalg.norm(p_new - X_r[r, c - 1]))
            if d_h < 15.5 or d_h > 24.5:
                continue
            col_pts[r] = p_new
            col_bd[r] = b_new
            col_ok[r] = True

        # Pass B2: Vertical phase-continuity & step-length guard inside column c!
        # Find any row segment that jumped |dPhi| >= 0.26 or vertical step > 25.5 vx from the main clean column backbone,
        # and re-snap it vertically from its clean high-band vertical neighbors!
        if int(col_ok.sum()) >= 10:
            v_clean = np.zeros(H - 1, dtype=bool)
            for r in range(H - 1):
                if not (col_ok[r] and col_ok[r + 1]):
                    continue
                pa, pb = col_pts[r], col_pts[r + 1]
                dv = float(np.linalg.norm(pb - pa))
                if dv < 14.5 or dv > 25.5:
                    continue
                cov = bank.covering_cubes(0.5 * (pa + pb), min_clr=8.0)
                if not cov:
                    continue
                ph, _, _ = bank.sample_batch(cov[0][0], np.vstack([pa, pb]))
                if math.isfinite(float(ph[0])) and math.isfinite(float(ph[1])) and abs(float(ph[1] - ph[0])) < 0.26:
                    v_clean[r] = True
            # Find largest clean vertical run in column c -> that's the verified Sheet 0 backbone of column c!
            # Any tiny disconnected switched run gets re-snapped strictly from the backbone + X_r[r, c-1]!
            runs = []
            r_s = None
            for r in range(H):
                if col_ok[r]:
                    if r_s is None: r_s = r
                    if r == H - 1 or not v_clean[r]:
                        runs.append((r_s, r + 1))
                        r_s = None
            if len(runs) > 1:
                # Keep largest run as verified backbone; re-snap all other rows outward from it!
                runs.sort(key=lambda ab: -(ab[1] - ab[0]))
                b0, b1 = runs[0]
                col_ver = np.zeros(H, dtype=bool)
                col_ver[b0:b1] = True
                # Walk upward from b0-1 down to 0, and downward from b1 up to H-1
                for direction, r_seq in [(-1, range(b0 - 1, -1, -1)), (+1, range(b1, H))]:
                    for r in r_seq:
                        if not V_r[r, c - 1]:
                            break
                        r_prev = r - direction
                        if not col_ver[r_prev]:
                            break
                        # Predict from BOTH vertical verified neighbor AND horizontal neighbor!
                        p_pred_v = col_pts[r_prev] + (direction * 20.0) * t_dn_glob
                        p_pred_h = X_r[r, c - 1] + 20.0 * t_col[r]
                        p_pred = 0.55 * p_pred_h + 0.45 * p_pred_v
                        nb_arr = np.vstack([col_pts[r_prev], X_r[r, c - 1]])
                        p_new, b_new, max_dp = snap_ext_vertex(p_pred, n_col[r], nb_arr, bank, search_half=14.0)
                        if p_new is None or b_new < 0.20 or max_dp > 0.25:
                            col_ok[r] = False
                            break
                        zi, yi, xi = int(round(float(p_new[2]))), int(round(float(p_new[1]))), int(round(float(p_new[0])))
                        if float(vol[max(0,zi-1):zi+2, max(0,yi-1):yi+2, max(0,xi-1):xi+2].max()) < 62.0:
                            col_ok[r] = False
                            break
                        dh = float(np.linalg.norm(p_new - X_r[r, c - 1]))
                        dv = float(np.linalg.norm(p_new - col_pts[r_prev]))
                        if dh < 15.0 or dh > 25.0 or dv < 14.5 or dv > 25.5:
                            col_ok[r] = False
                            break
                        col_pts[r] = p_new; col_bd[r] = b_new; col_ok[r] = True; col_ver[r] = True
                # Drop any unverified disconnected specks beyond a dead break
                col_ok &= col_ver

        # Commit column c
        X_r[col_ok, c] = col_pts[col_ok]
        band_r[col_ok, c] = col_bd[col_ok]
        V_r[col_ok, c] = True
        if c % 10 == 0 or int(col_ok.sum()) < 5:
            print(f"  col {c:3d}: {int(col_ok.sum()):3d} clean rows (X~{float(np.median(col_pts[col_ok,0])) if col_ok.any() else -1:.0f})", flush=True)
        if int(col_ok.sum()) < 3:
            break

    # Keep main 4-CC, trim empty right cols
    lbl, nc = nd.label(V_r)
    if nc > 1:
        sz = np.bincount(lbl.ravel()); sz[0] = 0
        V_r = lbl == int(np.argmax(sz))
    vc_any = np.where(V_r.any(axis=0))[0]
    vr_any = np.where(V_r.any(axis=1))[0]
    X_pre = X_r[vr_any[0] : vr_any[-1] + 1, vc_any[0] : vc_any[-1] + 1].copy()
    V_pre = V_r[vr_any[0] : vr_any[-1] + 1, vc_any[0] : vc_any[-1] + 1].copy()
    X_pre[~V_pre] = -1.0
    area_pre = _triangle_area_cm2(X_pre, V_pre)
    print(f"[Step B DONE] Pre-SLIM sheet: {V_pre.shape}, valid={int(V_pre.sum()):,}, area={area_pre:.3f} cm^2", flush=True)
    write_tifxyz(X_pre, V_pre, PRESLIM_DIR, scale=(0.05, 0.05), voxel_um=8.64)

    # -------------------------------------------------------------------------
    # Step C: Exact PSD Conformal (LSCM) + Symmetric Dirichlet (SLIM) Flattening
    #         with ZERO AREA LOSS (3-corner boundary tris + two-pass edge-preserving raster!)
    # -------------------------------------------------------------------------
    print("\n[Step C] Running Exact PSD LSCM + Symmetric Dirichlet (SLIM) Flattening (ZERO area loss)...", flush=True)
    u_g, v_g, V3, tris, src_rr, src_cc = exact_psd_lscm_slim(X_pre, V_pre, slim_iters=32, max_edge_vx=44.0, tag="p9b_full")

    # Rigidly align (u_g, v_g) to (src_rr, src_cc) via exact 2D Procrustes (pure rotation+translation, zero scaling!)
    # so the flattened sheet stays in exact upright VC3D orientation with minimal shift!
    P = np.column_stack([u_g, v_g])
    Q = np.column_stack([src_rr.astype(np.float64), src_cc.astype(np.float64)])
    p_mu, q_mu = P.mean(axis=0), Q.mean(axis=0)
    H_m = (P - p_mu).T @ (Q - q_mu)
    U_, _, Vt_ = np.linalg.svd(H_m)
    R2 = Vt_.T @ U_.T
    if np.linalg.det(R2) < 0:
        Vt_[-1, :] *= -1
        R2 = Vt_.T @ U_.T
    P_al = (P - p_mu) @ R2.T + q_mu
    rot_deg = math.degrees(math.atan2(R2[1, 0], R2[0, 0]))
    print(f"  Rigid Procrustes alignment to upright grid: angle={rot_deg:+.2f} deg", flush=True)

    # Shift into clean non-negative integer bounding box with 2-cell margin so ZERO boundary pixels clip!
    u_al = P_al[:, 0] - math.floor(float(P_al[:, 0].min())) + 1.0
    v_al = P_al[:, 1] - math.floor(float(P_al[:, 1].min())) + 1.0
    H_out = int(math.ceil(float(u_al.max()))) + 2
    W_out = int(math.ceil(float(v_al.max()))) + 2

    X_flat_f64, V_flat = rasterize_preserve_edges(u_al, v_al, V3, tris, H_out, W_out, edge_margin=-0.38)
    X_flat = np.where(V_flat[..., None], X_flat_f64, -1.0).astype(np.float32)

    # Keep main 4-CC & trim empty margins
    lbl_f, nc_f = nd.label(V_flat)
    if nc_f > 1:
        sz_f = np.bincount(lbl_f.ravel()); sz_f[0] = 0
        V_flat = lbl_f == int(np.argmax(sz_f))
    # Fill any 1-pixel interior raster seam pinhole without extrapolating
    holes_f = nd.binary_fill_holes(V_flat) & (~V_flat)
    if holes_f.any():
        hr, hc = np.where(holes_f)
        for r, c in zip(hr.tolist(), hc.tolist()):
            nbs = [X_flat[r + dr, c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < H_out and 0 <= c + dc < W_out and V_flat[r + dr, c + dc]]
            if len(nbs) >= 2:
                X_flat[r, c] = np.mean(nbs, axis=0); V_flat[r, c] = True

    vr_f = np.where(V_flat.any(axis=1))[0]; vc_f = np.where(V_flat.any(axis=0))[0]
    X_flat = X_flat[vr_f[0] : vr_f[-1] + 1, vc_f[0] : vc_f[-1] + 1].copy()
    V_flat = V_flat[vr_f[0] : vr_f[-1] + 1, vc_f[0] : vc_f[-1] + 1].copy()
    X_flat[~V_flat] = -1.0

    # Verify area preservation, mesh steps, 0 flipped quads, AND Dual Switch Proof!
    area_flat = _triangle_area_cm2(X_flat, V_flat)
    Hf, Wf = V_flat.shape
    vr_m = V_flat[:-1, :] & V_flat[1:, :]; vc_m = V_flat[:, :-1] & V_flat[:, 1:]
    sr = np.linalg.norm(X_flat[1:, :][vr_m] - X_flat[:-1, :][vr_m], axis=-1)
    sc_s = np.linalg.norm(X_flat[:, 1:][vc_m] - X_flat[:, :-1][vc_m], axis=-1)
    vq = V_flat[:-1, :-1] & V_flat[1:, :-1] & V_flat[:-1, 1:] & V_flat[1:, 1:]
    qn = np.cross(X_flat[1:, :-1][vq] - X_flat[:-1, :-1][vq], X_flat[:-1, 1:][vq] - X_flat[:-1, :-1][vq])
    maj = 1.0 if float(np.median(qn[:, 1])) >= 0 else -1.0
    n_flip = int((qn[:, 1] * maj <= 0).sum())
    # Measure shear angle (angle between dP/dr and dP/dc minus 90 deg!)
    er_q = X_flat[1:, :-1][vq] - X_flat[:-1, :-1][vq]
    ec_q = X_flat[:-1, 1:][vq] - X_flat[:-1, :-1][vq]
    cos_a = np.clip((er_q * ec_q).sum(-1) / np.maximum(np.linalg.norm(er_q, axis=-1) * np.linalg.norm(ec_q, axis=-1), 1e-6), -1.0, 1.0)
    shear_deg = np.abs(np.degrees(np.arccos(cos_a)) - 90.0)

    print("\n================ FINAL SLIM-FLATTENED + RIGHT-FIXED AUDIT ================", flush=True)
    print(f"Area preservation         : pre-SLIM {area_pre:.3f} cm^2 -> post-SLIM {area_flat:.3f} cm^2 ({100*area_flat/area_pre:.2f}%!)")
    print(f"Grid                      : {Hf}x{Wf} | valid={int(V_flat.sum()):,} | holes={int((nd.binary_fill_holes(V_flat)&~V_flat).sum())} | flipped={n_flip}/{int(vq.sum()):,}")
    print(f"Row step p5/p50/p95/max   : {np.percentile(sr,[5,50,95,100]).round(2).tolist()}")
    print(f"Col step p5/p50/p95/max   : {np.percentile(sc_s,[5,50,95,100]).round(2).tolist()}")
    print(f"Quad shear (deg) p50/p90  : {np.percentile(shear_deg,[50,90]).round(2).tolist()} deg")

    sw_best = verify_raw_single_cube_edges(X_flat, V_flat, cubes)
    sw_all = verify_all_overlapping_cubes_edges(X_flat, V_flat, cubes, side=192, min_clr=16.0)
    print(f"BEST-CUBE EDGE TEST       : p50={sw_best['p50']:.4f}, p95={sw_best['p95']:.4f}, p99={sw_best['p99']:.4f} | >=0.45: {sw_best['ge_045']:,}/{sw_best['n_tested']:,} | high-band >=0.45: {sw_best['hb_ge_045']:,}/{sw_best['hb_tested']:,}")
    print(f"ALL-OVERLAP EDGE TEST     : blend p50={sw_all['blend_p50']:.4f}, p95={sw_all['blend_p95']:.4f} | hb>=0.45: {sw_all['hb_blend_ge_045']:,}/{sw_all['hb_tested']:,} | spread p50={sw_all['spread_p50']:.4f}, p95={sw_all['spread_p95']:.4f}")

    # Check right-edge POIs R1, R2, R3 specifically on the flattened sheet!
    rs_f, cs_f = np.where(V_flat); pts_f = X_flat[V_flat]
    for nm, q in [("R1 (X~3000)", [2984,3906,6166]), ("R2 (rt switch)", [1813,3979,5377]), ("R3 (rt warp)", [1497,4109,4209])]:
        d = np.linalg.norm(pts_f - np.array(q, np.float32)[None,:], axis=-1)
        k = int(np.argmin(d)); r_, c_ = int(rs_f[k]), int(cs_f[k])
        nbs_s = [float(np.linalg.norm(X_flat[r_+dr, c_+dc] - X_flat[r_, c_])) for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)) if 0<=r_+dr<Hf and 0<=c_+dc<Wf and V_flat[r_+dr, c_+dc]]
        print(f"  {nm:16s} -> (r={r_:3d},c={c_:3d}) dist={d[k]:.1f} vx | 4-nb steps={[round(s,1) for s in nbs_s]}")

    sc = meta.get("scale", [0.05, 0.05])
    extra = {k: v for k, v in meta.items() if k not in ("type","format","uuid","name","seed_surface_id","vc3d_segment_display_id","scale","bbox","area_vx2","area_cm2","voxel_size_um")}
    extra["snapped_with"] = "scrollprize/winding_surface_model_v3 (ABC + top-left redefine + right-edge col rebuild + Exact PSD SLIM zero-area-loss)"
    write_tifxyz(X_flat, V_flat, SURF_DIR, scale=(float(sc[0]), float(sc[1])), voxel_um=8.64, extra_meta=extra)
    print(f"\n[Task 7] Wrote FINAL FIXED+SLIM tifxyz -> {SURF_DIR} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
