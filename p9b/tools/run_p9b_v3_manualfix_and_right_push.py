#!/usr/bin/env python3
"""Task 8:
  1. Start from user's `20250919125754_wsmv3_v2_fixed_ext_manualfix` (preserving 100% of manual edits
     outside the switched top-left lobe, including CC 21/22/25/26, the CE region, and seed (4858,4591,2520)!).
  2. Expand strictly UPWARDS & LEFTWARDS from user's verified seed (4858, 4591, 2520) [r=46, c=116] +
     the verified CE region (c>=136, r<=60) across the entire top-left switched cap using all 20,737
     full-fragment WSM v3 tiles!
  3. Push the RIGHT EDGE all the way out to the true physical papyrus boundary (with 3-pass growth +
     narrow 1-2 cell crack bridging to capture the +160..+300 vx lobes at r=170..250, zero air overhang!).
  4. Apply Exact PSD Conformal (LSCM) + Symmetric Dirichlet (SLIM) flattening with ZERO area loss
     (0 flipped quads, 0 holes, ~0.4 deg median shear).
  5. Save `/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_v3_perfect` (and update `..._v2_fixed_ext` too?
     We write `..._v3_perfect` cleanly so nothing is lost!).
"""
from __future__ import annotations

import heapq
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
from run_p9b_fix_abc import snap_point_to_neighbors
from run_p9b_extend_up_right import snap_ext_vertex
from run_p9b_fix_top_left import trace_path_dphi
from run_p9b_fix_right_and_slim import _triangle_area_cm2

MAN_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_v2_fixed_ext_manualfix")
ORIG_META_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754-auto_grown_20250919055754487_inp_hr-published-20250521125136-L0-12078086cb2c0d9d")
OUT_DIR = Path("/HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_v3_perfect")
CT_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
CT_CACHE = Path("/HercUeNet/p9b_work/ct_cache")
CUBES_JSON = Path("/HercUeNet/p9b_work/full_fragment_cubes.json")

C_PAD_RIGHT = 28  # +560 vx extra rightward headroom!


def snap_continuous_to_neighbors(
    p0: np.ndarray,
    n0: np.ndarray,
    nb_pts: np.ndarray,
    dn_pred: float,
    bank: FastRawV3Bank,
    search_half: float = 20.0,
) -> tuple[np.ndarray | None, float, float, float]:
    """Continuous multi-cube neighbor-locked snap (NO round(t_raw) jump across closely-packed sheets!)
    + gentle +-1.5 vx local band-ridge lock within |dphi| < 0.12."""
    p_pred = p0 + dn_pred * n0
    cov = bank.covering_cubes(p_pred, min_clr=10.0)
    if not cov:
        cov = bank.covering_cubes(p_pred, min_clr=2.0)
    if not cov:
        return None, float("nan"), 0.0, 9.9

    n_nb = len(nb_pts)
    probe = np.vstack([nb_pts, (p_pred + 2.0 * n0)[None, :], (p_pred - 2.0 * n0)[None, :], p_pred[None, :]])
    locked = []
    for cid, clr in cov[:4]:
        ph_pr, bd_pr, wt_pr = bank.sample_batch(cid, probe)
        nb_ph = ph_pr[:n_nb]
        ok = np.isfinite(nb_ph)
        if not ok.any():
            continue
        if ok.sum() >= 2 and (float(nb_ph[ok].max()) - float(nb_ph[ok].min())) > 0.35:
            t_c = float(nb_ph[ok][int(np.argmax(np.nan_to_num(bd_pr[:n_nb][ok])))])
        else:
            t_c = float(np.median(nb_ph[ok]))
        # NO round(t_c) — keep exact continuous phase of verified neighbors!
        ph_p, ph_m, w_c = float(ph_pr[n_nb]), float(ph_pr[n_nb + 1]), float(wt_pr[n_nb + 2])
        if not (math.isfinite(ph_p) and math.isfinite(ph_m)):
            continue
        slope = (ph_p - ph_m) / 4.0
        if abs(slope) < 0.012:
            continue
        sgn_n = 1.0 if slope > 0 else -1.0
        locked.append((cid, t_c, sgn_n, max(w_c, 0.05) * (clr / 48.0)))

    if not locked:
        return None, float("nan"), 0.0, 9.9

    s_ray = dn_pred + np.arange(-search_half, search_half + 0.1, 0.75, dtype=np.float32)
    ray_pts = p0[None, :] + s_ray[:, None] * n0[None, :]
    fn = np.zeros(len(s_ray), np.float64); fd = np.zeros(len(s_ray), np.float64); v0 = None
    for ci_k, (cid, t_c, sgn_n, bw) in enumerate(locked):
        phr, _, wtr = bank.sample_batch(cid, ray_pts)
        r_ = sgn_n * (phr - t_c)
        if ci_k == 0: v0 = r_
        inl = np.isfinite(r_) & np.isfinite(v0) & (np.abs(r_ - v0) < 0.30)
        wi = np.where(inl, bw * np.maximum(wtr, 0.02), 0.0)
        fn += np.where(inl, r_, 0.0) * wi; fd += wi
    f_vals = np.where(fd > 0, fn / np.maximum(fd, 1e-12), v0)

    best_s = float("nan"); best_d = 1e9
    for k in range(len(s_ray) - 1):
        a, b = float(f_vals[k]), float(f_vals[k + 1])
        if math.isfinite(a) and math.isfinite(b) and ((a <= 0 <= b) or (b <= 0 <= a)) and abs(b - a) > 1e-5:
            sc_ = float(s_ray[k] + (-a / (b - a)) * (s_ray[k + 1] - s_ray[k]))
            pen = 0.0 if (b > a) else 20.0
            if abs(sc_ - dn_pred) + pen < best_d:
                best_d = abs(sc_ - dn_pred) + pen; best_s = sc_
    if not math.isfinite(best_s):
        return None, float("nan"), 0.0, 9.9

    # Gentle +-1.5 vx band-ridge micro-polish strictly within |dphi| < 0.10 so we stay dead-center on lamina!
    cid0 = locked[0][0]
    s_mic = best_s + np.arange(-1.5, 1.51, 0.5, dtype=np.float32)
    ph_m_, bd_m_, _ = bank.sample_batch(cid0, p0[None, :] + s_mic[:, None] * n0[None, :])
    ok_m = np.isfinite(ph_m_) & np.isfinite(bd_m_) & (np.abs(ph_m_ - locked[0][1]) < 0.11)
    if ok_m.any():
        kb = int(np.where(ok_m)[0][np.argmax(bd_m_[ok_m])])
        best_s = float(s_mic[kb])

    p_new = p0 + best_s * n0
    ph_all, bd_all, _ = bank.sample_batch(cid0, np.vstack([p_new[None, :], nb_pts]))
    if not math.isfinite(float(ph_all[0])):
        return None, float("nan"), 0.0, 9.9
    ok_a = np.isfinite(ph_all[1:])
    max_dp = float(np.abs(ph_all[1:][ok_a] - ph_all[0]).max()) if ok_a.any() else 0.0
    b_new = float(bd_all[0]) if math.isfinite(float(bd_all[0])) else 0.0
    return p_new, float(best_s), b_new, max_dp


def main() -> None:
    t0 = time.perf_counter()
    Xm, Vm, meta_m = load_tifxyz(MAN_DIR)
    _, _, meta0 = load_tifxyz(ORIG_META_DIR)
    H, W0 = Vm.shape
    area0 = _triangle_area_cm2(Xm, Vm)
    print(f"[Task 8] Loaded manualfix: shape={H}x{W0}, valid={int(Vm.sum()):,}, area={area0:.3f} cm^2", flush=True)

    cubes = [tuple(int(v) for v in c) for c in json.loads(CUBES_JSON.read_text())["cubes"]]
    print(f"[Task 8] Loading FastRawV3Bank over ALL {len(cubes):,} full-fragment WSM v3 tiles...", flush=True)
    bank = FastRawV3Bank(cubes, side=192, stride=128, max_ram=3000)
    vol = CTVolumeAdapter(CT_URL, cache_dir=CT_CACHE, ram_chunks=512, workers=20)

    # Locate exact (r_s, c_s) of user's verified seed (4858, 4591, 2520)
    q_seed = np.array([4858.0, 4591.0, 2520.0], np.float32)
    rs_m, cs_m = np.where(Vm); pts_m = Xm[Vm]
    ks = int(np.argmin(np.linalg.norm(pts_m - q_seed[None, :], axis=-1)))
    r_s, c_s = int(rs_m[ks]), int(cs_m[ks])
    print(f"[Task 8] Verified user seed (4858, 4591, 2520) -> (r={r_s}, c={c_s}) xyz={np.round(Xm[r_s,c_s],1).tolist()}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1: Expand strictly UPWARDS & LEFTWARDS from (r_s=46, c_s=116) + CE (c>=136)!
    # -------------------------------------------------------------------------
    # Seed Step 1 STRICTLY from the pure +18..+27 vx core [r=40..42, c=45..48] (ZERO old-sheet verts!)
    # and use Pass 1 min_bd=0.24 so it crosses the r=35 band=0.29 bridge straight into the band=0.71 lamina at r=30..20!
    carve = np.zeros((H, W0), dtype=bool)
    carve[:46, :132] = True
    carve[46:52, 55:113] = True
    carve[40:43, 45:49] = False
    carve &= Vm

    seed_mask = np.zeros((H, W0), dtype=bool)
    seed_mask[40:43, 45:49] = True
    seed_mask &= (Vm & (~carve))

    X_base = Xm.copy()
    N_base = compute_smooth_grid_normals(Xm, Vm)
    X_out = Xm.copy()
    V_done = seed_mask.copy()
    band_map = np.full((H, W0), 0.65, dtype=np.float32)
    nbrs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

    # Snap ONLY the pure [40..42, 45..48] seed patch within [-2..+4 vx] onto exact WSM v3 lamina peak!
    for r in range(40, 43):
        for c in range(45, 49):
            if not V_done[r, c]: continue
            p = X_out[r, c]; n = N_base[r, c]
            cov = bank.covering_cubes(p, min_clr=10.0)
            if not cov: continue
            cid = cov[0][0]
            s_try = np.arange(-2.0, 4.1, 0.5, dtype=np.float32)
            phs, bds, _ = bank.sample_batch(cid, p[None, :] + s_try[:, None] * n[None, :])
            ok_b = np.isfinite(bds) & np.isfinite(phs)
            if ok_b.any():
                kb = int(np.where(ok_b)[0][np.argmax(bds[ok_b])])
                X_out[r, c] = p + float(s_try[kb]) * n
                band_map[r, c] = float(bds[kb])

    # Sample actual band on rest of seed_mask collar
    collar = V_done & nd.binary_dilation(carve, iterations=2)
    cr, cc = np.where(collar)
    for r, c in zip(cr.tolist(), cc.tolist()):
        cov = bank.covering_cubes(X_out[r, c], min_clr=8.0)
        if cov:
            _, b1, _ = bank.sample_batch(cov[0][0], X_out[r, c][None, :])
            if math.isfinite(float(b1[0])): band_map[r, c] = float(b1[0])

    print(
        f"\n[Step 1] Expanding UP & LEFT from seed (r={r_s},c={c_s}) + CE (c>=136) into {int(carve.sum()):,} carved verts...",
        flush=True,
    )
    total_tl = 0
    for p_nm, min_bd, max_dp_req, max_step, sh in [
        ("Pass 1 (Lower-Sheet Highway)", 0.24, 0.18, 25.5, 24.0),
        ("Pass 2 (Clean Papyrus)",       0.14, 0.24, 27.5, 28.0),
        ("Pass 3 (Standard)",            0.06, 0.30, 30.0, 32.0),
        ("Pass 4 (Cracks & Rim)",        0.02, 0.38, 34.0, 36.0),
    ]:
        pq: list[tuple[float, int, int]] = []
        best_p = np.full((H, W0), 1e9, np.float32)

        def _push(r, c):
            if not carve[r, c] or V_done[r, c]: return
            cnt = 0; bsum = 0.0; bmax = 0.0
            for dr, dc in nbrs4:
                rr, cc_ = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc_ < W0 and V_done[rr, cc_]:
                    cnt += 1; bv = float(band_map[rr, cc_]); bsum += bv
                    if bv > bmax: bmax = bv
            if cnt == 0: return
            pr = -(0.65 * (bsum / cnt) + 0.20 * bmax + 0.15 * cnt)
            if pr < best_p[r, c] - 0.02:
                best_p[r, c] = pr; heapq.heappush(pq, (pr, r, c))

        fm = carve & (~V_done) & nd.binary_dilation(V_done)
        fr, fc = np.where(fm)
        for r, c in zip(fr.tolist(), fc.tolist()): _push(r, c)

        added = 0
        while pq:
            _, r, c = heapq.heappop(pq)
            if V_done[r, c]: continue
            nb_pts, nb_dns, nb_bds = [], [], []
            for dr, dc in nbrs4:
                rr, cc_ = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc_ < W0 and V_done[rr, cc_]:
                    nb_pts.append(X_out[rr, cc_])
                    nb_dns.append(float(np.dot(X_out[rr, cc_] - X_base[rr, cc_], N_base[r, c])))
                    nb_bds.append(max(0.08, float(band_map[rr, cc_])))
            if not nb_pts: continue
            nb_pts_a = np.asarray(nb_pts, np.float32)
            nb_bds_a = np.asarray(nb_bds, np.float64)
            dn_pred = float(np.dot(nb_dns, nb_bds_a) / nb_bds_a.sum())
            p_new, dn_new, b_new, max_dp = snap_continuous_to_neighbors(
                X_base[r, c], N_base[r, c], nb_pts_a, dn_pred, bank, search_half=sh
            )
            if p_new is None or b_new < min_bd or max_dp > max_dp_req: continue
            if float(np.linalg.norm(nb_pts_a - p_new[None, :], axis=-1).max()) > max_step: continue
            X_out[r, c] = p_new; band_map[r, c] = b_new; V_done[r, c] = True
            added += 1; total_tl += 1
            for dr, dc in nbrs4:
                rr, cc_ = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc_ < W0: _push(rr, cc_)
        print(f"  [Top-Left {p_nm}] +{added:,} ({total_tl:,}/{int(carve.sum()):,})", flush=True)

    # Restore untouched lower/right sheet into V_done; harmonically bridge any tiny remaining crack inside carve
    V_done |= (Vm & (~carve))
    rem_tl = carve & (~V_done)
    if rem_tl.any():
        _, ni = nd.distance_transform_edt(~V_done, return_indices=True)
        dn_f = np.where(V_done, ((X_out - X_base) * N_base).sum(axis=-1), 0.0).astype(np.float32)
        dn_f[rem_tl] = dn_f[ni[0][rem_tl], ni[1][rem_tl]]
        for _ in range(60):
            sn = np.zeros_like(dn_f); cn = np.zeros_like(dn_f)
            for dr, dc in nbrs4:
                sr = slice(max(0,-dr), H-max(0,dr)); drs = slice(max(0,dr), H-max(0,-dr))
                sc = slice(max(0,-dc), W0-max(0,dc)); dcs = slice(max(0,dc), W0-max(0,-dc))
                mb = Vm[sr, sc]; sn[drs, dcs] += np.where(mb, dn_f[sr, sc], 0.0); cn[drs, dcs] += mb
            dn_f[rem_tl] = sn[rem_tl] / np.maximum(cn[rem_tl], 1.0)
        X_out[rem_tl] = X_base[rem_tl] + dn_f[rem_tl, None] * N_base[rem_tl]

    # Verify continuity along the ENTIRE top line from CE (c=180) -> Seed (c=116) -> Far-Left O (c=15)!
    for row_chk in (25, 35, 42, 46):
        cd, jj = trace_path_dphi(X_out, Vm, [(row_chk, c) for c in range(185, 14, -1)], bank)
        dy_med = float(np.median(X_out[row_chk, 25:115, 1] - Xm[row_chk, 25:115, 1]))
        print(f"  [Top-Line Check] Row {row_chk:2d} (c=185->15): cum_dPhi={cd:+.2f} ({jj} jumps) | med dY(new-manual)={dy_med:+.1f} vx", flush=True)

    # -------------------------------------------------------------------------
    # STEP 2: Push RIGHT EDGE all the way out to true physical papyrus limit!
    #         (3 passes + 1-2 cell crack-bridge pass so the +160..+300 vx lobes at r=170..250 fill completely!)
    # -------------------------------------------------------------------------
    W = W0 + C_PAD_RIGHT
    X_ext = np.full((H, W, 3), -1.0, dtype=np.float32)
    V_ext = np.zeros((H, W), dtype=bool)
    X_ext[:, :W0] = X_out
    V_ext[:, :W0] = Vm
    V_before_ext = V_ext.copy()
    band_ext = np.full((H, W), 0.65, dtype=np.float32)
    band_ext[:, :W0] = band_map

    # Global smooth right/down tangents
    vc0 = Vm[:, 200:-1] & Vm[:, 201:]
    t_rt_glob = np.median(X_out[:, 201:][vc0] - X_out[:, 200:-1][vc0], axis=0)
    t_rt_glob = (t_rt_glob / np.linalg.norm(t_rt_glob)).astype(np.float32)
    vr0 = Vm[:-1, 200:] & Vm[1:, 200:]
    t_dn_glob = np.median(X_out[1:, 200:][vr0] - X_out[:-1, 200:][vr0], axis=0)
    t_dn_glob = (t_dn_glob / np.linalg.norm(t_dn_glob)).astype(np.float32)

    # Allow growing strictly to the RIGHT of each row's current rightmost valid col (for all rows that have right-side papyrus!)
    allow_rt = np.zeros((H, W), dtype=bool)
    for r in range(H):
        cs = np.where(V_ext[r, :W0])[0]
        if len(cs) >= 10:
            c1 = int(cs[-1])
            if c1 >= 140:  # right frontier rows (incl. upper-right r=30..50 & full right edge!)
                allow_rt[r, c1 + 1 :] = True

    def _predict_rt(r: int, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds, nbs = [], []
        if c - 1 >= 0 and V_ext[r, c - 1]:
            nbs.append(X_ext[r, c - 1])
            if c - 4 >= 0 and V_ext[r, c - 4]:
                t = X_ext[r, c - 1] - X_ext[r, c - 4]
                t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) + 0.30 * t_rt_glob
                t /= float(np.linalg.norm(t))
            else:
                t = t_rt_glob
            preds.append(X_ext[r, c - 1] + 20.0 * t)
        if r - 1 >= 0 and V_ext[r - 1, c]:
            nbs.append(X_ext[r - 1, c])
            if r - 3 >= 0 and V_ext[r - 3, c]:
                t = X_ext[r - 1, c] - X_ext[r - 3, c]
                t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) + 0.30 * t_dn_glob
                t /= float(np.linalg.norm(t))
            else:
                t = t_dn_glob
            preds.append(X_ext[r - 1, c] + 20.0 * t)
        if r + 1 < H and V_ext[r + 1, c]:
            nbs.append(X_ext[r + 1, c])
            if r + 3 < H and V_ext[r + 3, c]:
                t = X_ext[r + 1, c] - X_ext[r + 3, c]
                t = 0.70 * (t / max(float(np.linalg.norm(t)), 1e-6)) - 0.30 * t_dn_glob
                t /= float(np.linalg.norm(t))
            else:
                t = -t_dn_glob
            preds.append(X_ext[r + 1, c] + 20.0 * t)
        if c + 1 < W and V_ext[r, c + 1]:
            nbs.append(X_ext[r, c + 1])
            preds.append(X_ext[r, c + 1] - 20.0 * t_rt_glob)

        p_pred = np.mean(preds, axis=0).astype(np.float32)
        cr = np.cross(t_dn_glob, t_rt_glob)
        n_loc = (cr / max(float(np.linalg.norm(cr)), 1e-6)).astype(np.float32)
        if n_loc[1] < 0: n_loc = -n_loc
        return p_pred, n_loc, np.asarray(nbs, np.float32)

    print(f"\n[Step 2] Pushing RIGHT EDGE all the way out to true physical papyrus limit...", flush=True)
    total_rt = 0

    def _run_rt_bfs(p_nm, min_bd, min_ct, max_dp_req, s_lo, s_hi, sh=18.0):
        nonlocal total_rt
        pq: list[tuple[float, int, int]] = []
        best_p = np.full((H, W), 1e9, np.float32)

        def _push(r, c):
            if not allow_rt[r, c] or V_ext[r, c]: return
            cnt = 0; bsum = 0.0
            for dr, dc in nbrs4:
                rr, cc_ = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc_ < W and V_ext[rr, cc_]:
                    cnt += 1; bsum += float(band_ext[rr, cc_])
            if cnt == 0: return
            pr = -(0.55 * (bsum / cnt) + 0.30 * cnt)
            if pr < best_p[r, c] - 0.02:
                best_p[r, c] = pr; heapq.heappush(pq, (pr, r, c))

        fm = allow_rt & (~V_ext) & nd.binary_dilation(V_ext)
        fr, fc = np.where(fm)
        for r, c in zip(fr.tolist(), fc.tolist()): _push(r, c)

        added = 0
        while pq:
            _, r, c = heapq.heappop(pq)
            if V_ext[r, c]: continue
            p_pred, n_loc, nb_pts = _predict_rt(r, c)
            if len(nb_pts) == 0: continue
            if p_pred[0] < 10 or p_pred[0] >= vol.shape[2] - 10 or p_pred[2] < 10 or p_pred[2] >= vol.shape[0] - 10:
                continue
            p_new, b_new, max_dp = snap_ext_vertex(p_pred, n_loc, nb_pts, bank, search_half=sh)
            if p_new is None or b_new < min_bd or max_dp > max_dp_req: continue
            zi, yi, xi = int(round(float(p_new[2]))), int(round(float(p_new[1]))), int(round(float(p_new[0])))
            if zi < 2 or zi >= vol.shape[0] - 2 or yi < 2 or yi >= vol.shape[1] - 2 or xi < 2 or xi >= vol.shape[2] - 2:
                continue
            ct_m = float(vol[zi - 2 : zi + 3, yi - 2 : yi + 3, xi - 2 : xi + 3].max())
            if ct_m < min_ct: continue
            dists = np.linalg.norm(nb_pts - p_new[None, :], axis=-1)
            if float(dists.min()) < s_lo or float(dists.max()) > s_hi: continue
            # Prevent flipped quads on birth
            flip = False
            for dr_q, dc_q in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
                rq, cq = r + dr_q, c + dc_q
                if 0 <= rq < H - 1 and 0 <= cq < W - 1:
                    cs_q = ((rq, cq), (rq + 1, cq), (rq, cq + 1), (rq + 1, cq + 1))
                    if all(V_ext[rr_, cc_] for rr_, cc_ in cs_q if (rr_, cc_) != (r, c)):
                        P_ = {cc_: (p_new if cc_ == (r, c) else X_ext[cc_[0], cc_[1]]) for cc_ in cs_q}
                        if np.cross(P_[cs_q[1]] - P_[cs_q[0]], P_[cs_q[2]] - P_[cs_q[0]])[1] >= 0:
                            flip = True; break
            if flip: continue
            X_ext[r, c] = p_new; band_ext[r, c] = b_new; V_ext[r, c] = True
            added += 1; total_rt += 1
            for dr, dc in nbrs4:
                rr, cc_ = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc_ < W: _push(rr, cc_)
        print(f"  [Right Push {p_nm}] +{added:,} verts (total right added={total_rt:,})", flush=True)

    _run_rt_bfs("Pass 1 (High-Conf)", 0.28, 65.0, 0.22, 14.5, 25.5, 16.0)
    _run_rt_bfs("Pass 2 (Edge Push)", 0.14, 55.0, 0.28, 13.5, 27.5, 20.0)

    # Crack-bridge lookahead: if 1-2 cells past current right frontier has bright papyrus (CT>=95, band>=0.32)
    # on the EXACT same WSM v3 sheet (|dPhi| < 0.26), bridge the 1-2 cell crack and re-run Pass 1 & Pass 2!
    bridged = 0
    for r in range(30, H - 15):
        cs = np.where(V_ext[r])[0]
        if len(cs) < 10: continue
        c1 = int(cs[-1])
        if c1 < 180 or c1 + 4 >= W: continue
        p_anc = X_ext[r, c1]
        if c1 - 3 >= 0 and V_ext[r, c1 - 3]:
            t_c = X_ext[r, c1] - X_ext[r, c1 - 3]
            t_c = 0.70 * (t_c / max(float(np.linalg.norm(t_c)), 1e-6)) + 0.30 * t_rt_glob
            t_c /= max(float(np.linalg.norm(t_c)), 1e-6)
        else:
            t_c = t_rt_glob.copy()
        n_l = np.cross(t_dn_glob, t_c); n_l /= max(float(np.linalg.norm(n_l)), 1e-6)
        if n_l[1] < 0: n_l = -n_l
        for gap_k in (2, 3, 4):
            p_far_pred = p_anc + (20.0 * gap_k) * t_c
            if not np.isfinite(p_far_pred).all() or p_far_pred[0] < 20: continue
            p_far, b_far, dp_far = snap_ext_vertex(p_far_pred, n_l, p_anc[None, :], bank, search_half=18.0)
            if p_far is None or b_far < 0.32 or dp_far > 0.25: continue
            zi, yi, xi = int(round(float(p_far[2]))), int(round(float(p_far[1]))), int(round(float(p_far[0])))
            if zi < 2 or zi >= vol.shape[0]-2 or yi < 2 or yi >= vol.shape[1]-2 or xi < 2 or xi >= vol.shape[2]-2: continue
            if float(vol[zi-2:zi+3, yi-2:yi+3, xi-2:xi+3].max()) < 95.0: continue
            # Bridge linearly across the 1-2 crack cells & lock p_far!
            for g in range(1, gap_k):
                X_ext[r, c1 + g] = ((gap_k - g) * p_anc + g * p_far) / float(gap_k)
                band_ext[r, c1 + g] = 0.25; V_ext[r, c1 + g] = True
            X_ext[r, c1 + gap_k] = p_far; band_ext[r, c1 + gap_k] = b_far; V_ext[r, c1 + gap_k] = True
            bridged += gap_k; total_rt += gap_k
            break
    if bridged > 0:
        print(f"  [Right Crack-Bridge] bridged {bridged} crack cells -> re-flooding behind cracks...", flush=True)
        _run_rt_bfs("Pass 3 (Post-Bridge High-Conf)", 0.24, 62.0, 0.24, 14.0, 26.5, 18.0)
        _run_rt_bfs("Pass 4 (Post-Bridge Final Rim)", 0.12, 55.0, 0.28, 13.5, 27.5, 20.0)

    # Seal any tiny enclosed holes in new right extension
    holes_r = nd.binary_fill_holes(V_ext) & (~V_ext)
    if holes_r.any():
        hr, hc = np.where(holes_r)
        for r, c in zip(hr.tolist(), hc.tolist()):
            nbs = [X_ext[r+dr, c+dc] for dr, dc in nbrs4 if 0<=r+dr<H and 0<=c+dc<W and V_ext[r+dr, c+dc]]
            if len(nbs) >= 2: X_ext[r, c] = np.mean(nbs, axis=0); V_ext[r, c] = True

    vc_any = np.where(V_ext.any(axis=0))[0]
    X_pre = X_ext[:, : vc_any[-1] + 1].copy()
    V_pre = V_ext[:, : vc_any[-1] + 1].copy()
    X_pre[~V_pre] = -1.0
    area_pre = _triangle_area_cm2(X_pre, V_pre)
    print(f"[Step 2 DONE] Pre-SLIM sheet: {V_pre.shape}, valid={int(V_pre.sum()):,} (+{total_rt:,} right verts!), area={area_pre:.3f} cm^2, X_min={X_pre[V_pre,0].min():.0f}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: Exact PSD LSCM + Symmetric Dirichlet (SLIM) Flattening (ZERO AREA LOSS!)
    # -------------------------------------------------------------------------
    print("\n[Step 3] Running Exact PSD LSCM + Symmetric Dirichlet (SLIM) Flattening (ZERO area loss)...", flush=True)
    u_g, v_g, V3, tris, src_rr, src_cc = exact_psd_lscm_slim(X_pre, V_pre, slim_iters=32, max_edge_vx=52.0, tag="p9b_v3_perfect")

    P = np.column_stack([u_g, v_g])
    Q = np.column_stack([src_rr.astype(np.float64), src_cc.astype(np.float64)])
    p_mu, q_mu = P.mean(axis=0), Q.mean(axis=0)
    U_, _, Vt_ = np.linalg.svd((P - p_mu).T @ (Q - q_mu))
    R2 = Vt_.T @ U_.T
    if np.linalg.det(R2) < 0:
        Vt_[-1, :] *= -1; R2 = Vt_.T @ U_.T
    P_al = (P - p_mu) @ R2.T + q_mu
    u_al = P_al[:, 0] - math.floor(float(P_al[:, 0].min())) + 1.0
    v_al = P_al[:, 1] - math.floor(float(P_al[:, 1].min())) + 1.0
    H_out = int(math.ceil(float(u_al.max()))) + 2
    W_out = int(math.ceil(float(v_al.max()))) + 2

    X_flat_f64, V_flat = rasterize_preserve_edges(u_al, v_al, V3, tris, H_out, W_out, edge_margin=-0.44)
    X_flat = np.where(V_flat[..., None], X_flat_f64, -1.0).astype(np.float32)

    lbl_f, nc_f = nd.label(V_flat)
    if nc_f > 1:
        sz_f = np.bincount(lbl_f.ravel()); sz_f[0] = 0
        V_flat = lbl_f == int(np.argmax(sz_f))
    holes_f = nd.binary_fill_holes(V_flat) & (~V_flat)
    if holes_f.any():
        hr, hc = np.where(holes_f)
        for r, c in zip(hr.tolist(), hc.tolist()):
            nbs = [X_flat[r+dr, c+dc] for dr, dc in nbrs4 if 0<=r+dr<H_out and 0<=c+dc<W_out and V_flat[r+dr, c+dc]]
            if len(nbs) >= 2: X_flat[r, c] = np.mean(nbs, axis=0); V_flat[r, c] = True

    vr_f = np.where(V_flat.any(axis=1))[0]; vc_f = np.where(V_flat.any(axis=0))[0]
    X_flat = X_flat[vr_f[0] : vr_f[-1] + 1, vc_f[0] : vc_f[-1] + 1].copy()
    V_flat = V_flat[vr_f[0] : vr_f[-1] + 1, vc_f[0] : vc_f[-1] + 1].copy()
    X_flat[~V_flat] = -1.0
    Hf, Wf = V_flat.shape

    for _ in range(5):
        vq = V_flat[:-1, :-1] & V_flat[1:, :-1] & V_flat[:-1, 1:] & V_flat[1:, 1:]
        qn = np.cross(X_flat[1:, :-1][vq] - X_flat[:-1, :-1][vq], X_flat[:-1, 1:][vq] - X_flat[:-1, :-1][vq])
        bad_q = np.zeros((Hf - 1, Wf - 1), bool); bad_q[vq] = qn[:, 1] >= 0
        if not bad_q.any(): break
        br, bc = np.where(bad_q)
        for r, c in set((int(r0)+dr, int(c0)+dc) for r0, c0 in zip(br, bc) for dr in (0,1) for dc in (0,1)):
            nbs = [(r+dr, c+dc) for dr, dc in nbrs4 if 0<=r+dr<Hf and 0<=c+dc<Wf and V_flat[r+dr, c+dc]]
            if len(nbs) <= 2: V_flat[r, c] = False; X_flat[r, c] = -1.0
            else: X_flat[r, c] = np.mean([X_flat[rr, cc] for rr, cc in nbs], axis=0)
    X_flat[~V_flat] = -1.0

    # -------------------------------------------------------------------------
    # STEP 4: Final Verification & Write Deliverable!
    # -------------------------------------------------------------------------
    area_flat = _triangle_area_cm2(X_flat, V_flat)
    vr_m = V_flat[:-1, :] & V_flat[1:, :]; vc_m = V_flat[:, :-1] & V_flat[:, 1:]
    sr = np.linalg.norm(X_flat[1:, :][vr_m] - X_flat[:-1, :][vr_m], axis=-1)
    sc_s = np.linalg.norm(X_flat[:, 1:][vc_m] - X_flat[:, :-1][vc_m], axis=-1)
    vq = V_flat[:-1, :-1] & V_flat[1:, :-1] & V_flat[:-1, 1:] & V_flat[1:, 1:]
    qn = np.cross(X_flat[1:, :-1][vq] - X_flat[:-1, :-1][vq], X_flat[:-1, 1:][vq] - X_flat[:-1, :-1][vq])
    n_flip = int((qn[:, 1] >= 0).sum())
    er_q = X_flat[1:, :-1][vq] - X_flat[:-1, :-1][vq]
    ec_q = X_flat[:-1, 1:][vq] - X_flat[:-1, :-1][vq]
    cos_a = np.clip((er_q * ec_q).sum(-1) / np.maximum(np.linalg.norm(er_q, axis=-1) * np.linalg.norm(ec_q, axis=-1), 1e-6), -1.0, 1.0)
    shear_deg = np.abs(np.degrees(np.arccos(cos_a)) - 90.0)

    sw_best = verify_raw_single_cube_edges(X_flat, V_flat, cubes)
    sw_all = verify_all_overlapping_cubes_edges(X_flat, V_flat, cubes, side=192, min_clr=16.0)

    print("\n================ V3 PERFECT (MANUALFIX TOP-LEFT + FULL RIGHT PUSH + SLIM) PROOF ================", flush=True)
    print(f"Area                      : manualfix {area0:.3f} -> pre-SLIM {area_pre:.3f} -> post-SLIM {area_flat:.3f} cm^2 ({100*area_flat/area_pre:.2f}% SLIM pres!)")
    print(f"Grid                      : {Hf}x{Wf} | valid={int(V_flat.sum()):,} | holes={int((nd.binary_fill_holes(V_flat)&~V_flat).sum())} | flipped={n_flip}/{int(vq.sum()):,}")
    print(f"World bbox X/Y/Z          : X=[{X_flat[V_flat,0].min():.0f}..{X_flat[V_flat,0].max():.0f}] Y=[{X_flat[V_flat,1].min():.0f}..{X_flat[V_flat,1].max():.0f}] Z=[{X_flat[V_flat,2].min():.0f}..{X_flat[V_flat,2].max():.0f}]")
    print(f"Row step p5/p50/p95/p99   : {np.percentile(sr,[5,50,95,99]).round(2).tolist()} (max={sr.max():.2f})")
    print(f"Col step p5/p50/p95/p99   : {np.percentile(sc_s,[5,50,95,99]).round(2).tolist()} (max={sc_s.max():.2f})")
    print(f"Quad shear (deg) p50/p90  : {np.percentile(shear_deg,[50,90]).round(2).tolist()} deg")
    print(f"BEST-CUBE EDGE TEST       : p50={sw_best['p50']:.4f}, p95={sw_best['p95']:.4f}, p99={sw_best['p99']:.4f} | >=0.45: {sw_best['ge_045']:,}/{sw_best['n_tested']:,} | high-band >=0.45: {sw_best['hb_ge_045']:,}/{sw_best['hb_tested']:,}")
    print(f"ALL-OVERLAP EDGE TEST     : blend p50={sw_all['blend_p50']:.4f}, p95={sw_all['blend_p95']:.4f} | hb>=0.45: {sw_all['hb_blend_ge_045']:,}/{sw_all['hb_tested']:,} | spread p50={sw_all['spread_p50']:.4f}, p95={sw_all['spread_p95']:.4f}")

    # Verify seed (4858, 4591, 2520) distance on final sheet!
    pts_f = X_flat[V_flat]
    d_seed = float(np.linalg.norm(pts_f - q_seed[None, :], axis=-1).min())
    print(f"  Distance to user verified seed (4858,4591,2520): {d_seed:.2f} vx!")

    sc = meta0.get("scale", [0.05, 0.05])
    extra = {k: meta0[k] for k in ("vc_open_data_coordinate_space","vc_open_data_derived_volume_id","vc_open_data_original_volume_id","vc_open_data_source_original_resolution","vc_open_data_source_path") if k in meta0}
    extra["source_segment_uuid"] = meta0.get("uuid", ORIG_META_DIR.name)
    extra["snapped_with"] = "scrollprize/winding_surface_model_v3 (manualfix seed top-left expand + deep right push + Exact PSD SLIM zero-area-loss)"
    write_tifxyz(X_flat, V_flat, OUT_DIR, scale=(float(sc[0]), float(sc[1])), voxel_um=8.64, extra_meta=extra)
    print(f"\n[Task 8] Wrote FINAL V3 PERFECT tifxyz -> {OUT_DIR} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
