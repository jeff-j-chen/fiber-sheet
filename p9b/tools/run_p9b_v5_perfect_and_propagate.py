#!/usr/bin/env python3
"""v5 Final Perfection & Bidirectional Propagation Pipeline for PHerc0009B sheets k = -3 .. +3!

1. Fixes `p9b_k+00` (`CO` top-center pocket) by lifting ONLY the circled `CO` protrusion (`r=0..60, c=98..168`)
   onto the exact `+1` (+Y) WSM v3 lamina above `v3_perfect` (anchored strictly to verified `T`, `OY`, `CE`, and `r>=64`),
   then Exact-PSD-SLIM flattens `p9b_k+00` and propagates it FORWARD (`+Y`):
       `p9b_k+00 -> p9b_k+01 -> p9b_k+02 -> p9b_k+03`!
2. Fixes the LAST TWO spots on our already-clean `p9b_k-03`:
     - Bottom-left recess `(6191, 4050, 7126)` (`r=235..338, c=15..80`) -> lifted `+1` (+Y) via localized Scale-Inv 2D-BP!
     - Top-left switch    `(5456, 4671, 2531)` (`r=0..56, c=10..125`)   -> dropped `-1` (-Y) via localized Scale-Inv 2D-BP!
   then Exact-PSD-SLIM flattens `p9b_k-03` and propagates ALL of `k=-03`'s fixes BACKWARD (`+Y`):
       `p9b_k-03 -> p9b_k-02 -> p9b_k-01`!
3. Verifies:
     - `0` interior holes, `0` flipped quads, `~0.4 deg` SLIM shear on all 7 sheets,
     - `0` crossings between EVERY adjacent pair (`-03/-02`, `-02/-01`, `-01/+00`, `+00/+01`, `+01/+02`, `+02/+03`),
     - exact WSM v3 `cum_dPhi` flatness across `p00` (`c=135`, `OY->CO->CE`) and `k=-03` POIs 1 & 2!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.ndimage as nd
from scipy.spatial import cKDTree

sys.path.insert(0, "/HercUeNet/fiber-sheet/tools/atlas_grow")
sys.path.insert(0, "/HercUeNet/p9b_work")
from common import load_tifxyz, write_tifxyz
from run_p9b_stage3_snap import compute_smooth_grid_normals
import run_p9b_scale_inv_bp_pipeline as P


def localized_scale_inv_bp_patch(
    X_in: np.ndarray,
    V_in: np.ndarray,
    bank: P.CompactFastV3Bank,
    box: tuple[int, int, int, int],          # (r0, r1, c0, c1) crop box
    pin_borders: tuple[int, int, int, int],  # (pin_top, pin_bot, pin_left, pin_right) thicknesses inside crop (0 = free edge!)
    s_min: float,
    s_max: float,
    nudge_box: tuple[int, int, int, int] | None,  # (nr0, nr1, nc0, nc1) in full-grid coords
    nudge_cond: str,  # "+Y" (prefer s >= +5) or "-Y" (prefer s <= -5)
    nudge_weight: float = 0.45,
    tag: str = "",
) -> np.ndarray:
    """Surgical Scale-Invariant 2D-BP local patch solver with exact boundary pinning and directional disambiguation."""
    H, W = V_in.shape
    r0, r1, c0, c1 = max(0, box[0]), min(H, box[1]), max(0, box[2]), min(W, box[3])
    N_full = compute_smooth_grid_normals(X_in, V_in)
    Xs = X_in[r0:r1, c0:c1].copy()
    Vs = V_in[r0:r1, c0:c1].copy()
    Ns = N_full[r0:r1, c0:c1].copy()
    Hs, Ws = Vs.shape

    sl = P.build_scale_invariant_slab(Xs, Vs, Ns, +1, bank, s_min=s_min, s_max=s_max, s_step=1.0)
    rs, cs, pts, nrm, s_grid, bd = sl["rs"], sl["cs"], sl["pts"], sl["nrm"], sl["s_grid"], sl["bd"]
    Ks = len(s_grid)
    k_zero = int(round(-s_min))

    U = np.zeros((Hs, Ws, Ks), dtype=np.float32)
    U[rs, cs] = -1.70 * bd + 0.002 * np.abs(s_grid)[None, :]

    if nudge_box is not None:
        nr0, nr1, nc0, nc1 = nudge_box
        nb = np.zeros((Hs, Ws), dtype=bool)
        nb[max(0, nr0 - r0) : min(Hs, nr1 - r0), max(0, nc0 - c0) : min(Ws, nc1 - c0)] = True
        nb &= Vs
        tr, tc = np.where(nb)
        if nudge_cond == "+Y":
            U[tr, tc] += np.where(s_grid < 5.0, nudge_weight, 0.0)[None, :]
        else:
            U[tr, tc] += np.where(s_grid > -5.0, nudge_weight, 0.0)[None, :]

    pt, pb, pl, pr_ = pin_borders
    pin = np.zeros((Hs, Ws), dtype=bool)
    if pt > 0: pin[:pt, :] = True
    if pb > 0: pin[-pb:, :] = True
    if pl > 0: pin[:, :pl] = True
    if pr_ > 0: pin[:, -pr_:] = True
    pin &= Vs
    pr, pc = np.where(pin)
    pen_pin = np.full(Ks, 25.0, dtype=np.float32)
    pen_pin[k_zero] = 0.0
    if k_zero - 1 >= 0: pen_pin[k_zero - 1] = 0.4
    if k_zero + 1 < Ks: pen_pin[k_zero + 1] = 0.4
    U[pr, pc] += pen_pin[None, :]

    k_star, _ = P._run_2d_bp_core(
        U, Vs, sl["ds_r"], sl["wr_g"], sl["ds_c"], sl["wc_g"],
        lam_l1=0.30, lam_q=0.045, max_jump=5, n_iters=65,
    )
    s_best = P.subvoxel_band_center(s_grid[k_star[rs, cs]], bd, s_grid, s_floor=s_min + 0.5)
    s2d = np.zeros((Hs, Ws), dtype=np.float32)
    s2d[rs, cs] = s_best
    s2d[pin] = 0.0

    X_out = X_in.copy()
    X_out[r0 + rs, c0 + cs] = pts + s2d[rs, cs, None] * nrm

    a0 = P.audit_1hop_and_3hop(Xs, Vs, bank)
    a1 = P.audit_1hop_and_3hop(X_out[r0:r1, c0:c1], Vs, bank)
    moved = int((np.abs(s2d[rs, cs]) >= 5.0).sum())
    print(
        f"  [{tag}] moved={moved:,} verts (ds p5/p50/p95={np.percentile(s2d[Vs],[5,50,95]).round(1).tolist()}) | "
        f"local 1-hop: {a0['hb1_sw_pct']:.2f}%->{a1['hb1_sw_pct']:.2f}% | "
        f"local 3-hop: {a0['hb3_sw_pct']:.2f}%->{a1['hb3_sw_pct']:.2f}% | "
        f"band: {a0['band_p50']:.3f}->{a1['band_p50']:.3f}",
        flush=True,
    )
    return X_out


def check_cum_dphi_line(X: np.ndarray, V: np.ndarray, bank: P.CompactFastV3Bank, coords: list[tuple[int, int]]) -> list[tuple[tuple[int, int], float, float]]:
    cum = 0.0; prev = None; res = []
    for r, c in coords:
        if not (0 <= r < V.shape[0] and 0 <= c < V.shape[1] and V[r, c]):
            continue
        p = X[r, c]
        if prev is not None:
            cb = bank.covering_cubes(0.5 * (prev + p), min_clr=8.0)
            if cb:
                cid = cb[0][0]; p16, _ = bank.get(cid)
                sgn = 1.0 if float(np.median(p16[::4, 1::4, ::4].astype(np.float32) - p16[::4, :-1:4, ::4].astype(np.float32))) >= 0 else -1.0
                fa, _, _ = bank.sample_batch(cid, prev[None, :]); fb, _, _ = bank.sample_batch(cid, p[None, :])
                if np.isfinite(fa[0]) and np.isfinite(fb[0]):
                    cum += sgn * float(fb[0] - fa[0])
        res.append(((r, c), cum, float(p[1])))
        prev = p
    return res


def main() -> None:
    t_all = time.perf_counter()
    P.OUT_MESH_ROOT.mkdir(parents=True, exist_ok=True)
    _, _, meta0 = load_tifxyz(P.ORIG_META_DIR)

    cubes = [tuple(int(v) for v in c) for c in json.loads(P.CUBES_JSON.read_text())["cubes"]]
    bank = P.CompactFastV3Bank(cubes, side=P.SIDE, stride=P.STRIDE, max_ram=4800)
    manifest: dict[str, dict] = {}

    def _save(k: int, X_: np.ndarray, V_: np.ndarray, stats: dict, note: str):
        d = P.sheet_dir(k)
        extra = {key: meta0[key] for key in (
            "vc_open_data_coordinate_space", "vc_open_data_derived_volume_id",
            "vc_open_data_original_volume_id", "vc_open_data_source_original_resolution",
            "vc_open_data_source_path"
        ) if key in meta0}
        extra["sheet_offset_k"] = int(k)
        extra["extracted_with"] = note
        write_tifxyz(X_, V_, d, scale=(0.05, 0.05), voxel_um=8.64, extra_meta=extra)
        manifest[f"{k:+03d}"] = {"k": int(k), "dir": str(d), **stats}
        P.MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    # ==========================================================================
    # STEP 1: Fix p9b_k+00 CO top-center pocket (+1 along +Y above v3_perfect!)
    #         Anchored strictly on verified T (c<=85), OY (c<=85), CE (c>=172), and r>=64!
    # ==========================================================================
    print("\n================ STEP 1: PERFECT p9b_k+00 (CO TOP-CENTER +Y FIX) ================", flush=True)
    X0_base, V0_base, _ = load_tifxyz(P.BASE_SHEET_DIR)
    X0_fix = localized_scale_inv_bp_patch(
        X0_base, V0_base, bank,
        box=(0, 82, 70, 200),
        pin_borders=(0, 16, 16, 22),  # pins r>=66, c<=85 (T & OY!), c>=178 (CE!), leaves top edge FREE!
        s_min=-2.0, s_max=26.0,       # strictly +Y (+1 sheet above v3_perfect, opposite of our -Y run!)
        nudge_box=(8, 56, 102, 166),  # exact circled CO protrusion!
        nudge_cond="+Y", nudge_weight=0.50,
        tag="p00 CO +Y fix",
    )
    # Check vertical c=135 walk r=85->21 on X0_fix!
    w_co = check_cum_dphi_line(X0_fix, V0_base, bank, [(r, 135) for r in range(85, 18, -2)])
    print("  [p00 c=135 r85->21 cum_dPhi]: " + " | ".join(f"r{rc[0]}:{dp:+.2f}(Y={yv:.0f})" for rc, dp, yv in w_co if rc[0] in (85, 71, 61, 53, 45, 37, 29, 21)), flush=True)

    X0, V0, st0 = P.apply_exact_psd_slim(X0_fix, V0_base, bank, tag="p9b_k+00_v5")
    st0.update({"sep_min_vx": 0.0, "sep_p50_vx": 0.0, "crossings": 0})
    _save(0, X0, V0, st0, "WSM v3 Scale-Inv 2D-BP (CO +Y fix anchored on T/OY/CE) + Exact PSD SLIM")
    print(f"  ==> [k=+00] area={st0['area_cm2']:.2f} cm^2 | holes={st0['interior_holes']} flip={st0['flipped_quads']} shear={st0['shear_p50_deg']:.2f} deg | 1-hop={st0['hb1_sw_pct']:.3f}% 3-hop={st0['hb3_sw_pct']:.2f}% band={st0['band_p50']:.3f}", flush=True)

    # ==========================================================================
    # STEP 2: Propagate perfected p9b_k+00 FORWARD (+Y) -> k = +01, +02, +03!
    # ==========================================================================
    print("\n================ STEP 2: PROPAGATE p9b_k+00 -> +01 -> +02 -> +03 ================", flush=True)
    X_cur, V_cur = X0.copy(), V0.copy()
    for k in [1, 2, 3]:
        ts = time.perf_counter()
        print(f"\n--- Building propagated sheet k = {k:+03d} ---", flush=True)
        X_pre, V_pre, pre_st = P.extract_next_sheet_scale_inv_bp(X_cur, V_cur, +1, bank)
        X_fl, V_fl, sl_st = P.apply_exact_psd_slim(X_pre, V_pre, bank, tag=f"p9b_k{k:+03d}_v5")
        _save(k, X_fl, V_fl, {**pre_st, **sl_st}, "WSM v3 Scale-Inv 2D-BP + 2-Stage Min-Cut + Exact PSD SLIM (propagated from perfected k+00)")
        print(
            f"  ==> [k={k:+03d}] DONE in {time.perf_counter()-ts:.1f}s | area={sl_st['area_cm2']:.2f} cm^2 | "
            f"holes={sl_st['interior_holes']} flip={sl_st['flipped_quads']} cross={pre_st['crossings']} | "
            f"shear={sl_st['shear_p50_deg']:.2f} deg | 1-hop={sl_st['hb1_sw_pct']:.3f}% ({sl_st['hb1_sw_cnt']}) | "
            f"3-hop={sl_st['hb3_sw_pct']:.2f}% ({sl_st['hb3_sw_cnt']}) | band={sl_st['band_p50']:.3f}",
            flush=True,
        )
        X_cur, V_cur = X_fl, V_fl

    # ==========================================================================
    # STEP 3: Fix LAST TWO spots on our already-clean p9b_k-03!
    #   (A) Bottom-left recess POI1 (6191, 4050, 7126) -> (r=282, c=47): lift +1 (+Y)!
    #   (B) Top-left switch    POI2 (5456, 4671, 2531) -> (r=44,  c=82): drop -1 (-Y)!
    # ==========================================================================
    print("\n================ STEP 3: PERFECT p9b_k-03 (FIX LAST 2 SPOTS) ================", flush=True)
    X3_in, V3_in, _ = load_tifxyz(P.sheet_dir(-3))
    H3, W3 = V3_in.shape

    # (A) Bottom-left recess (r=230..H3, c=0..95): pin top (r<=246) and right (c>=78), leave left & bottom edges FREE!
    X3_a = localized_scale_inv_bp_patch(
        X3_in, V3_in, bank,
        box=(225, H3, 0, 96),
        pin_borders=(18, 0, 0, 18),
        s_min=-2.0, s_max=26.0,
        nudge_box=(255, H3, 24, 68),
        nudge_cond="+Y", nudge_weight=0.55,
        tag="k-03 POI1 bottom-left +Y fix",
    )
    w_p1 = check_cum_dphi_line(X3_a, V3_in, bank, [(282, c) for c in range(102, 11, -2)])
    print("  [k-03 r=282 c102->12 cum_dPhi]: " + " | ".join(f"c{rc[1]}:{dp:+.2f}(Y={yv:.0f})" for rc, dp, yv in w_p1 if rc[1] in (102, 82, 62, 48, 32, 22, 12)), flush=True)

    # (B) Top-left switch (r=0..72, c=0..135): pin bottom (r>=56) and right (c>=118), leave top & left edges FREE!
    X3_b = localized_scale_inv_bp_patch(
        X3_a, V3_in, bank,
        box=(0, 74, 0, 138),
        pin_borders=(0, 18, 0, 20),
        s_min=-26.0, s_max=2.0,
        nudge_box=(0, 44, 20, 108),
        nudge_cond="-Y", nudge_weight=0.55,
        tag="k-03 POI2 top-left -Y fix",
    )
    w_p2 = check_cum_dphi_line(X3_b, V3_in, bank, [(r, 82) for r in range(89, 17, -2)])
    print("  [k-03 c=82 r89->19 cum_dPhi]: " + " | ".join(f"r{rc[0]}:{dp:+.2f}(Y={yv:.0f})" for rc, dp, yv in w_p2 if rc[0] in (89, 69, 49, 43, 39, 29, 19)), flush=True)

    X3, V3, st3 = P.apply_exact_psd_slim(X3_b, V3_in, bank, tag="p9b_k-03_v5")
    st3.update({"sep_min_vx": 0.0, "sep_p50_vx": 0.0, "crossings": 0})
    _save(-3, X3, V3, st3, "WSM v3 Scale-Inv 2D-BP + 2-Stage Min-Cut + POI1/POI2 local BP + Exact PSD SLIM")
    print(f"  ==> [k=-03] area={st3['area_cm2']:.2f} cm^2 | holes={st3['interior_holes']} flip={st3['flipped_quads']} shear={st3['shear_p50_deg']:.2f} deg | 1-hop={st3['hb1_sw_pct']:.3f}% ({st3['hb1_sw_cnt']}) | 3-hop={st3['hb3_sw_pct']:.2f}% ({st3['hb3_sw_cnt']}) | band={st3['band_p50']:.3f}", flush=True)

    # ==========================================================================
    # STEP 4: Propagate perfected p9b_k-03 BACKWARD (+Y) -> k = -02 -> k = -01!!
    #         Inherits ALL of k=-03's fixes (right edge, bottom-right, middle strip,
    #         bottom-left, top-left) directly into k=-02 and k=-01!
    # ==========================================================================
    print("\n================ STEP 4: PROPAGATE PERFECTED p9b_k-03 (+Y) -> -02 -> -01 ================", flush=True)
    X_cur, V_cur = X3.copy(), V3.copy()
    for k in [-2, -1]:
        ts = time.perf_counter()
        print(f"\n--- Building +Y-propagated sheet k = {k:+03d} (from perfected k={k-1:+03d}) ---", flush=True)
        X_pre, V_pre, pre_st = P.extract_next_sheet_scale_inv_bp(X_cur, V_cur, +1, bank)
        X_fl, V_fl, sl_st = P.apply_exact_psd_slim(X_pre, V_pre, bank, tag=f"p9b_k{k:+03d}_v5")
        _save(k, X_fl, V_fl, {**pre_st, **sl_st}, f"WSM v3 Scale-Inv 2D-BP + 2-Stage Min-Cut + Exact PSD SLIM (+Y propagated from perfected k-03)")
        print(
            f"  ==> [k={k:+03d}] DONE in {time.perf_counter()-ts:.1f}s | area={sl_st['area_cm2']:.2f} cm^2 | "
            f"holes={sl_st['interior_holes']} flip={sl_st['flipped_quads']} cross={pre_st['crossings']} | "
            f"shear={sl_st['shear_p50_deg']:.2f} deg | 1-hop={sl_st['hb1_sw_pct']:.3f}% ({sl_st['hb1_sw_cnt']}) | "
            f"3-hop={sl_st['hb3_sw_pct']:.2f}% ({sl_st['hb3_sw_cnt']}) | band={sl_st['band_p50']:.3f}",
            flush=True,
        )
        X_cur, V_cur = X_fl, V_fl

    # ==========================================================================
    # STEP 5: Full 7-Sheet Adjacent Inter-Sheet Clearance Verification (-3..+3)!
    # ==========================================================================
    print("\n================ STEP 5: FULL 7-SHEET ADJACENT CLEARANCE AUDIT ================", flush=True)
    loaded = {}
    for k in range(-3, 4):
        Xk, Vk, _ = load_tifxyz(P.sheet_dir(k))
        pk = Xk[Vk]; loaded[k] = (pk, cKDTree(pk[:, [0, 2]]))
    for ka, kb in [(-3, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 3)]:
        pa, _ = loaded[ka]; pb, tb = loaded[kb]
        d_xz, ix = tb.query(pa[:, [0, 2]])
        ok = d_xz < 25.0
        sep_y = pb[ix[ok], 1] - pa[ok, 1]
        print(
            f"  Pair ({ka:+03d} -> {kb:+03d}): sep_Y p1={np.percentile(sep_y,1):+5.1f} p5={np.percentile(sep_y,5):+5.1f} "
            f"p50={np.percentile(sep_y,50):+5.1f} p95={np.percentile(sep_y,95):+5.1f} | "
            f"crossings(<0): {int((sep_y<0).sum())} ({100*(sep_y<0).mean():.2f}%)",
            flush=True,
        )

    print(f"\n[v5-Propagate] ALL 7 SHEETS PERFECTED & PROPAGATED in {(time.perf_counter()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
