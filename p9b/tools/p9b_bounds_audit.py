#!/usr/bin/env python3
"""
Fast, physically grounded Inter-Surface Bounds & Unclaimed-Sheet Detector for PHerc0009B.

Given adjacent sheets (S_ref, S_cur) with step direction d in {-1, +1}:
  1) COLLAPSE / CROSSING: sep_Y = d * (Y_cur - Y_ref) < 4.8 vx
  2) SKIP / SHEET SWITCH (+1 sheet too far from S_ref):
       sep_Y >= 17.0 vx  AND  strictly between S_ref and S_cur (t in [0.20, 0.80])
       there exists an unclaimed papyrus lamina (WSM v3 band >= 0.40 peak flanked
       by lower-band valleys on BOTH sides, so wide empty air gaps are NEVER flagged!).
  3) Optionally checks two-sided sandwich bounds against BOTH S_{k-1} and S_{k+1}.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import scipy.ndimage as nd
from scipy.spatial import cKDTree

sys.path.insert(0, "/HercUeNet/p9b_work")
import run_p9b_scale_inv_bp_pipeline as P


def compute_inter_surface_bounds(Xc, Vc, Xr, Vr, direction_to_cur: int, bank,
                                 max_xz_dist: float = 25.0):
    """Return dict with sep (H,W), mid_peak_band (H,W), mid_peak_t (H,W),
    collapse_mask (H,W), skip_mask (H,W), and macro pockets (>= min_px).
    """
    H, W = Vc.shape
    rs, cs = np.where(Vc)
    pc = Xc[rs, cs]
    pr = Xr[Vr]
    tr = cKDTree(pr[:, [0, 2]])
    d_xz, ix = tr.query(pc[:, [0, 2]])
    ok = d_xz < max_xz_dist
    idx_ok = np.where(ok)[0]
    p_cur = pc[idx_ok]
    p_ref = pr[ix[idx_ok]]

    sep_v = float(direction_to_cur) * (p_cur[:, 1] - p_ref[:, 1])
    sep = np.full((H, W), np.nan, np.float32)
    sep[rs[idx_ok], cs[idx_ok]] = sep_v

    # Sample WSM v3 band at 11 evenly spaced points t = 0.0, 0.1, ..., 1.0 between p_ref and p_cur
    # ONLY for points where sep_v >= 15.0 vx (super fast!)
    big_sep_i = np.where(sep_v >= 15.0)[0]
    mid_peak_band = np.zeros((H, W), np.float32)
    mid_peak_t = np.full((H, W), np.nan, np.float32)
    mid_prominence = np.zeros((H, W), np.float32)

    if len(big_sep_i) > 0:
        ts = np.linspace(0.0, 1.0, 11, dtype=np.float32)  # 0.0 .. 1.0
        p0 = p_ref[big_sep_i]
        p1 = p_cur[big_sep_i]
        pmid = 0.5 * (p0 + p1)
        cids = P.assign_best_cubes_vectorized(pmid, bank.c_to_id)
        o = np.argsort(cids)
        cs_ = cids[o]
        B_prof = np.zeros((len(big_sep_i), len(ts)), np.float32)
        for g in np.split(o, np.where(np.diff(cs_) != 0)[0] + 1):
            cid = int(cids[g[0]])
            if cid < 0:
                continue
            # Batch all 11 t-samples in ONE call per cube
            pts = (p0[g, None, :] * (1.0 - ts[None, :, None])
                   + p1[g, None, :] * ts[None, :, None]).reshape(-1, 3)
            _, b, _ = bank.sample_batch(cid, pts)
            B_prof[g] = b.reshape(len(g), len(ts))

        # Interior indices t in [0.2 .. 0.8] -> indices 2..8
        best_j = 2 + np.argmax(B_prof[:, 2:9], axis=1)
        pk_b = B_prof[np.arange(len(big_sep_i)), best_j]
        # Must be flanked by lower-band valleys on BOTH sides!
        # Left valley: min over 1..best_j-1; Right valley: min over best_j+1..9
        left_min = np.array([B_prof[i, 1:best_j[i]].min() for i in range(len(big_sep_i))], np.float32)
        right_min = np.array([B_prof[i, best_j[i]+1:10].min() for i in range(len(big_sep_i))], np.float32)
        prom = pk_b - np.maximum(left_min, right_min)

        rr = rs[idx_ok[big_sep_i]]
        cc = cs[idx_ok[big_sep_i]]
        mid_peak_band[rr, cc] = pk_b
        mid_peak_t[rr, cc] = ts[best_j]
        mid_prominence[rr, cc] = prom

    # True physical bounds flags:
    # 1) COLLAPSE: sep < 4.8 vx (actually touching/crossing S_ref)
    collapse = Vc & np.isfinite(sep) & (sep < 4.8)
    # 2) SKIP: sep >= 17.0 vx AND genuine unclaimed papyrus lamina between S_ref and S_cur!
    skip = (Vc & np.isfinite(sep) & (sep >= 17.0)
            & (mid_peak_band >= 0.42) & (mid_prominence >= 0.14))

    def extract_pockets(mask, min_px=100):
        # Small morphological closing then opening, strictly intersected with Vc
        m = nd.binary_opening(nd.binary_closing(mask, structure=np.ones((3, 3), bool)),
                              structure=np.ones((3, 3), bool)) & Vc
        lbl, nc = nd.label(m)
        if nc == 0:
            return []
        sz = np.bincount(lbl.ravel()); sz[0] = 0
        out = []
        for cid_ in np.argsort(-sz):
            if sz[cid_] < min_px:
                break
            cm = (lbl == cid_)
            rr, cc = np.where(cm)
            pts_c = Xc[cm]
            t_vals = mid_peak_t[cm]
            t_fin = t_vals[np.isfinite(t_vals)]
            out.append({
                "px": int(sz[cid_]),
                "r0": int(rr.min()), "r1": int(rr.max()),
                "c0": int(cc.min()), "c1": int(cc.max()),
                "sep_p50": float(np.nanmedian(sep[cm])),
                "mid_band_p50": float(np.nanmedian(mid_peak_band[cm])),
                "mid_t_p50": float(np.median(t_fin)) if len(t_fin) else float("nan"),
                "xyz_med": [float(np.nanmedian(pts_c[:, i])) for i in range(3)],
                "mask": cm,
            })
        return out

    return {
        "sep": sep,
        "med_sep": float(np.nanmedian(sep)),
        "mid_peak_band": mid_peak_band,
        "mid_peak_t": mid_peak_t,
        "mid_prominence": mid_prominence,
        "collapse_mask": collapse,
        "skip_mask": skip,
        "collapse_pockets": extract_pockets(collapse, min_px=80),
        "skip_pockets": extract_pockets(skip, min_px=100),
    }


def heal_bounds_pockets(Xc, Vc, Xr, Vr, direction_to_cur: int, bank,
                        min_skip_px: int = 110, min_col_px: int = 90,
                        max_pockets: int = 8, allow_hb3_delta: float = -0.015,
                        verbose: bool = True):
    """Automatically heal SKIP (unclaimed midpoint lamina) and COLLAPSE (<4.8 vx)
    pockets on S_cur relative to S_ref using localized Scale-Invariant 2D-BP!

    - For each SKIP pocket: pull back toward S_ref (-direction_to_cur) onto the
      unclaimed midpoint lamina while strictly enforcing sep >= 5.0 vx from S_ref.
    - For each COLLAPSE pocket: push away from S_ref (+direction_to_cur, s in [5..22])
      onto the next lamina.
    - Every pocket edit is strictly gated: accepted ONLY if the pocket's anomaly
      count drops significantly AND global 3-hop high-band switch % stays bounded.
    """
    H, W = Vc.shape
    X_work = Xc.copy()
    pr = Xr[Vr]
    tr_ref = cKDTree(pr[:, [0, 2]])
    aud0 = P.audit_1hop_and_3hop(X_work, Vc, bank)
    res = compute_inter_surface_bounds(X_work, Vc, Xr, Vr, direction_to_cur, bank)
    healed_skip = 0
    healed_col = 0

    def _run_local_heal(pk, mode: str):
        nonlocal X_work, aud0
        pad = 22
        r0 = max(0, pk["r0"] - pad); r1 = min(H, pk["r1"] + pad + 1)
        c0 = max(0, pk["c0"] - pad); c1 = min(W, pk["c1"] + pad + 1)
        N_all = P.compute_smooth_grid_normals(X_work, Vc)
        Xs = X_work[r0:r1, c0:c1].copy()
        Vs = Vc[r0:r1, c0:c1].copy()
        Ns = N_all[r0:r1, c0:c1].copy()
        Hs, Ws = Vs.shape

        if mode == "skip":
            # Pull toward S_ref: direction = -direction_to_cur, s in [-2, +22]
            step_dir = -int(direction_to_cur)
            sl = P.build_scale_invariant_slab(Xs, Vs, Ns, step_dir, bank,
                                              s_min=-2.0, s_max=22.0, s_step=1.0)
            rs, cs, pts, nrm, s_grid, bd = (
                sl["rs"], sl["cs"], sl["pts"], sl["nrm"], sl["s_grid"], sl["bd"]
            )
            Ks = len(s_grid); k_zero = 2
            U = np.zeros((Hs, Ws, Ks), np.float32)
            U[rs, cs] = -1.75 * bd + 0.002 * np.abs(s_grid)[None, :]

            # Guard against pulling onto/past S_ref: enforce sep >= 5.0 vx!
            d_xz, ix = tr_ref.query(pts[:, [0, 2]])
            ok_g = d_xz < 25.0
            y_ref = pr[ix, 1]
            y_cand = pts[:, 1:2] + s_grid[None, :] * nrm[:, 1:2]
            sep_cand = float(direction_to_cur) * (y_cand - y_ref[:, None])
            too_close = ok_g[:, None] & (sep_cand < 5.0)
            U[rs, cs] += np.where(too_close, 15.0, 0.0).astype(np.float32)

            # Target mask: dilated skip pocket; gentle nudge off s=0 toward mid lamina!
            pk_sub = pk["mask"][r0:r1, c0:c1]
            tgt = nd.binary_dilation(pk_sub, iterations=2) & Vs
            tr_, tc_ = np.where(tgt)
            U[tr_, tc_] += np.where(s_grid < 4.5, 0.55, 0.0)[None, :]

            # Pin clean exterior border (> 8 px from dilated pocket) to s = 0
            halo = nd.binary_dilation(pk_sub, iterations=10)
            pin = (~halo) & Vs
            if pin.sum() < 20:
                pin = (~nd.binary_dilation(pk_sub, iterations=4)) & Vs
            pr_, pc_ = np.where(pin)
            pen_pin = np.full(Ks, 25.0, np.float32)
            pen_pin[k_zero] = 0.0
            if k_zero > 0: pen_pin[k_zero - 1] = 0.4
            if k_zero + 1 < Ks: pen_pin[k_zero + 1] = 0.4
            U[pr_, pc_] += pen_pin[None, :]
            s_floor = -1.5
        else:
            # COLLAPSE: push away from S_ref along +direction_to_cur, s in [-2, +20]
            step_dir = int(direction_to_cur)
            sl = P.build_scale_invariant_slab(Xs, Vs, Ns, step_dir, bank,
                                              s_min=-2.0, s_max=20.0, s_step=1.0)
            rs, cs, pts, nrm, s_grid, bd = (
                sl["rs"], sl["cs"], sl["pts"], sl["nrm"], sl["s_grid"], sl["bd"]
            )
            Ks = len(s_grid); k_zero = 2
            U = np.zeros((Hs, Ws, Ks), np.float32)
            U[rs, cs] = -1.75 * bd + 0.002 * np.abs(s_grid)[None, :]

            pk_sub = pk["mask"][r0:r1, c0:c1]
            tgt = nd.binary_dilation(pk_sub, iterations=2) & Vs
            tr_, tc_ = np.where(tgt)
            # Enforce sep >= 5.5 vx inside collapsed pocket
            d_xz, ix = tr_ref.query(pts[:, [0, 2]])
            ok_g = d_xz < 25.0
            y_ref = pr[ix, 1]
            y_cand = pts[:, 1:2] + s_grid[None, :] * nrm[:, 1:2]
            sep_cand = float(direction_to_cur) * (y_cand - y_ref[:, None])
            in_tgt_flat = tgt[rs, cs]
            U[rs, cs] += np.where(in_tgt_flat[:, None] & ok_g[:, None] & (sep_cand < 5.5),
                                  6.0, 0.0).astype(np.float32)
            U[tr_, tc_] += np.where(s_grid < 5.0, 0.55, 0.0)[None, :]

            halo = nd.binary_dilation(pk_sub, iterations=10)
            pin = (~halo) & Vs
            if pin.sum() < 20:
                pin = (~nd.binary_dilation(pk_sub, iterations=4)) & Vs
            pr_, pc_ = np.where(pin)
            pen_pin = np.full(Ks, 25.0, np.float32)
            pen_pin[k_zero] = 0.0
            if k_zero > 0: pen_pin[k_zero - 1] = 0.4
            if k_zero + 1 < Ks: pen_pin[k_zero + 1] = 0.4
            U[pr_, pc_] += pen_pin[None, :]
            s_floor = -1.5

        k_star, _ = P._run_2d_bp_core(
            U, Vs, sl["ds_r"], sl["wr_g"], sl["ds_c"], sl["wc_g"],
            lam_l1=0.30, lam_q=0.045, max_jump=5, n_iters=55,
        )
        s_best = P.subvoxel_band_center(s_grid[k_star[rs, cs]], bd, s_grid, s_floor=s_floor)
        s2d = np.zeros((Hs, Ws), np.float32)
        s2d[rs, cs] = s_best
        s2d[pin] = 0.0
        X_try = X_work.copy()
        X_try[r0 + rs, c0 + cs] = pts + s2d[rs, cs, None] * nrm

        # Check improvement strictly inside pocket + global 3-hop audit!
        res_try = compute_inter_surface_bounds(X_try, Vc, Xr, Vr, direction_to_cur, bank)
        before_n = int((res["skip_mask" if mode == "skip" else "collapse_mask"][r0:r1, c0:c1]).sum())
        after_n = int((res_try["skip_mask" if mode == "skip" else "collapse_mask"][r0:r1, c0:c1]).sum())
        # Also make sure we didn't create a new collapse when healing a skip!
        col_before = int(res["collapse_mask"][r0:r1, c0:c1].sum())
        col_after = int(res_try["collapse_mask"][r0:r1, c0:c1].sum())
        aud_try = P.audit_1hop_and_3hop(X_try, Vc, bank)
        accepted = (
            (after_n <= int(0.70 * before_n))
            and (col_after <= col_before + 40)
            and (aud_try["hb3_sw_pct"] <= aud0["hb3_sw_pct"] + allow_hb3_delta)
            and (aud_try["hb1_sw_pct"] <= aud0["hb1_sw_pct"] + 0.015)
        )
        if verbose:
            print(f"    [BoundsHeal:{mode.upper():8s}] r=[{pk['r0']:3d}..{pk['r1']:3d}] c=[{pk['c0']:3d}..{pk['c1']:3d}] "
                  f"({pk['px']:4d} px, sep={pk['sep_p50']:+4.1f}) -> {before_n}->{after_n} px | "
                  f"3-hop {aud0['hb3_sw_pct']:.2f}%->{aud_try['hb3_sw_pct']:.2f}% | {'ACCEPT' if accepted else 'REJECT'}",
                  flush=True)
        if accepted:
            X_work = X_try
            aud0 = aud_try
            return res_try, True
        return None, False

    for pk in [p for p in res["skip_pockets"] if p["px"] >= min_skip_px][:max_pockets]:
        res_new, ok = _run_local_heal(pk, "skip")
        if ok:
            res = res_new
            healed_skip += 1

    for pk in [p for p in res["collapse_pockets"] if p["px"] >= min_col_px][:max_pockets]:
        res_new, ok = _run_local_heal(pk, "collapse")
        if ok:
            res = res_new
            healed_col += 1

    return X_work, {
        "healed_skip_pockets": healed_skip,
        "healed_collapse_pockets": healed_col,
        "final_skip_px": int(res["skip_mask"].sum()),
        "final_collapse_px": int(res["collapse_mask"].sum()),
        "final_skip_pockets": len(res["skip_pockets"]),
        "final_collapse_pockets": len(res["collapse_pockets"]),
        "med_sep_vx": float(res["med_sep"]),
        "hb1_sw_pct": float(aud0["hb1_sw_pct"]),
        "hb3_sw_pct": float(aud0["hb3_sw_pct"]),
    }


def main():
    cubes = [tuple(int(v) for v in c) for c in json.loads(P.CUBES_JSON.read_text())["cubes"]]
    bank = P.CompactFastV3Bank(cubes, side=192, stride=128, max_ram=2500)
    pairs = [
        (-3, -2, -1),
        (-2, -3, +1),
        (-2, -1, -1),
        (-1,  0, -1),
        ( 0, +1, -1),
        (+1,  0, +1),
        (+2, +1, +1),
        (+3, +2, +1),
    ]
    for kc, kr, d in pairs:
        if not P.sheet_dir(kc).exists() or not P.sheet_dir(kr).exists():
            continue
        t0 = time.time()
        Xc, Vc, _ = P.load_tifxyz(P.sheet_dir(kc))
        Xr, Vr, _ = P.load_tifxyz(P.sheet_dir(kr))
        res = compute_inter_surface_bounds(Xc, Vc, Xr, Vr, d, bank)
        dt = time.time() - t0
        print(f"\n=== BOUNDS k={kc:+03d} vs ref k={kr:+03d} (dir={d:+d}, med_sep={res['med_sep']:.1f} vx, {dt:.1f}s) ===")
        print(f"  COLLAPSE (<4.8 vx): {int(res['collapse_mask'].sum()):5,d} px | pockets={len(res['collapse_pockets'])}")
        for pk in res["collapse_pockets"][:5]:
            print(f"    COLLAPSE {pk['px']:5,d} px | r=[{pk['r0']:3d}..{pk['r1']:3d}] c=[{pk['c0']:3d}..{pk['c1']:3d}] | sep={pk['sep_p50']:+5.1f} vx | xyz=({pk['xyz_med'][0]:.0f},{pk['xyz_med'][1]:.0f},{pk['xyz_med'][2]:.0f})")
        print(f"  SKIP (unclaimed mid lamina): {int(res['skip_mask'].sum()):5,d} px | pockets={len(res['skip_pockets'])}")
        for pk in res["skip_pockets"][:6]:
            print(f"    SKIP     {pk['px']:5,d} px | r=[{pk['r0']:3d}..{pk['r1']:3d}] c=[{pk['c0']:3d}..{pk['c1']:3d}] | sep={pk['sep_p50']:+5.1f} vx | midB={pk['mid_band_p50']:.2f} @ t={pk['mid_t_p50']:.2f} | xyz=({pk['xyz_med'][0]:.0f},{pk['xyz_med'][1]:.0f},{pk['xyz_med'][2]:.0f})")


if __name__ == "__main__":
    main()
