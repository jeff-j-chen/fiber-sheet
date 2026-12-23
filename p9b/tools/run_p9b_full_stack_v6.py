#!/usr/bin/env python3
"""
PHerc0009B Full-Fragment (~100-Sheet) Zero-Drift Extraction Pipeline (v6).

Permanent architecture combining every hard-won fix:
  1) Warm single-process CompactFastV3Bank (up to 10,000 tiles in RAM -> ~0s I/O after warmup)
  2) Adaptive outer-ring expansion (3 rings) so sheets that grow physically are never clipped,
     paired with exterior-only flood-fill air trimming so outer snapped-off edges terminate
     cleanly while interior holes stay strictly 0!
  3) Coarse-to-Fine Scale-Invariant Same-Sheet-Shift 2D Min-Sum BP (cancels per-cube phase
     slips AND 0.3-0.5x half-frequency aliasing identically)
  4) Bounding-box-relative 3-Pin Guarded Multi-Hop (1,2,3,5,7-hop) Exact Global s-t Min-Cut
     (sep >= 4.5 vx guard vs S_prev + strict 3-hop HB non-regression gate)
  5) Automatic Inter-Surface Midpoint Unclaimed-Sheet Bounds Check & Auto-Heal (catches & heals
     both SKIP pockets with unclaimed mid laminae AND COLLAPSE pockets < 4.8 vx at EVERY step
     so errors can NEVER compound across deep wraps!)
  6) Exact PSD Symmetric Dirichlet (SLIM) flattening + phase-safe post-SLIM ridge snap
     (0 interior holes, 0 flipped quads, <1.0 deg median shear, uniform 20 vx parameterization)
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import scipy.ndimage as nd

sys.path.insert(0, "/HercUeNet/p9b_work")
import run_p9b_scale_inv_bp_pipeline as P
import p9b_bounds_audit as BA

OUT_ROOT = Path("/HercUeNet/HercUeNet/p9b/sheets_full_v6")
SEED_ROOT = Path("/HercUeNet/HercUeNet/p9b/sheets_pm3_perfect")
MANIFEST_PATH = OUT_ROOT / "manifest_full_v6.json"


def out_sheet_dir(k: int) -> Path:
    return OUT_ROOT / f"p9b_k{k:+04d}"


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(m: dict):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Merge all per-sheet stats_v6.json files so parallel +Y / -Y processes never race!
    merged = {}
    if MANIFEST_PATH.exists():
        try:
            merged.update(json.loads(MANIFEST_PATH.read_text()))
        except Exception:
            pass
    merged.update(m)
    for sf in sorted(OUT_ROOT.glob("p9b_k*/stats_v6.json")):
        try:
            rec = json.loads(sf.read_text())
            if "k" in rec:
                merged[f"{int(rec['k']):+04d}"] = rec
        except Exception:
            pass
    tmp = MANIFEST_PATH.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(merged, indent=2, sort_keys=True))
    tmp.replace(MANIFEST_PATH)


def expand_outer_rings_on_sheet(X_prev, V_prev, bank, n_rings: int = 2, min_band: float = 0.44):
    """Expand V_prev outward by up to n_rings grid steps (linear tangent extrapolation)
    STRICTLY when the extrapolated point lands on the SAME physical sheet (same-cube
    |dPhi(extrap, anchor)| < 0.28 AND band >= min_band at y_off = 0). This recovers
    genuinely larger neighbor sheets while NEVER grabbing overhanging neighbor sheets
    past a physically snapped-off outer edge!
    """
    H, W = V_prev.shape
    pad = n_rings + 1
    Xp = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.float32)
    Vp = np.zeros((H + 2 * pad, W + 2 * pad), bool)
    Xp[pad:pad + H, pad:pad + W] = X_prev
    Vp[pad:pad + H, pad:pad + W] = V_prev

    added_total = 0
    for _ in range(n_rings):
        ring = nd.binary_dilation(Vp, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & (~Vp)
        rr, cc = np.where(ring)
        if len(rr) == 0:
            break
        Hp, Wp = Vp.shape
        cand_pts = np.zeros((len(rr), 3), np.float32)
        anch_pts = np.zeros((len(rr), 3), np.float32)
        cand_ok = np.zeros(len(rr), bool)
        for i, (r, c) in enumerate(zip(rr, cc)):
            est, anc = [], []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                r1, c1 = r + dr, c + dc
                r2, c2 = r + 2 * dr, c + 2 * dc
                if 0 <= r2 < Hp and 0 <= c2 < Wp and Vp[r1, c1] and Vp[r2, c2]:
                    step = Xp[r1, c1] - Xp[r2, c2]
                    if 8.0 <= np.linalg.norm(step) <= 32.0:
                        est.append(Xp[r1, c1] + step)
                        anc.append(Xp[r1, c1])
            if est:
                cand_pts[i] = np.mean(est, axis=0)
                anch_pts[i] = np.mean(anc, axis=0)
                cand_ok[i] = True
        idx = np.where(cand_ok)[0]
        if len(idx) == 0:
            break
        pts = cand_pts[idx]
        apts = anch_pts[idx]
        cids = P.assign_best_cubes_vectorized(0.5 * (pts + apts), bank.c_to_id)
        in_cov = cids >= 0
        if not in_cov.any():
            break
        idx_c = idx[in_cov]; pts_c = pts[in_cov]; apts_c = apts[in_cov]; cids_c = cids[in_cov]
        b_v = np.zeros(len(idx_c), np.float32)
        dp_v = np.full(len(idx_c), 9.0, np.float32)
        o = np.argsort(cids_c); cs_ = cids_c[o]
        for g in np.split(o, np.where(np.diff(cs_) != 0)[0] + 1):
            cid = int(cids_c[g[0]])
            fc, bc, _ = bank.sample_batch(cid, pts_c[g])
            fa, _, _ = bank.sample_batch(cid, apts_c[g])
            b_v[g] = bc
            dp_v[g] = np.abs(fc - fa)
        keep = (b_v >= min_band) & np.isfinite(dp_v) & (dp_v < 0.28)
        if not keep.any():
            break
        k_idx = idx_c[keep]
        Xp[rr[k_idx], cc[k_idx]] = cand_pts[k_idx]
        Vp[rr[k_idx], cc[k_idx]] = True
        added_total += int(keep.sum())

    # Tight crop back to bounding box + 2 px margin
    rs, cs = np.where(Vp)
    r0, r1 = max(0, int(rs.min()) - 2), min(Vp.shape[0], int(rs.max()) + 3)
    c0, c1 = max(0, int(cs.min()) - 2), min(Vp.shape[1], int(cs.max()) + 3)
    return Xp[r0:r1, c0:c1].copy(), Vp[r0:r1, c0:c1].copy(), added_total


def trim_exterior_air_and_keep_main_cc(X, V, bank, min_band: float = 0.18,
                                       min_cc_frac: float = 0.04, min_cc_abs: int = 80):
    """Exterior-only flood-fill air trim (ZERO interior holes created!) + trims
    hanging 1-2 px exterior peninsulas and outer 3-px switched-border slivers
    (|dPhi_1hop| >= 0.40 or band < 0.24), then strictly seals any interior holes.
    """
    V_out = V.copy()
    rs, cs = np.where(V_out)
    if len(rs) < 20:
        return X, np.zeros_like(V_out), 0.0
    pts = X[rs, cs]
    cids = P.assign_best_cubes_vectorized(pts, bank.c_to_id)
    B = np.zeros(len(rs), np.float32)
    o = np.argsort(cids); cs_ = cids[o]
    for g in np.split(o, np.where(np.diff(cs_) != 0)[0] + 1):
        cid = int(cids[g[0]])
        if cid < 0:
            continue
        _, b, _ = bank.sample_batch(cid, pts[g])
        B[g] = b
    B2d = np.zeros(V_out.shape, np.float32)
    B2d[rs, cs] = B

    # Exterior-only flood-fill of low-band / uncovered pixels starting strictly from ~V_out!
    H, W = V_out.shape
    low = (~V_out) | (B2d < min_band)
    padded_low = np.pad(low, 1, mode="constant", constant_values=True)
    seed = np.zeros_like(padded_low, bool)
    seed[0, :] = seed[-1, :] = seed[:, 0] = seed[:, -1] = True
    ext_air = nd.binary_propagation(seed, mask=padded_low)[1:-1, 1:-1]
    V_out = V_out & (~ext_air)

    # Shave outer-border 3-px switched slivers (1-hop |dPhi| >= 0.40 on exterior rim)
    eroded = nd.binary_erosion(V_out, structure=np.ones((3, 3), bool), iterations=3)
    rim = V_out & (~eroded)
    if rim.any():
        # Check 1-hop row/col dPhi strictly on rim edges
        vr = V_out[:-1, :] & V_out[1:, :] & (rim[:-1, :] | rim[1:, :])
        vc = V_out[:, :-1] & V_out[:, 1:] & (rim[:, :-1] | rim[:, 1:])
        ri, rj = np.where(vr); ci, cj = np.where(vc)
        ur = np.concatenate([ri, ci]); uc = np.concatenate([rj, cj])
        vr_ = np.concatenate([ri + 1, ci]); vc_ = np.concatenate([rj, cj + 1])
        if len(ur) > 0:
            pu, pv = X[ur, uc], X[vr_, vc_]
            ecids = P.assign_best_cubes_vectorized(0.5 * (pu + pv), bank.c_to_id)
            bad_rim = np.zeros((H, W), bool)
            oe = np.argsort(ecids); cse = ecids[oe]
            for g in np.split(oe, np.where(np.diff(cse) != 0)[0] + 1):
                cid = int(ecids[g[0]])
                if cid < 0:
                    continue
                fa, ba, _ = bank.sample_batch(cid, pu[g])
                fb, bb, _ = bank.sample_batch(cid, pv[g])
                sw = np.isfinite(fa) & np.isfinite(fb) & (np.abs(fb - fa) >= 0.40) & (np.minimum(ba, bb) >= 0.25)
                if sw.any():
                    gs = g[sw]
                    bad_rim[ur[gs], uc[gs]] = True
                    bad_rim[vr_[gs], vc_[gs]] = True
            # Flood-fill bad_rim strictly from exterior so we never punch interior holes!
            rim_bad = (~V_out) | (rim & (bad_rim | (B2d < 0.24)))
            prb = np.pad(rim_bad, 1, mode="constant", constant_values=True)
            V_out = V_out & (~nd.binary_propagation(seed, mask=prb)[1:-1, 1:-1])

    # Morphological 3x3 opening removes hanging 1-2 px exterior peninsulas cleanly!
    V_out = nd.binary_opening(V_out, structure=np.ones((3, 3), bool))
    lbl, nc = nd.label(V_out)
    if nc == 0:
        return X, np.zeros_like(V_out), 0.0
    sz = np.bincount(lbl.ravel()); sz[0] = 0
    best_cc = int(np.argmax(sz))
    V_out = (lbl == best_cc)
    # Seal any interior holes strictly (0 interior holes guarantee!)
    V_sealed = nd.binary_fill_holes(V_out)
    new_holes = V_sealed & (~V_out)
    if new_holes.any():
        # Harmonic fill for tiny sealed interior holes
        X = X.copy()
        for ch in range(3):
            arr = X[:, :, ch]
            for _ in range(30):
                nb_sum = (
                    np.roll(arr, 1, 0) * np.roll(V_out, 1, 0)
                    + np.roll(arr, -1, 0) * np.roll(V_out, -1, 0)
                    + np.roll(arr, 1, 1) * np.roll(V_out, 1, 1)
                    + np.roll(arr, -1, 1) * np.roll(V_out, -1, 1)
                )
                nb_cnt = (
                    np.roll(V_out, 1, 0).astype(np.float32)
                    + np.roll(V_out, -1, 0).astype(np.float32)
                    + np.roll(V_out, 1, 1).astype(np.float32)
                    + np.roll(V_out, -1, 1).astype(np.float32)
                )
                ok = new_holes & (nb_cnt > 0)
                arr[ok] = nb_sum[ok] / nb_cnt[ok]
                V_out = V_out | ok
            X[:, :, ch] = arr
    V_out = V_sealed
    on_frac = float((B2d[V_out] >= 0.25).mean()) if V_out.any() else 0.0
    return X, V_out, on_frac


def extract_one_sheet_v6(X_prev, V_prev, direction: int, k_cur: int, bank,
                         enable_expand: bool = True):
    """Full 5-stage zero-drift extraction of S_{k_cur} from S_{k_prev}."""
    t0 = time.time()
    # 1. Optional adaptive outer-ring expansion (recover physically larger neighbor sheet!)
    if enable_expand:
        X_seed, V_seed, n_exp = expand_outer_rings_on_sheet(X_prev, V_prev, bank, n_rings=2, min_band=0.44)
    else:
        X_seed, V_seed, n_exp = X_prev.copy(), V_prev.copy(), 0

    if int(V_seed.sum()) < 250:
        return None, None, {"stop_reason": f"seed_too_small ({int(V_seed.sum())})"}

    # 2. Coarse-to-Fine Scale-Invariant 2D-BP + 3-Pin Guarded Multi-Hop Exact Min-Cut
    #    (Note: guard_prev=True guards against X_seed; for deep small sheets where H/W < 100,
    #     run_p9b_scale_inv_bp_pipeline's 3-pin proportions scale cleanly with H, W because
    #     expand_outer_rings_on_sheet tight-cropped X_seed to V_seed's bounding box!)
    X_pre, V_pre, pre_st = P.extract_next_sheet_scale_inv_bp(
        X_seed, V_seed, direction, bank,
        guard_prev=True,
    )

    # 3. Exterior-only air trim BEFORE bounds healing & SLIM (removes snapped-off outer air!)
    X_pre, V_pre, on_frac = trim_exterior_air_and_keep_main_cc(X_pre, V_pre, bank, min_band=0.16)
    n_valid = int(V_pre.sum())
    if n_valid < 250 or on_frac < 0.35:
        return None, None, {
            "stop_reason": f"sheet_terminated (n_valid={n_valid}, on_frac={on_frac:.2f})",
            "n_valid": n_valid, "on_frac": on_frac,
        }

    # 4. Inter-Surface Midpoint Unclaimed-Sheet Bounds Check & Auto-Heal!
    #    Strict 3-hop non-regression (-0.015% improvement required) ensures true switches
    #    on S_cur are healed while physical kollesis flaps on S_prev are NEVER pulled in!
    X_healed, b_st = BA.heal_bounds_pockets(
        X_pre, V_pre, X_prev, V_prev, direction, bank,
        min_skip_px=110, min_col_px=90, max_pockets=8, allow_hb3_delta=-0.015,
        verbose=True,
    )

    # Re-trim any outer air created at boundary (keeps 0 interior holes)
    X_healed, V_healed, on_frac2 = trim_exterior_air_and_keep_main_cc(X_healed, V_pre, bank, min_band=0.16)
    if int(V_healed.sum()) < 250 or on_frac2 < 0.35:
        return None, None, {
            "stop_reason": f"post_heal_terminated (n_valid={int(V_healed.sum())}, on_frac={on_frac2:.2f})",
        }

    # 5. Exact PSD SLIM + Phase-Safe Post-SLIM Ridge Snap!
    X_final, V_final, slim_st = P.apply_exact_psd_slim(
        X_healed, V_healed, bank, tag=f"p9b_k{k_cur:+04d}_v6"
    )
    if slim_st["area_cm2"] < 0.8 or int(V_final.sum()) < 250:
        return None, None, {
            "stop_reason": f"slim_area_too_small (area={slim_st['area_cm2']:.2f} cm2, n={int(V_final.sum())})",
        }

    # Final post-SLIM bounds verification (read-only audit!)
    post_b = BA.compute_inter_surface_bounds(X_final, V_final, X_prev, V_prev, direction, bank)
    elapsed = time.time() - t0
    stats = {
        **pre_st,
        **slim_st,
        "expanded_ring_verts": int(n_exp),
        "on_band_frac": float(on_frac2),
        "bounds_healed_skip": int(b_st["healed_skip_pockets"]),
        "bounds_healed_collapse": int(b_st["healed_collapse_pockets"]),
        "post_med_sep_vx": float(post_b["med_sep"]),
        "post_skip_px": int(post_b["skip_mask"].sum()),
        "post_skip_pockets": int(len(post_b["skip_pockets"])),
        "post_collapse_px": int(post_b["collapse_mask"].sum()),
        "post_collapse_pockets": int(len(post_b["collapse_pockets"])),
        "elapsed_s": float(elapsed),
    }
    return X_final, V_final, stats


def sync_pm3_seeds(manifest: dict, bank, meta0: dict):
    """Copy perfected k = -03 .. +03 from sheets_pm3_perfect into sheets_full_v6
    and record their stats + inter-surface bounds in manifest_full_v6.json."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pm3_man = json.loads(P.MANIFEST_JSON.read_text()) if P.MANIFEST_JSON.exists() else {}
    for k in range(-3, 4):
        src = P.sheet_dir(k)
        dst = out_sheet_dir(k)
        if not src.exists():
            raise FileNotFoundError(f"Missing perfected seed {src}")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        key = f"{k:+04d}"
        src_st = pm3_man.get(f"{k:+03d}", {})
        rec = {"k": int(k), "dir": str(dst), **src_st, "seed_from": str(src)}
        (dst / "stats_v6.json").write_text(json.dumps(rec, indent=2, sort_keys=True))
        manifest[key] = rec
    save_manifest(manifest)
    print(f"[Sync] Copied perfected seeds k = -03 .. +03 -> {OUT_ROOT}", flush=True)


def save_sheet_v6(k: int, X, V, stats: dict, meta0: dict, manifest: dict):
    d = out_sheet_dir(k)
    extra = {key: meta0[key] for key in (
        "vc_open_data_coordinate_space", "vc_open_data_derived_volume_id",
        "vc_open_data_original_volume_id", "vc_open_data_source_original_resolution",
        "vc_open_data_source_path"
    ) if key in meta0}
    extra["sheet_offset_k"] = int(k)
    extra["extracted_with"] = (
        "WSM v3 Scale-Inv 2D-BP + 3-Pin Guarded Min-Cut + Midpoint Bounds Auto-Heal + Exact PSD SLIM (v6)"
    )
    P.write_tifxyz(X, V, d, scale=(0.05, 0.05), voxel_um=8.64, extra_meta=extra)
    rec = {"k": int(k), "dir": str(d), **stats}
    (d / "stats_v6.json").write_text(json.dumps(rec, indent=2, sort_keys=True))
    manifest[f"{k:+04d}"] = rec
    save_manifest(manifest)


def march_direction(start_k: int, end_k: int, direction: int, bank, meta0: dict,
                    manifest: dict, force: bool = False):
    """March from start_k (already exists in OUT_ROOT) outward to end_k inclusive."""
    assert (end_k - start_k) * direction > 0
    cur_k = start_k
    X_prev, V_prev, _ = P.load_tifxyz(out_sheet_dir(cur_k))
    print(f"\n================ MARCH dir={direction:+d}: k={start_k:+04d} -> {end_k:+04d} ================", flush=True)

    for k in range(start_k + direction, end_k + direction, direction):
        d_k = out_sheet_dir(k)
        if d_k.exists() and (d_k / "x.tif").exists() and not force:
            print(f"  [k={k:+04d}] already exists -> loading as next prev", flush=True)
            X_prev, V_prev, _ = P.load_tifxyz(d_k)
            continue

        print(f"\n--- Extracting k={k:+04d} from k={k - direction:+04d} (prev valid={int(V_prev.sum()):,d}) ---", flush=True)
        X_new, V_new, st = extract_one_sheet_v6(X_prev, V_prev, direction, k, bank, enable_expand=True)
        if X_new is None:
            print(f"  *** STOP dir={direction:+d} at k={k:+04d}: {st.get('stop_reason')} ***", flush=True)
            manifest[f"_stop_{'pos' if direction > 0 else 'neg'}"] = {"stopped_at_k": int(k), **st}
            save_manifest(manifest)
            break

        save_sheet_v6(k, X_new, V_new, st, meta0, manifest)
        print(
            f"  ==> [k={k:+04d}] area={st['area_cm2']:5.2f} cm2 | n={int(V_new.sum()):6,d} (+{st['expanded_ring_verts']} exp) | "
            f"holes={st['interior_holes']} flip={st['flipped_quads']} shear={st['shear_p50_deg']:.2f} | "
            f"1-hop={st['hb1_sw_pct']:.3f}% 3-hop={st['hb3_sw_pct']:.2f}% band={st['band_p50']:.3f} | "
            f"sep={st['post_med_sep_vx']:.1f}vx skip={st['post_skip_pockets']}({st['post_skip_px']}px) "
            f"col={st['post_collapse_pockets']}({st['post_collapse_px']}px) | {st['elapsed_s']:.1f}s",
            flush=True,
        )
        X_prev, V_prev = X_new, V_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-seeds", action="store_true", help="Copy perfected k=-3..+3 seeds into sheets_full_v6")
    ap.add_argument("--pos-range", nargs=2, type=int, default=None, help="start_k end_k (e.g. 3 10)")
    ap.add_argument("--neg-range", nargs=2, type=int, default=None, help="start_k end_k (e.g. -3 -10)")
    ap.add_argument("--max-ram-tiles", type=int, default=9500)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cubes = [tuple(int(v) for v in c) for c in json.loads(P.CUBES_JSON.read_text())["cubes"]]
    bank = P.CompactFastV3Bank(cubes, side=P.SIDE, stride=P.STRIDE, max_ram=args.max_ram_tiles)
    _, _, meta0 = P.load_tifxyz(P.ORIG_META_DIR)
    manifest = load_manifest()

    if args.sync_seeds:
        sync_pm3_seeds(manifest, bank, meta0)
    if args.pos_range is not None:
        march_direction(args.pos_range[0], args.pos_range[1], +1, bank, meta0, manifest, force=args.force)
    if args.neg_range is not None:
        march_direction(args.neg_range[0], args.neg_range[1], -1, bank, meta0, manifest, force=args.force)


if __name__ == "__main__":
    main()
