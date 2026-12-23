#!/usr/bin/env python3
"""
Surgical fix for k=-04 center-top (+Y) and k=-05 top-right (-Y), clean re-propagation
through k=-06..-10 with permanent right-edge same-sheet expansion & rim cleanup, followed
by full-fragment extraction of all remaining sheets (+11..+35 and -11..-95) in ONE warm
5500-tile bank!
"""
import argparse, json, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/HercUeNet/p9b_work")
import run_p9b_scale_inv_bp_pipeline as P
import run_p9b_v5_perfect_and_propagate as V5
import run_p9b_full_stack_v6 as F6
import p9b_bounds_audit as BA


def audit_m04_center_top(X, V, bank, lbl):
    print(f"  [{lbl}]:", flush=True)
    for c in [110, 130, 150, 170]:
        w = V5.check_cum_dphi_line(X, V, bank, [(r, c) for r in range(110, 10, -2)])
        sub = [f"r{rc[0]}:{dp:+.2f}" for rc, dp, _ in w if rc[0] in (110, 90, 70, 50, 36, 24)]
        print(f"    c={c:3d}: " + " | ".join(sub), flush=True)


def audit_m05_top_right(X, V, bank, lbl):
    print(f"  [{lbl}]:", flush=True)
    for r in [45, 65, 85]:
        w = V5.check_cum_dphi_line(X, V, bank, [(r, c) for c in range(160, V.shape[1], 2)])
        sub = [f"c{rc[1]}:{dp:+.2f}" for rc, dp, _ in w if rc[1] in (160, 210, 250, 270, 286)]
        print(f"    r={r:3d}: " + " | ".join(sub), flush=True)


def fix_m04_and_m05(bank, meta0, manifest):
    print("\n================ STEP 1: FIX k=-004 CENTER-TOP (+Y) ================", flush=True)
    X3, V3, _ = P.load_tifxyz(F6.out_sheet_dir(-3))
    # Re-extract k=-004 fresh with upgraded same-sheet expansion + right-edge rim cleanup!
    X4_pre, V4_pre, pre4 = P.extract_next_sheet_scale_inv_bp(X3, V3, -1, bank, guard_prev=True)
    X4_pre, V4_pre, on4 = F6.trim_exterior_air_and_keep_main_cc(X4_pre, V4_pre, bank, min_band=0.18)
    audit_m04_center_top(X4_pre, V4_pre, bank, "k=-004 BEFORE center-top +Y lift")

    # Lift center-top (r=0..95, c=90..172) along +Y (free top edge, pinned below r>=102 & sides c<=84, c>=182!)
    X4_try = V5.localized_scale_inv_bp_patch(
        X4_pre, V4_pre, bank,
        box=(0, 118, 70, 198),
        pin_borders=(0, 14, 14, 14),
        s_min=-2.0, s_max=22.0,
        nudge_box=(0, 92, 92, 168),
        nudge_cond="+Y", nudge_weight=0.60, tag="k-004_center_top_+Y"
    )
    # Guard strictly against colliding with k=-003 (keep Y(-3) - Y_new >= 4.5 vx)
    p3 = X3[V3]; t3 = cKDTree(p3[:, [0, 2]])
    rs, cs = np.where(V4_pre)
    d3, ix3 = t3.query(X4_try[rs, cs][:, [0, 2]])
    too_close = (d3 < 25.0) & ((p3[ix3, 1] - X4_try[rs, cs, 1]) < 4.5)
    if too_close.any():
        print(f"    [guard vs k=-003] clamped {int(too_close.sum())} verts with sep < 4.5 vx", flush=True)
        X4_try[rs[too_close], cs[too_close]] = X4_pre[rs[too_close], cs[too_close]]

    audit_m04_center_top(X4_try, V4_pre, bank, "k=-004 AFTER center-top +Y lift")
    X4_h, b4 = BA.heal_bounds_pockets(X4_try, V4_pre, X3, V3, -1, bank, allow_hb3_delta=-0.015, verbose=True)
    X4_h, V4_h, on4b = F6.trim_exterior_air_and_keep_main_cc(X4_h, V4_pre, bank, min_band=0.18)
    X4, V4, st4 = P.apply_exact_psd_slim(X4_h, V4_h, bank, tag="p9b_k-004_v6_ctfix")
    post4 = BA.compute_inter_surface_bounds(X4, V4, X3, V3, -1, bank)
    rec4 = {
        **pre4, **st4, "expanded_ring_verts": 0, "on_band_frac": float(on4b),
        "bounds_healed_skip": b4["healed_skip_pockets"], "bounds_healed_collapse": b4["healed_collapse_pockets"],
        "post_med_sep_vx": float(post4["med_sep"]), "post_skip_px": int(post4["skip_mask"].sum()),
        "post_skip_pockets": len(post4["skip_pockets"]), "post_collapse_px": int(post4["collapse_mask"].sum()),
        "post_collapse_pockets": len(post4["collapse_pockets"]),
    }
    F6.save_sheet_v6(-4, X4, V4, rec4, meta0, manifest)
    print(f"  ==> SAVED [k=-004] area={st4['area_cm2']:.2f} holes={st4['interior_holes']} flip={st4['flipped_quads']} "
          f"1-hop={st4['hb1_sw_pct']:.3f}% 3-hop={st4['hb3_sw_pct']:.2f}% band={st4['band_p50']:.3f} sep={post4['med_sep']:.1f}", flush=True)

    print("\n================ STEP 2: PROPAGATE k=-004 -> k=-005 & VERIFY TOP-RIGHT ================", flush=True)
    X5_seed, V5_seed, n_exp5 = F6.expand_outer_rings_on_sheet(X4, V4, bank, n_rings=2, min_band=0.44)
    X5_pre, V5_pre, pre5 = P.extract_next_sheet_scale_inv_bp(X5_seed, V5_seed, -1, bank, guard_prev=True)
    X5_pre, V5_pre, on5 = F6.trim_exterior_air_and_keep_main_cc(X5_pre, V5_pre, bank, min_band=0.18)
    audit_m05_top_right(X5_pre, V5_pre, bank, "k=-005 BEFORE top-right check")

    # Check if top-right corner (r=30..105, c=245..W) still has a +Y jump (>= +0.45 wraps); if so, pull -Y!
    w45 = V5.check_cum_dphi_line(X5_pre, V5_pre, bank, [(45, c) for c in range(160, V5_pre.shape[1], 2)])
    w65 = V5.check_cum_dphi_line(X5_pre, V5_pre, bank, [(65, c) for c in range(160, V5_pre.shape[1], 2)])
    tr_jumps = [dp for rc, dp, _ in (w45 + w65) if rc[1] >= 250]
    if tr_jumps and max(tr_jumps) >= 0.45:
        print(f"  [k=-005] top-right +Y jump detected (max={max(tr_jumps):+.2f}) -> running surgical -Y pull!", flush=True)
        X5_try = V5.localized_scale_inv_bp_patch(
            X5_pre, V5_pre, bank,
            box=(0, 130, 215, V5_pre.shape[1]),
            pin_borders=(0, 14, 14, 0),
            s_min=-22.0, s_max=2.0,
            nudge_box=(0, 108, 248, V5_pre.shape[1]),
            nudge_cond="-Y", nudge_weight=0.65, tag="k-005_top_right_-Y"
        )
        audit_m05_top_right(X5_try, V5_pre, bank, "k=-005 AFTER top-right -Y pull")
        a_before = P.audit_1hop_and_3hop(X5_pre, V5_pre, bank)
        a_after = P.audit_1hop_and_3hop(X5_try, V5_pre, bank)
        if a_after["hb3_sw_pct"] <= a_before["hb3_sw_pct"] + 0.05:
            X5_pre = X5_try

    X5_h, b5 = BA.heal_bounds_pockets(X5_pre, V5_pre, X4, V4, -1, bank, allow_hb3_delta=-0.015, verbose=True)
    X5_h, V5_h, on5b = F6.trim_exterior_air_and_keep_main_cc(X5_h, V5_pre, bank, min_band=0.18)
    X5, V5_f, st5 = P.apply_exact_psd_slim(X5_h, V5_h, bank, tag="p9b_k-005_v6_trfix")
    post5 = BA.compute_inter_surface_bounds(X5, V5_f, X4, V4, -1, bank)
    rec5 = {
        **pre5, **st5, "expanded_ring_verts": int(n_exp5), "on_band_frac": float(on5b),
        "bounds_healed_skip": b5["healed_skip_pockets"], "bounds_healed_collapse": b5["healed_collapse_pockets"],
        "post_med_sep_vx": float(post5["med_sep"]), "post_skip_px": int(post5["skip_mask"].sum()),
        "post_skip_pockets": len(post5["skip_pockets"]), "post_collapse_px": int(post5["collapse_mask"].sum()),
        "post_collapse_pockets": len(post5["collapse_pockets"]),
    }
    F6.save_sheet_v6(-5, X5, V5_f, rec5, meta0, manifest)
    print(f"  ==> SAVED [k=-005] area={st5['area_cm2']:.2f} holes={st5['interior_holes']} flip={st5['flipped_quads']} "
          f"1-hop={st5['hb1_sw_pct']:.3f}% 3-hop={st5['hb3_sw_pct']:.2f}% band={st5['band_p50']:.3f} sep={post5['med_sep']:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-m45", action="store_true")
    ap.add_argument("--reprop-neg-to", type=int, default=-10, help="Force re-propagate -5 -> this k (e.g. -10)")
    ap.add_argument("--neg-deep-end", type=int, default=-95)
    ap.add_argument("--pos-deep-end", type=int, default=35)
    ap.add_argument("--max-ram-tiles", type=int, default=5500)
    args = ap.parse_args()

    cubes = [tuple(int(v) for v in c) for c in json.loads(P.CUBES_JSON.read_text())["cubes"]]
    bank = P.CompactFastV3Bank(cubes, side=P.SIDE, stride=P.STRIDE, max_ram=args.max_ram_tiles)
    _, _, meta0 = P.load_tifxyz(P.ORIG_META_DIR)
    manifest = F6.load_manifest()

    if args.fix_m45:
        fix_m04_and_m05(bank, meta0, manifest)
    if args.reprop_neg_to < -5:
        F6.march_direction(-5, args.reprop_neg_to, -1, bank, meta0, manifest, force=True)
    if args.pos_deep_end > 10:
        F6.march_direction(10, args.pos_deep_end, +1, bank, meta0, manifest, force=False)
    if args.neg_deep_end < args.reprop_neg_to:
        F6.march_direction(args.reprop_neg_to, args.neg_deep_end, -1, bank, meta0, manifest, force=False)


if __name__ == "__main__":
    main()
