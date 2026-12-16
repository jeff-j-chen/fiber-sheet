"""High-Confidence Native Atlas Edge Extender & Fiber-Locked Frontier Grower.

Extends internal & external edges (and bridges continuous inter-wrap gaps) on ANY single-wrap OR
multi-wrap VC3D `tifxyz` sheet while keeping 100% of original vertices bit-for-bit frozen!

Key capabilities:
  - Strict high-confidence native `AtlasSurfaceModel.decode_windings()` filtering (`val_p >= 0.42`,
    `|dPhi| <= 0.30`, `emb_cos >= 0.56`, `band_p >= 0.08`, `dn_med <= 2.2 vx`, `min_enc_normal_cos = 0.50`).
  - Simultaneous global `_SelfOverlapIndex` seeded with ALL vertices across ALL wraps so no wrap can
    double-encode itself or collide with an adjacent wrap, while genuinely continuous edges merge cleanly.
  - **Fiber-Direction Frame Locking** (`lock_frame_to_vertical_fiber`) steers `frame[0] = dP/dr` toward
    the verified vertical fiber axis to prevent corner-warping during aggressive growth.
  - Supports targeted ROI growth (`--row-range`, `--col-range`, `--pad-top/bot/left/right`) and surgical
    coarse-edge crease guarding (`--max-coarse-edge`).
"""
from __future__ import annotations

import argparse
import heapq
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from common import (
    CTVolumeAdapter,
    add_common_io_args,
    load_atlas_model,
    load_tifxyz,
    lock_frame_to_vertical_fiber,
    render_preview_png,
    seal_flat_5vx_pinholes,
    smooth_ct_resnap,
    upsample_coarse_to_5vx,
    wrap_model_thermal_governor,
    write_tifxyz,
)


def _sample_enc_trilinear(vol_t, pts_zyx: np.ndarray, c_shape: tuple[int, int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    D, H, W = c_shape
    p = torch.as_tensor(pts_zyx, dtype=torch.float32, device=vol_t.device)
    gx = 2.0 * p[:, 2] / (W - 1) - 1.0
    gy = 2.0 * p[:, 1] / (H - 1) - 1.0
    gz = 2.0 * p[:, 0] / (D - 1) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    out = F.grid_sample(vol_t.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, :, 0, 0, :].T.detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="High-confidence native Atlas edge extender with fiber-direction frame locking.")
    add_common_io_args(ap)
    ap.add_argument("--in-tifxyz", required=True, help="Input single-wrap or multi-wrap VC3D tifxyz (read-only)")
    ap.add_argument("--out-tifxyz", required=True, help="Output extended VC3D tifxyz")
    ap.add_argument("--max-tiles", type=int, default=400, help="Max accepted extension tiles (default: 400)")
    ap.add_argument("--stride", type=int, default=12, help="Tile stride in 5-vx cells (default: 12 = 60 vx)")
    ap.add_argument("--pad-top", type=int, default=16, help="Coarse-row padding above input sheet")
    ap.add_argument("--pad-bot", type=int, default=16, help="Coarse-row padding below input sheet")
    ap.add_argument("--pad-left", type=int, default=12, help="Coarse-col padding left of input sheet")
    ap.add_argument("--pad-right", type=int, default=12, help="Coarse-col padding right of input sheet")
    ap.add_argument("--row-range", type=int, nargs=2, default=None, metavar=("R0", "R1"), help="Optional target coarse row range (in input coords)")
    ap.add_argument("--col-range", type=int, nargs=2, default=None, metavar=("C0", "C1"), help="Optional target coarse col range (in input coords)")
    ap.add_argument("--val-thresh", type=float, default=0.42, help="Decoder valid sigmoid threshold (default: 0.42)")
    ap.add_argument("--max-dphi", type=float, default=0.30, help="Max |dPhi| same-wrap tolerance (default: 0.30)")
    ap.add_argument("--min-emb-cos", type=float, default=0.56, help="Min embedding cosine same-wrap lock (default: 0.56)")
    ap.add_argument("--max-dn-med", type=float, default=2.2, help="Max median overlap normal error in vx (default: 2.2)")
    ap.add_argument("--fiber-lock-blend", type=float, default=0.40, help="Vertical fiber-axis lock blend (0 = disabled, default: 0.40)")
    ap.add_argument("--max-coarse-edge", type=float, default=42.0, help="Surgical crease guard max coarse edge length in vx (default: 42.0)")
    ap.add_argument("--resnap", action="store_true", help="Apply gentle +-1.2 vx CT centerline re-snap to newly added vertices")
    ap.add_argument("--preview", default=None, help="Optional unwrapped CT preview PNG")
    args = ap.parse_args()

    import torch

    t0 = time.time()
    X0, V0, _ = load_tifxyz(args.in_tifxyz)
    H, W = V0.shape
    print(f"Loaded {args.in_tifxyz}: shape=({H}, {W}), valid={int(V0.sum()):,}", flush=True)

    P5_orig, V5_orig, pr5, pc5 = upsample_coarse_to_5vx(
        X0, V0, pad_top=args.pad_top, pad_bot=args.pad_bot, pad_left=args.pad_left, pad_right=args.pad_right
    )
    H5, W5 = V5_orig.shape
    pts_sum = np.where(V5_orig[..., None], P5_orig * 50.0, 0.0)
    w_sum = np.where(V5_orig, 50.0, 0.0)

    # Verified vertical fiber axis from existing sheet rows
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
    )
    therm = wrap_model_thermal_governor(model, rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to)
    dev = torch.device(args.device)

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

    on, on_ok = _grid_normals_np(P5_orig, V5_orig)
    ov_idx = _SelfOverlapIndex(merge_every=12)
    orr, occ = np.where(V5_orig & on_ok)
    ov_idx.add_vertices(
        P5_orig[orr, occ].astype(np.float32),
        np.stack([orr, occ], axis=-1).astype(np.float32),
        on[orr, occ].astype(np.float32),
    )
    print(f"Seeded global _SelfOverlapIndex with {len(orr):,} vertices.", flush=True)

    gf = int(model.fine_grid)
    half = gf // 2
    side = int(model.cube_side)
    win = make_blend_window(gf, power=2.0, border_cells=1).astype(np.float64)
    S = args.stride
    n_kr = (H5 - 1) // S + 1
    n_kc = (W5 - 1) // S + 1

    in_r0, in_r1 = pr5, pr5 + (H - 1) * 4 + 1
    in_c0, in_c1 = pc5, pc5 + (W - 1) * 4 + 1
    roi_r0 = pr5 + args.row_range[0] * 4 if args.row_range else half
    roi_r1 = pr5 + args.row_range[1] * 4 if args.row_range else H5 - half
    roi_c0 = pc5 + args.col_range[0] * 4 if args.col_range else half
    roi_c1 = pc5 + args.col_range[1] * 4 if args.col_range else W5 - half

    def tile_center(kr: int, kc: int) -> tuple[int, int]:
        return kr * S + (S // 2), kc * S + (S // 2)

    def tile_priority(kr: int, kc: int):
        rc, cc = tile_center(kr, kc)
        if not (max(half, roi_r0) <= rc < min(H5 - half, roi_r1) and max(half, roi_c0) <= cc < min(W5 - half, roi_c1)):
            return None
        sub_v = w_sum[rc - half : rc + half + 1, cc - half : cc + half + 1] >= 0.05
        n_val = int(sub_v.sum())
        n_emp = gf * gf - n_val
        if n_val < 180 or n_emp < 110:
            return None
        q_cnt = (
            int(sub_v[:half, :half].sum() >= 30)
            + int(sub_v[:half, half:].sum() >= 30)
            + int(sub_v[half:, :half].sum() >= 30)
            + int(sub_v[half:, half:].sum() >= 30)
        )
        inside = (in_r0 <= rc < in_r1) and (in_c0 <= cc < in_c1)
        tier = 0 if (inside and q_cnt >= 2) else (1 if inside else 2)
        return (tier, -q_cnt, abs(n_val - 1250))

    pq = []
    queued = set()
    accepted_set = set()
    attempted_cnt = Counter()
    reasons = Counter()
    for kr in range(n_kr):
        for kc in range(n_kc):
            pr = tile_priority(kr, kc)
            if pr is not None:
                heapq.heappush(pq, (pr, kr, kc))
                queued.add((kr, kc))
    print(f"Initial high-confidence frontier queue: {len(pq)} tiles", flush=True)

    att = 0
    acc = 0
    new_5vx = 0

    def run_tile(kr: int, kc: int):
        rc, cc = tile_center(kr, kc)
        ra0, rb0 = rc - half, rc + half + 1
        ca0, cb0 = cc - half, cc + half + 1
        cur_w = w_sum[ra0:rb0, ca0:cb0]
        cur_v = cur_w >= 0.05
        if int(cur_v.sum()) < 140:
            return False, "low_support", 0
        if int((~cur_v).sum()) < 35:
            return False, "already_full", 0

        cur_p = np.where(cur_v[..., None], pts_sum[ra0:rb0, ca0:cb0] / np.maximum(cur_w[..., None], 1e-8), 0.0)
        fit = fit_local_frame_from_grid(cur_p, cur_v, cur_w, (half, half), radius=12, max_center_dist=9)
        if fit is None:
            return False, "no_local_frame", 0
        anchor_glob, frame = fit
        if anchor_glob[0] < vol_ct.z_min + 32 or anchor_glob[0] > vol_ct.z_max - 32:
            return False, "out_of_z", 0

        c0 = np.rint(anchor_glob).astype(int) - side // 2
        ct_np = vol_ct[c0[0] : c0[0] + side, c0[1] : c0[1] + side, c0[2] : c0[2] + side]
        if ct_np.shape != (side, side, side) or float(ct_np.std()) < 8.5:
            return False, "empty_ct", 0

        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
            enc = model.encode_cube(torch.from_numpy(ct_np).to(dev, dtype=torch.float32)[None])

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
        ai = np.clip(np.rint(anc_loc).astype(int), 0, side - 1)
        enc_n_vol = enc["normal_zyx"][0].float().cpu().numpy()
        enc_bp_vol = enc["band_p"][0, 0].float().cpu().numpy()
        fr_al = align_frame_to_normal(frame, enc_n_vol[:, ai[0], ai[1], ai[2]], blend=0.72, max_deg=60.0)
        if args.fiber_lock_blend > 0:
            fr_al = lock_frame_to_vertical_fiber(fr_al, v_ref_zyx, blend=args.fiber_lock_blend)

        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
            dec = model.decode_windings(
                enc,
                torch.zeros(1, dtype=torch.long, device=dev),
                torch.tensor(anc_loc[None], dtype=torch.float32, device=dev),
                torch.tensor(fr_al[None], dtype=torch.float32, device=dev),
                phi_m=phi_t.view(1),
                emb_m=emb_t.view(1, -1),
            )

        p_loc = dec["pts_33"][0].float().cpu().numpy()
        val_p = torch.sigmoid(dec["valid_33"][0].float()).cpu().numpy()
        v_loc = (val_p >= args.val_thresh) & ((p_loc >= 6.0) & (p_loc <= side - 7.0)).all(axis=-1)
        if int(v_loc.sum()) < 45:
            return False, "too_few_valid", 0

        v_pts = p_loc[v_loc]
        ph_v = _sample_enc_trilinear(enc["phase"], v_pts, (side, side, side))[:, 0]
        bp_v = _sample_enc_trilinear(enc["band_p"], v_pts, (side, side, side))[:, 0]
        em_v = _sample_enc_trilinear(enc["embedding"], v_pts, (side, side, side))
        em_v /= np.maximum(np.linalg.norm(em_v, axis=-1, keepdims=True), 1e-6)
        ok_w = (np.abs(ph_v - phi_val) <= args.max_dphi) & ((em_v @ emb_np) >= args.min_emb_cos) & (bp_v >= 0.08)
        v_new = np.zeros_like(v_loc)
        v_new[v_loc] = ok_w
        v_loc = keep_connected_component(v_new, cur_v, (half, half))
        if int(v_loc.sum()) < 45:
            return False, "winding_filtered", 0

        p_loc = untangle_tangential_pinwheels(p_loc, v_loc, n_iters=10)
        pi = np.clip(np.rint(p_loc).astype(int), 0, side - 1)
        enc_n_grid = np.moveaxis(enc_n_vol[:, pi[..., 0], pi[..., 1], pi[..., 2]], 0, -1)
        q_ctr = 0.25 * (p_loc[:-1, :-1] + p_loc[1:, :-1] + p_loc[:-1, 1:] + p_loc[1:, 1:])
        qi = np.clip(np.rint(q_ctr).astype(int), 0, side - 1)
        q_bp = enc_bp_vol[qi[..., 0], qi[..., 1], qi[..., 2]]
        v_loc = filter_patch_local_geometry(
            p_loc, v_loc, fr_al[2],
            max_edge=9.375, min_edge=1.5,
            enc_normals_zyx=enc_n_grid, min_enc_normal_cos=0.50, max_edge_normal_slope=0.56,
            quad_band_p=q_bp, min_quad_band_p=0.08,
        )
        v_loc = keep_connected_component(v_loc, cur_v, (half, half))
        if int(v_loc.sum()) < 45:
            return False, "geom_filtered", 0

        p_glob = p_loc + c0[None, None, :]
        p_glob, v_loc, _, _ = align_patch_uv_to_overlap(p_glob, v_loc, cur_p, cur_v, n_iters=5, ridge=20.0, max_disp=4.0)
        v_loc = keep_connected_component(v_loc, cur_v, (half, half))

        ov = v_loc & cur_v
        if int(ov.sum()) < 36:
            return False, "low_overlap", 0
        diff = p_glob[ov] - cur_p[ov]
        d3 = np.linalg.norm(diff, axis=-1)
        dn = np.abs(diff @ fr_al[2])
        if float(np.median(dn)) > args.max_dn_med or float(np.percentile(dn, 95)) > 4.8 or float(np.median(d3)) > 11.0:
            return False, "ov_err", 0

        new_m = v_loc & (~cur_v)
        if int(new_m.sum()) < 20:
            return False, "no_new_area", 0

        p_nrm, _ = _grid_normals_np(p_glob, v_loc)
        nr_, nc_ = np.where(new_m)
        q_pts = p_glob[nr_, nc_].astype(np.float32)
        q_rc = np.stack([ra0 + nr_, ca0 + nc_], axis=-1).astype(np.float32)
        q_n = p_nrm[nr_, nc_].astype(np.float32)
        hit_s, hit_w, _, _, _, _ = ov_idx.query_nonlocal_collisions(
            q_pts, q_rc, q_n,
            dist_thresh_vx=9.0, min_grid_dist=5.0,
            check_two_wrap=True, two_wrap_max_dist_vx=18.0, two_wrap_min_normal_vx=4.5,
            two_wrap_min_grid_dist=5.0, two_wrap_max_grid_dist=35.0, spacing=5.0,
            return_wrap_ref_pts=True,
        )
        bad_c = hit_s | hit_w
        if bad_c.any():
            new_m[nr_[bad_c], nc_[bad_c]] = False
            v_loc[nr_[bad_c], nc_[bad_c]] = False
            v_loc = keep_connected_component(v_loc, cur_v, (half, half))
            new_m = v_loc & (~cur_v)
            if int(new_m.sum()) < 20:
                return False, "self_overlap", 0

        w_add = np.where(v_loc & (~V5_orig[ra0:rb0, ca0:cb0]), win, 0.0)
        pts_sum[ra0:rb0, ca0:cb0] += w_add[..., None] * p_glob
        w_sum[ra0:rb0, ca0:cb0] += w_add

        nr2, nc2 = np.where(new_m)
        if len(nr2):
            ov_idx.add_vertices(
                p_glob[nr2, nc2].astype(np.float32),
                np.stack([ra0 + nr2, ca0 + nc2], axis=-1).astype(np.float32),
                p_nrm[nr2, nc2].astype(np.float32),
            )
        return True, "ok", int(len(nr2))

    while pq and acc < args.max_tiles:
        _, kr, kc = heapq.heappop(pq)
        queued.discard((kr, kc))
        if (kr, kc) in accepted_set or attempted_cnt[(kr, kc)] >= 1:
            continue
        att += 1
        attempted_cnt[(kr, kc)] += 1
        ok, reason, n_new = run_tile(kr, kc)
        reasons[reason] += 1
        if ok:
            acc += 1
            accepted_set.add((kr, kc))
            new_5vx += n_new
            for dkr in (-2, -1, 0, 1, 2):
                for dkc in (-2, -1, 0, 1, 2):
                    nk = (kr + dkr, kc + dkc)
                    if nk not in accepted_set and nk not in queued and attempted_cnt[nk] < 1:
                        pr = tile_priority(*nk)
                        if pr is not None:
                            heapq.heappush(pq, (pr, nk[0], nk[1]))
                            queued.add(nk)
        if att % 30 == 0 or not pq or acc == args.max_tiles:
            el = time.time() - t0
            print(
                f"  [extend] att={att} acc={acc}/{args.max_tiles} pq={len(pq)} new_5vx=+{new_5vx:,} "
                f"({att / max(el, 1):.2f}/s, {el:.0f}s) | src={vol_ct.source_reads} disk={vol_ct.disk_hits} "
                f"pauses={therm['pauses']} | top={reasons.most_common(4)}",
                flush=True,
            )

    V5_new = (w_sum >= 0.05) & (~V5_orig)
    P5_fin = np.where(
        V5_orig[..., None], P5_orig, np.where(V5_new[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0)
    )
    V5_fin = V5_orig | V5_new
    P5_fin, V5_fin, _, _ = seal_flat_5vx_pinholes(P5_fin.astype(np.float32), V5_fin, max_cells=64)

    Hp = H + args.pad_top + args.pad_bot
    Wp = W + args.pad_left + args.pad_right
    X_out = np.full((Hp, Wp, 3), np.nan, dtype=np.float64)
    V_out = np.zeros((Hp, Wp), dtype=bool)
    G_out = np.zeros((Hp, Wp), dtype=np.uint16)

    X_c = P5_fin[::4, ::4, ::-1].astype(np.float64)
    V_c = V5_fin[::4, ::4]
    X_out[V_c] = X_c[V_c]
    V_out |= V_c
    G_out[V_c] = 2

    # Restore original vertices 100% bit-for-bit frozen
    pt, pl = args.pad_top, args.pad_left
    orig_mask = np.zeros_like(V_out)
    orig_mask[pt : pt + H, pl : pl + W] = V0
    X_out[pt : pt + H, pl : pl + W] = np.where(V0[..., None], X0, X_out[pt : pt + H, pl : pl + W])
    V_out[pt : pt + H, pl : pl + W] |= V0
    G_out[orig_mask] = 1

    # Surgical coarse-edge crease guard (never drop original vertices!)
    for _ in range(4):
        er = V_out[1:, :] & V_out[:-1, :] & (np.linalg.norm(X_out[1:, :] - X_out[:-1, :], axis=-1) > args.max_coarse_edge)
        ec = V_out[:, 1:] & V_out[:, :-1] & (np.linalg.norm(X_out[:, 1:] - X_out[:, :-1], axis=-1) > args.max_coarse_edge)
        bad = np.zeros_like(V_out)
        bad[1:, :] |= er; bad[:-1, :] |= er
        bad[:, 1:] |= ec; bad[:, :-1] |= ec
        drop = bad & (~orig_mask)
        if not drop.any():
            break
        V_out[drop] = False
        X_out[drop] = np.nan
        G_out[drop] = 0

    added = V_out & (~orig_mask)
    if args.resnap and added.any():
        X_out, med_sh = smooth_ct_resnap(vol_ct, X_out, V_out, mask=added, max_shift=1.2, smooth_sigma=1.5)
        print(f"  Resnapped +{int(added.sum()):,} new verts (med shift={med_sh:.2f} vx)", flush=True)

    ar = np.where(V_out.any(axis=1))[0]
    ac = np.where(V_out.any(axis=0))[0]
    X_out = X_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_out = V_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    G_out = G_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]

    print(f"Total added high-confidence vertices: +{int(added.sum()):,} (total={int(V_out.sum()):,})", flush=True)
    write_tifxyz(X_out, V_out, args.out_tifxyz, gen=G_out, voxel_um=args.voxel_um)
    if args.preview:
        render_preview_png(vol_ct, X_out, V_out, args.preview, f"{Path(args.out_tifxyz).name} (+{int(added.sum()):,} verts)")


if __name__ == "__main__":
    main()
