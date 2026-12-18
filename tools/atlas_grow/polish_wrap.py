"""Step 2 (Optional): Polish a 5-vx Master Wrap Component before Multi-Wrap Propagation.

Supports any combination of:
  1. `--clip-z-min` / `--clip-z-max` & `--max-5vx-edge`: cleanly strips out-of-volume boundary streaks.
  2. `--patch-holes`: patches enclosed interior holes (size >= `--hole-min-cells` and <= `--hole-max-cells`)
     using `AtlasSurfaceModel`'s native `encode_cube()` + `decode_windings()`.
  3. `--unslant`: measures CT 4-fold crosshatch fiber angle and applies purely ON-SURFACE rigid
     in-plane rotation (zero normal drift!) — either across the whole sheet, OR only on a sub-lobe
     above/below `--split-row` (in 5-vx cells).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from common import (
    CTVolumeAdapter,
    EncodedCubeCache,
    add_common_io_args,
    load_atlas_model,
    measure_region_fiber_angle,
    render_preview_png,
    rotate_surface_in_plane,
    sample_enc_nearest_gpu,
    seal_flat_5vx_pinholes,
    wrap_model_thermal_governor,
    write_tifxyz,
)


def patch_interior_holes_native(
    vol: CTVolumeAdapter,
    model,
    P5: np.ndarray,
    V5: np.ndarray,
    w5: np.ndarray,
    *,
    device: str = "cuda",
    min_cells: int = 80,
    max_cells: int = 6000,
    rounds: int = 3,
    enc_cache: EncodedCubeCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patch enclosed interior holes in `[min_cells, max_cells]` using native `decode_windings()`."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import (
        _estimate_winding_from_overlap,
        _snap_anchor_to_same_winding,
        align_frame_to_normal,
        align_patch_uv_to_overlap,
        filter_patch_local_geometry,
        fit_local_frame_from_grid,
        keep_connected_component,
        make_blend_window,
        untangle_tangential_pinwheels,
    )

    H5, W5 = V5.shape
    lbl, nh = nd.label(~V5)
    bdr = set(np.unique(np.r_[lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    target_mask = np.zeros_like(V5)
    n_holes = 0
    for hid in range(1, nh + 1):
        if hid in bdr:
            continue
        hm = lbl == hid
        sz = int(hm.sum())
        if min_cells <= sz <= max_cells:
            target_mask |= hm
            n_holes += 1
    if not target_mask.any():
        print("No interior holes in size range to patch.", flush=True)
        return P5, V5, w5
    print(f"Patching {n_holes} interior hole(s) ({int(target_mask.sum()):,} 5-vx cells)...", flush=True)

    dev = torch.device(device)
    if enc_cache is None:
        enc_cache = EncodedCubeCache(model, vol, dev, cube_stride=112, vram_cubes=5, ram_cubes=14, min_ct_std=8.0)
    gf = int(model.fine_grid); half = gf // 2; side = int(model.cube_side)
    win = make_blend_window(gf, power=2.0, border_cells=1).astype(np.float64)
    pts_sum = np.where(V5[..., None], P5 * np.maximum(w5[..., None], 0.5), 0.0)
    w_sum = np.where(V5, np.maximum(w5, 0.5), 0.0)

    for rnd in range(rounds):
        cur_v = w_sum >= 0.05
        rem = target_mask & (~cur_v)
        if int(rem.sum()) < 10:
            break
        ring = nd.binary_dilation(rem, iterations=14) & cur_v
        rr, cc = np.where(ring)
        centers = sorted({(int(r // 14) * 14, int(c // 14) * 14) for r, c in zip(rr, cc)})
        centers = [
            (r, c)
            for (r, c) in centers
            if 12 <= r < H5 - 12
            and 12 <= c < W5 - 12
            and rem[max(0, r - 20) : min(H5, r + 21), max(0, c - 20) : min(W5, c + 21)].any()
        ]
        print(f"  [patch round {rnd + 1}/{rounds}] remaining={int(rem.sum())} cells, trying {len(centers)} tiles...", flush=True)
        filled_this = 0
        for rc, cc_ in centers:
            ra0, rb0 = max(0, rc - half), min(H5, rc + half + 1)
            ca0, cb0 = max(0, cc_ - half), min(W5, cc_ + half + 1)
            cur_v = w_sum >= 0.05
            cur_p = np.where(cur_v[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0)
            fit = fit_local_frame_from_grid(
                cur_p[ra0:rb0, ca0:cb0], cur_v[ra0:rb0, ca0:cb0], w_sum[ra0:rb0, ca0:cb0],
                (rc - ra0, cc_ - ca0), radius=12, max_center_dist=6,
            )
            if fit is None:
                continue
            anchor_glob, frame = fit
            c0_tup = enc_cache.cube_origin(anchor_glob)
            c0 = np.array(c0_tup, dtype=int)
            enc = enc_cache.get(c0_tup)
            if enc is None:
                continue
            ov_rr, ov_cc = np.where(cur_v[ra0:rb0, ca0:cb0])
            if len(ov_rr) < 20:
                continue
            ov_pts = cur_p[ra0:rb0, ca0:cb0][ov_rr, ov_cc] - c0[None, :]
            ov_d2 = ((ov_rr - (rc - ra0)) ** 2 + (ov_cc - (cc_ - ca0)) ** 2).astype(np.float32)
            w_est = _estimate_winding_from_overlap(enc, ov_pts, ov_d2, dev)
            if w_est is None:
                continue
            phi_t, emb_t = w_est
            anc_loc = _snap_anchor_to_same_winding(enc, (anchor_glob - c0).astype(np.float32), frame[2], phi_t, emb_t, dev)
            n_enc_a = sample_enc_nearest_gpu(enc["normal_zyx"], anc_loc, side)
            fr_al = align_frame_to_normal(frame, n_enc_a, blend=0.65, max_deg=55.0)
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
            v_loc = (torch.sigmoid(dec["valid_33"][0].float()).cpu().numpy() >= 0.40) & ((p_loc >= 6.0) & (p_loc <= side - 7.0)).all(axis=-1)
            v_loc = keep_connected_component(v_loc, None, (half, half))
            if int(v_loc.sum()) < 40:
                continue
            p_loc = untangle_tangential_pinwheels(p_loc, v_loc, n_iters=10)
            enc_n_grid = sample_enc_nearest_gpu(enc["normal_zyx"], p_loc, side)
            q_ctr = 0.25 * (p_loc[:-1, :-1] + p_loc[1:, :-1] + p_loc[:-1, 1:] + p_loc[1:, 1:])
            q_bp = sample_enc_nearest_gpu(enc["band_p"], q_ctr, side)
            v_loc = filter_patch_local_geometry(
                p_loc, v_loc, fr_al[2], max_edge=9.375, min_edge=1.5,
                enc_normals_zyx=enc_n_grid, min_enc_normal_cos=0.55, max_edge_normal_slope=0.56,
                quad_band_p=q_bp, min_quad_band_p=0.08,
            )
            v_loc = keep_connected_component(v_loc, None, (half, half))
            p_glob = p_loc + c0[None, None, :]

            pr0 = max(0, half - rc); pr1 = gf - max(0, (rc + half + 1) - H5)
            pc0 = max(0, half - cc_); pc1 = gf - max(0, (cc_ + half + 1) - W5)
            gr0 = rc - half + pr0; gr1 = rc - half + pr1
            gc0 = cc_ - half + pc0; gc1 = cc_ - half + pc1

            # Pad overlap buffer to square 49x49 so align_patch_uv_to_overlap handles edge tiles safely
            pk_full = np.zeros((gf, gf, 3), dtype=np.float64)
            vk_full = np.zeros((gf, gf), dtype=bool)
            vk_cur = cur_v[gr0:gr1, gc0:gc1]
            if vk_cur.any():
                pk_full[pr0:pr1, pc0:pc1] = cur_p[gr0:gr1, gc0:gc1]
                vk_full[pr0:pr1, pc0:pc1] = vk_cur
            ov_f = v_loc & vk_full
            if int(ov_f.sum()) < 24:
                continue
            err_n = np.abs(((p_glob[ov_f] - pk_full[ov_f]) * frame[2][None, :]).sum(axis=-1))
            if float(np.median(err_n)) > 2.5:
                continue
            p_glob, v_loc, _, _ = align_patch_uv_to_overlap(p_glob, v_loc, pk_full, vk_full, n_iters=5, ridge=15.0, max_disp=4.0)

            pg = p_glob[pr0:pr1, pc0:pc1]; vg = v_loc[pr0:pr1, pc0:pc1]; wg = win[pr0:pr1, pc0:pc1]
            hole_zone = nd.binary_dilation(target_mask[gr0:gr1, gc0:gc1], iterations=4)
            vg = vg & hole_zone
            if int(vg.sum()) < 5:
                continue
            w_eff = np.where(vg, wg, 0.0)
            pts_sum[gr0:gr1, gc0:gc1] += pg * w_eff[..., None]
            w_sum[gr0:gr1, gc0:gc1] += w_eff
            filled_this += 1
        print(f"    accepted {filled_this} native patch tiles", flush=True)
        if filled_this == 0:
            break

    Vn = w_sum >= 0.05
    Pn = np.where(Vn[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0)
    Pn, Vn, fh, _ = seal_flat_5vx_pinholes(Pn.astype(np.float32), Vn, max_cells=80, min_normal_cos=0.88)
    print(f"  Remaining target hole cells: {int((target_mask & (~Vn)).sum())} (+{fh} flat pinholes sealed)", flush=True)
    return Pn.astype(np.float64), Vn, w_sum.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Polish a 5-vx master wrap: Z-clip, native hole patch, and on-surface CT fiber un-slant.")
    add_common_io_args(ap)
    ap.add_argument("--in-npz", required=True, help="Input 5-vx .npz from grow_single_wrap.py")
    ap.add_argument("--out-npz", required=True, help="Output polished 5-vx .npz")
    ap.add_argument("--out-tifxyz", default=None, help="Optional output 20-vx VC3D tifxyz directory")
    ap.add_argument("--preview", default=None, help="Optional preview PNG path")

    ap.add_argument("--clip-z-min", type=float, default=None, help="Drop vertices below this Z coordinate")
    ap.add_argument("--clip-z-max", type=float, default=None, help="Drop vertices above this Z coordinate")
    ap.add_argument("--max-5vx-edge", type=float, default=14.0, help="Drop stretched 5-vx boundary edges above this length (0=disable)")
    ap.add_argument("--min-comp-cells", type=int, default=0, help="Drop disconnected components smaller than N 5-vx cells")

    ap.add_argument("--patch-holes", action="store_true", help="Patch interior holes using native decode_windings()")
    ap.add_argument("--hole-min-cells", type=int, default=80)
    ap.add_argument("--hole-max-cells", type=int, default=6000)

    ap.add_argument("--unslant", action="store_true", help="Apply purely on-surface CT fiber un-slanting")
    ap.add_argument("--split-row", type=int, default=None, help="Optional 5-vx row to split lobe for targeted un-slanting")
    ap.add_argument("--unslant-side", choices=["below", "above"], default="below", help="Which side of --split-row to un-slant")
    ap.add_argument("--unslant-deg", type=float, default=None, help="Explicit rotation angle (deg) instead of auto CT measurement")
    ap.add_argument("--unslant-min-deg", type=float, default=3.0, help="Only rotate when |measured angle| exceeds this threshold")
    args = ap.parse_args()

    d = np.load(args.in_npz)
    P5 = d["pts_zyx"].astype(np.float64)
    V5 = d["valid"].astype(bool)
    w5 = d["weights"].astype(np.float32) if "weights" in d else np.where(V5, 1.0, 0.0).astype(np.float32)
    seed_rc = d["seed_rc"].astype(np.int64) if "seed_rc" in d else None

    vol = CTVolumeAdapter(
        args.ct,
        zarr_level=args.zarr_level,
        z_min=args.z_min,
        z_max=args.z_max,
        cache_dir=args.ct_cache,
        io_sleep_s=args.io_sleep,
    )

    # 1. Optional Z & stretched-edge clipping
    if args.clip_z_min is not None:
        V5 &= P5[..., 0] >= args.clip_z_min
    if args.clip_z_max is not None:
        V5 &= P5[..., 0] <= args.clip_z_max
    if args.max_5vx_edge > 0:
        er = np.linalg.norm(P5[1:, :] - P5[:-1, :], axis=-1)
        ec = np.linalg.norm(P5[:, 1:] - P5[:, :-1], axis=-1)
        bad = np.zeros_like(V5)
        bad[:-1, :] |= (er > args.max_5vx_edge) & V5[:-1, :] & V5[1:, :]
        bad[1:, :] |= (er > args.max_5vx_edge) & V5[:-1, :] & V5[1:, :]
        bad[:, :-1] |= (ec > args.max_5vx_edge) & V5[:, :-1] & V5[:, 1:]
        bad[:, 1:] |= (ec > args.max_5vx_edge) & V5[:, :-1] & V5[:, 1:]
        V5 &= ~bad
    if args.min_comp_cells > 0:
        lbl, nc = nd.label(V5)
        if nc > 1:
            sz = np.bincount(lbl.ravel())[1:]
            V5 = np.isin(lbl, [i + 1 for i, s in enumerate(sz) if s >= args.min_comp_cells])

    # Trim bbox cleanly
    rs, cs = np.where(V5)
    r0, r1, c0, c1 = int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1
    P5, V5, w5 = P5[r0:r1, c0:c1], V5[r0:r1, c0:c1], w5[r0:r1, c0:c1]
    if seed_rc is not None:
        seed_rc = np.array([seed_rc[0] - r0, seed_rc[1] - c0], dtype=np.int64)

    # 2. Optional native hole patching
    if args.patch_holes:
        import torch

        model = load_atlas_model(
            checkpoint=args.checkpoint, device=args.device,
            vesuvius_src=args.vesuvius_src, dinovol_src=args.dinovol_src,
            compile_encoder=args.compile,
        )
        wrap_model_thermal_governor(model, rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to)
        enc_cache = EncodedCubeCache(
            model, vol, torch.device(args.device),
            cube_stride=args.cube_stride, vram_cubes=args.vram_cubes,
            ram_cubes=args.ram_cubes, disk_dir=args.enc_cache, min_ct_std=8.0,
        )
        P5, V5, w5 = patch_interior_holes_native(
            vol, model, P5, V5, w5, device=args.device,
            min_cells=args.hole_min_cells, max_cells=args.hole_max_cells,
            enc_cache=enc_cache,
        )
        enc_cache.flush()
        print(f"  [patch_holes] {enc_cache.stats_str()}", flush=True)

    # 3. Optional purely on-surface CT fiber un-slanting
    if args.unslant:
        H5, W5 = V5.shape
        if args.split_row is None:
            ang = args.unslant_deg
            if ang is None:
                ang, n_pts = measure_region_fiber_angle(vol, P5, V5, step=20)
                print(f"Whole-sheet CT fiber angle: {ang:+.2f} deg (n={n_pts})", flush=True)
            if abs(ang) >= args.unslant_min_deg:
                P5, V5 = rotate_surface_in_plane(P5, V5, ang)
                w5 = np.where(V5, 1.0, 0.0).astype(np.float32)
                seed_rc = None
                ang_a, n_a = measure_region_fiber_angle(vol, P5, V5, step=20)
                print(f"  Post-rotation CT fiber angle: {ang_a:+.2f} deg (n={n_a})", flush=True)
        else:
            sr = int(args.split_row) - r0
            if not (10 < sr < H5 - 10):
                raise ValueError(f"--split-row {args.split_row} (adjusted {sr}) outside valid range (10..{H5 - 10}).")
            sub_P = P5[sr:] if args.unslant_side == "below" else P5[:sr]
            sub_V = V5[sr:] if args.unslant_side == "below" else V5[:sr]
            ang = args.unslant_deg
            if ang is None:
                ang, n_pts = measure_region_fiber_angle(vol, sub_P, sub_V, step=16)
                print(f"Lobe ({args.unslant_side} r5={sr}) CT fiber angle: {ang:+.2f} deg (n={n_pts})", flush=True)
            if abs(ang) >= args.unslant_min_deg:
                P_lobe, V_lobe = rotate_surface_in_plane(sub_P, sub_V, ang)
                ang_a, n_a = measure_region_fiber_angle(vol, P_lobe, V_lobe, step=16)
                print(f"  Post-rotation lobe CT fiber angle: {ang_a:+.2f} deg (n={n_a})", flush=True)
                Hn, Wn = V_lobe.shape
                orig_c = float(np.where(sub_V)[1].mean())
                new_c = float(np.where(V_lobe)[1].mean())
                gap = 8
                if args.unslant_side == "below":
                    new_H = max(H5, sr + gap + Hn)
                    new_W = max(W5, Wn + 20)
                    c_off = max(0, min(new_W - Wn, int(round(orig_c - new_c))))
                    Pn = np.zeros((new_H, new_W, 3), np.float64)
                    Vn = np.zeros((new_H, new_W), bool)
                    wn = np.zeros((new_H, new_W), np.float32)
                    Pn[:sr, :W5] = P5[:sr]; Vn[:sr, :W5] = V5[:sr]; wn[:sr, :W5] = w5[:sr]
                    Pn[sr + gap : sr + gap + Hn, c_off : c_off + Wn] = P_lobe
                    Vn[sr + gap : sr + gap + Hn, c_off : c_off + Wn] = V_lobe
                    wn[sr + gap : sr + gap + Hn, c_off : c_off + Wn] = np.where(V_lobe, 1.0, 0.0)
                else:
                    rem_H = H5 - sr
                    new_H = Hn + gap + rem_H
                    new_W = max(W5, Wn + 20)
                    c_off = max(0, min(new_W - Wn, int(round(orig_c - new_c))))
                    Pn = np.zeros((new_H, new_W, 3), np.float64)
                    Vn = np.zeros((new_H, new_W), bool)
                    wn = np.zeros((new_H, new_W), np.float32)
                    Pn[0:Hn, c_off : c_off + Wn] = P_lobe
                    Vn[0:Hn, c_off : c_off + Wn] = V_lobe
                    wn[0:Hn, c_off : c_off + Wn] = np.where(V_lobe, 1.0, 0.0)
                    Pn[Hn + gap :, :W5] = P5[sr:]; Vn[Hn + gap :, :W5] = V5[sr:]; wn[Hn + gap :, :W5] = w5[sr:]
                P5, V5, w5 = Pn, Vn, wn

    out_npz = Path(args.out_npz).expanduser().resolve()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(pts_zyx=P5.astype(np.float32), valid=V5, weights=w5.astype(np.float32))
    if seed_rc is not None and 0 <= seed_rc[0] < V5.shape[0] and 0 <= seed_rc[1] < V5.shape[1]:
        save_kwargs["seed_rc"] = seed_rc
    np.savez(out_npz, **save_kwargs)
    print(f"Saved polished 5-vx canvas to {out_npz}: shape={V5.shape}, valid={int(V5.sum()):,}", flush=True)

    if args.out_tifxyz:
        Pc = P5[::4, ::4]; Vc = V5[::4, ::4]
        Xc = np.where(Vc[..., None], Pc[..., ::-1], np.nan)
        ar = np.where(Vc.any(axis=1))[0]; ac = np.where(Vc.any(axis=0))[0]
        Xc, Vc = Xc[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1], Vc[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
        write_tifxyz(Xc, Vc, args.out_tifxyz, voxel_um=args.voxel_um)
        if args.preview:
            render_preview_png(vol, Xc, Vc, args.preview, f"{Path(args.out_tifxyz).name} (polished)")


if __name__ == "__main__":
    main()
