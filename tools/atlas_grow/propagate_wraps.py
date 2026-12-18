"""Step 3: Native Multi-Sheet Concentric Wrap Propagator using AtlasSurfaceModel.decode_windings().

Given a verified 5.0-vx master wrap (`.npz` from `grow_single_wrap.py` or `polish_wrap.py`), steps
over the master wrap's tile lattice and decodes ALL requested concentric wraps (e.g. `-2 -1 0 1`)
SIMULTANEOUSLY in ONE `encode_cube()` + ONE batched multi-sheet `decode_windings()` call per tile,
harnessing `AtlasSurfaceModel`'s built-in `_CrossSheetAttnBlock`!

Includes strict pairwise non-crossing guards across ALL active wraps (not just against master k=0)
so adjacent sibling wraps (e.g. k=-2 and k=-1) cannot double-encode the same lamina.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from common import (
    CTVolumeAdapter,
    EncodedCubeCache,
    add_common_io_args,
    load_atlas_model,
    load_tifxyz,
    sample_enc_nearest_gpu,
    sample_enc_trilinear,
    seal_flat_5vx_pinholes,
    upsample_coarse_to_5vx,
    wrap_model_thermal_governor,
    write_tifxyz,
)


def build_greedy_fill_tiles(
    v0_coarse: np.ndarray,
    covered_list: list[np.ndarray],
    *,
    r_eff: int = 4,
    min_gain: int = 6,
) -> list[tuple[int, int, int]]:
    """Greedy set-cover over coarse pixels uncovered in ANY sibling wrap -> eliminates stride checkerboards!"""
    H, W = v0_coarse.shape
    unc = np.zeros_like(v0_coarse)
    for vc in covered_list:
        unc |= v0_coarse & (~vc)
    tiles: list[tuple[int, int, int]] = []
    k_sz = 2 * r_eff + 1
    ker = np.ones((k_sz, k_sz), dtype=np.int32)
    while True:
        gain = nd.convolve(unc.astype(np.int32), ker, mode="constant", cval=0)
        gain[~v0_coarse] = 0
        best_g = int(gain.max())
        if best_g < min_gain:
            break
        br, bc = np.unravel_index(int(np.argmax(gain)), gain.shape)
        tiles.append((-best_g, int(br) * 4, int(bc) * 4))
        unc[max(0, br - r_eff) : min(H, br + r_eff + 1), max(0, bc - r_eff) : min(W, bc + r_eff + 1)] = False
    print(f"  Greedy set-cover selected {len(tiles)} fill tiles (remaining uncovered coarse px={int(unc.sum())})", flush=True)
    return tiles


def find_concentric_peaks(
    enc: dict,
    anchor0_loc: np.ndarray,
    n_zyx: np.ndarray,
    phi0: float,
    emb0: np.ndarray,
    offsets: list[int],
    side: int = 192,
) -> dict[int, tuple[np.ndarray, float, np.ndarray]]:
    """Trace normal ray (`+-84 vx`) through `enc['band_p', 'phase', 'embedding']` to locate concentric sibling wraps."""
    c_shape = (side, side, side)
    ray_lim = min(84.0, 0.5 * side - 10.0)
    ts = np.arange(-ray_lim, ray_lim + 0.5, 0.5, dtype=np.float32)
    ray = anchor0_loc[None, :] + ts[:, None] * n_zyx[None, :]
    in_b = ((ray >= 8.0) & (ray <= side - 9.0)).all(axis=-1)
    if int(in_b.sum()) < 20:
        return {}
    ts = ts[in_b]; ray = ray[in_b]
    bp = sample_enc_trilinear(enc["band_p"], ray, c_shape)[:, 0]
    ph = sample_enc_trilinear(enc["phase"], ray, c_shape)[:, 0]
    em = sample_enc_trilinear(enc["embedding"], ray, c_shape)
    em /= np.maximum(np.linalg.norm(em, axis=-1, keepdims=True), 1e-6)

    bps = nd.gaussian_filter1d(bp, 1.5)
    peaks = []
    for i in range(2, len(bps) - 2):
        if bps[i] >= 0.18 and bps[i] >= bps[i - 1] and bps[i] > bps[i + 1]:
            if not peaks or (ts[i] - ts[peaks[-1]]) >= 6.5:
                peaks.append(i)
            elif bps[i] > bps[peaks[-1]]:
                peaks[-1] = i
    if not peaks:
        return {}

    p_idx = np.array(peaks, dtype=int)
    best0 = int(np.argmin(np.abs(ts[p_idx])))
    if abs(ts[p_idx[best0]]) > 7.5:
        return {}

    found: dict[int, tuple[np.ndarray, float, np.ndarray]] = {
        0: (anchor0_loc.astype(np.float32), float(phi0), emb0.astype(np.float32))
    }

    for direction in (+1, -1):
        cur_p_pos = best0
        cur_k = 0
        max_steps = max([abs(o) for o in offsets if o * direction > 0], default=0)
        for _ in range(max_steps):
            prev_i = p_idx[cur_p_pos]
            cand = None
            j = cur_p_pos + direction
            while 0 <= j < len(p_idx):
                ni = p_idx[j]
                dt = abs(ts[ni] - ts[prev_i])
                if dt > 24.0:
                    break
                if dt >= 7.0:
                    cos_prev = float(np.dot(em[ni], em[prev_i]))
                    dphi = abs(float(ph[ni] - ph[prev_i]))
                    if cos_prev < 0.45 and 0.45 <= dphi <= 1.55:
                        cand = j
                        break
                j += direction
            if cand is None:
                break
            cur_p_pos = cand
            cur_k += direction
            if cur_k in offsets:
                ni = p_idx[cur_p_pos]
                found[cur_k] = (ray[ni].astype(np.float32), float(ph[ni]), em[ni].astype(np.float32))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Propagate concentric sibling wraps via native multi-sheet decode_windings().")
    add_common_io_args(ap)
    ap.add_argument("--master-npz", default=None, help="Verified 5-vx master wrap .npz (wrap k=0)")
    ap.add_argument("--from-tifxyz", default=None, help="Alternative: verified 20-vx VC3D tifxyz sheet (upsampled 4x to exact-footprint 5-vx canvas)")
    ap.add_argument("--save-dir", required=True, help="Output directory for sibling 5-vx .npz files (wrap_k+0, wrap_k-1, ...)")
    ap.add_argument("--offsets", type=int, nargs="+", default=[-2, -1, 0, 1], help="Integer wrap offsets along +normal (must include 0)")
    ap.add_argument("--stride", type=int, default=20, help="Tile stride in 5-vx cells (default: 20 = 100 vx)")
    ap.add_argument("--warm-start-fill", action="store_true", help="Warm-start from existing wrap_k*_5vx.npz in --save-dir and run greedy set-cover over missing pixels")
    ap.add_argument("--ckpt-path", default=None, help="Optional periodic checkpoint .npz path (saved every --ckpt-every tiles)")
    ap.add_argument("--ckpt-every", type=int, default=150, help="Checkpoint interval in tiles when --ckpt-path is set (default: 150)")
    ap.add_argument("--resume-ckpt", action="store_true", help="Resume directly from --ckpt-path and run greedy set-cover on remaining uncovered pixels")
    ap.add_argument("--umbilicus-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Optional scroll umbilicus point so +normal always points radially outward")
    ap.add_argument("--export-dir", default=None, help="Optional VC3D patches directory to also export each individual sibling tifxyz")
    ap.add_argument("--out-prefix", default="wrap_", help="Prefix for per-wrap tifxyz folders when --export-dir is given")
    ap.add_argument("--min-wrap-sep-vx", type=float, default=5.5, help="Minimum 3D separation between adjacent wraps (voxels)")
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args()

    import torch

    if args.master_npz:
        d = np.load(args.master_npz)
        P0 = d["pts_zyx"].astype(np.float64)
        V0 = d["valid"].astype(bool)
        w0_grid = d["weights"].astype(np.float64) if "weights" in d else np.where(V0, 1.0, 0.0)
        if "seed_rc" in d:
            sr, sc = int(d["seed_rc"][0]), int(d["seed_rc"][1])
        else:
            rr0, cc0 = np.where(V0)
            sr, sc = int(round(rr0.mean())), int(round(cc0.mean()))
    elif args.from_tifxyz:
        X_in, V_in, _ = load_tifxyz(args.from_tifxyz)
        P0, V0, _, _ = upsample_coarse_to_5vx(X_in, V_in)
        w0_grid = np.where(V0, 1.0, 0.0)
        rr0, cc0 = np.where(V0)
        sr, sc = int(round(rr0.mean())), int(round(cc0.mean()))
    else:
        raise SystemExit("ERROR: Provide either `--master-npz` or `--from-tifxyz`.")

    H5, W5 = V0.shape
    offsets = sorted(set(args.offsets))
    if 0 not in offsets:
        raise SystemExit("ERROR: `0` (master wrap) must be included in `--offsets`.")
    siblings = [k for k in offsets if k != 0]

    pts_sum = {k: np.zeros((H5, W5, 3), dtype=np.float64) for k in siblings}
    w_sum = {k: np.zeros((H5, W5), dtype=np.float64) for k in siblings}
    acc_cnt = {k: 0 for k in siblings}

    save_dir = Path(args.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.resume_ckpt and args.ckpt_path and os.path.isfile(args.ckpt_path):
        ck = np.load(args.ckpt_path)
        for k in siblings:
            pts_sum[k] = ck[f"pts_{k:+d}"].astype(np.float64)
            w_sum[k] = ck[f"w_{k:+d}"].astype(np.float64)
            acc_cnt[k] = int(ck[f"acc_{k:+d}"])
        cov = [(w_sum[k][::4, ::4] >= 0.05) & V0[::4, ::4] for k in siblings]
        print(f"Resumed directly from {args.ckpt_path} (accepted={acc_cnt})", flush=True)
        tile_coords = build_greedy_fill_tiles(V0[::4, ::4], cov)
    elif args.warm_start_fill:
        cov = []
        for k in siblings:
            fp = save_dir / f"wrap_k{k:+d}_5vx.npz"
            if fp.is_file():
                dk = np.load(fp)
                pk5, vk5 = dk["pts_zyx"].astype(np.float64), dk["valid"].astype(bool) & V0
                pts_sum[k] = np.where(vk5[..., None], pk5 * 1.5, 0.0)
                w_sum[k] = np.where(vk5, 1.5, 0.0)
                cov.append(vk5[::4, ::4])
                print(f"  Warm-started k={k:+d} from {fp.name}: {int(vk5.sum()):,} 5-vx cells", flush=True)
            else:
                cov.append(np.zeros_like(V0[::4, ::4]))
        tile_coords = build_greedy_fill_tiles(V0[::4, ::4], cov)
    else:
        S = args.stride
        tile_coords = []
        for r in range(sr % S, H5, S):
            for c in range(sc % S, W5, S):
                if V0[r, c]:
                    ra, rb = max(0, r - 12), min(H5, r + 13)
                    ca, cb = max(0, c - 12), min(W5, c + 13)
                    if int(V0[ra:rb, ca:cb].sum()) >= 60:
                        tile_coords.append(((r - sr) ** 2 + (c - sc) ** 2, r, c))
        tile_coords.sort()
    print(f"Master wrap {V0.shape} (valid={int(V0.sum()):,}) -> {len(tile_coords)} multi-sheet tiles for offsets={offsets}", flush=True)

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
    therm = wrap_model_thermal_governor(model, rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to)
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

    gf = int(model.fine_grid); half = gf // 2; side = int(model.cube_side)
    win = make_blend_window(gf, power=2.0, border_cells=1).astype(np.float64)

    # Process siblings outward from master (k = -1, +1 before -2, +2) so pairwise collision checks catch overlaps cleanly
    sib_order = sorted(siblings, key=lambda k: (abs(k), k))
    umb_xyz = np.asarray(args.umbilicus_xyz, dtype=np.float32) if args.umbilicus_xyz is not None else None

    # Cube-grouped spatial ordering: group tiles sharing the same 3D lattice cube so each 192^3 cube
    # is encoded ONCE and all overlapping tiles & concentric wraps inside it decode from hot VRAM!
    if args.cube_stride > 0 and tile_coords:
        grouped_tiles = []
        for prio, rc, cc in tile_coords:
            c0_k = enc_cache.cube_origin(P0[rc, cc])
            grouped_tiles.append((c0_k, prio, rc, cc))
        grouped_tiles.sort(key=lambda x: (x[0][0], x[0][1], x[0][2], x[1]))
        n_uniq_cubes = len({x[0] for x in grouped_tiles})
        print(
            f"Cube-grouped scheduler: {len(grouped_tiles)} tiles -> {n_uniq_cubes} unique 192^3 cubes "
            f"(cube_stride={args.cube_stride} vx, {len(grouped_tiles)/max(n_uniq_cubes,1):.2f} tiles/cube)",
            flush=True,
        )
        tile_coords = [(prio, rc, cc) for _, prio, rc, cc in grouped_tiles]
        tile_c0s = [c0_k for c0_k, _, _, _ in grouped_tiles]
    else:
        tile_c0s = [None] * len(tile_coords)

    t0 = time.time()
    for ti, (_, rc, cc) in enumerate(tile_coords):
        # Background prefetch of next distinct cube's CT chunks while GPU encodes/decodes current tile
        if ti + 1 < len(tile_c0s) and tile_c0s[ti + 1] is not None and tile_c0s[ti + 1] != tile_c0s[ti]:
            if not enc_cache.is_warm(tile_c0s[ti + 1]):
                vol_ct.prefetch_cube(tile_c0s[ti + 1], side=side)
        ra0, rb0 = max(0, rc - half), min(H5, rc + half + 1)
        ca0, cb0 = max(0, cc - half), min(W5, cc + half + 1)
        fit = fit_local_frame_from_grid(
            P0[ra0:rb0, ca0:cb0], V0[ra0:rb0, ca0:cb0], w0_grid[ra0:rb0, ca0:cb0],
            (rc - ra0, cc - ca0), radius=10, max_center_dist=4,
        )
        if fit is None:
            continue
        anchor_glob, frame = fit
        c0_tup = enc_cache.cube_origin(anchor_glob)
        c0 = np.array(c0_tup, dtype=int)
        enc = enc_cache.get(c0_tup)
        if enc is None:
            continue

        ov0_rr, ov0_cc = np.where(V0[ra0:rb0, ca0:cb0])
        if len(ov0_rr) < 20:
            continue
        ov0_pts = P0[ra0:rb0, ca0:cb0][ov0_rr, ov0_cc] - c0[None, :]
        ov0_d2 = ((ov0_rr - (rc - ra0)) ** 2 + (ov0_cc - (cc - ca0)) ** 2).astype(np.float32)
        w_est0 = _estimate_winding_from_overlap(enc, ov0_pts, ov0_d2, dev)
        if w_est0 is None:
            continue
        phi0_t, emb0_t = w_est0
        phi0 = float(phi0_t.item())
        emb0 = emb0_t.detach().float().cpu().numpy().reshape(-1)
        anchor0_loc = (anchor_glob - c0).astype(np.float32)

        n_ray = frame[2].copy()
        if umb_xyz is not None:
            rad_zyx = np.array([0.0, float(anchor_glob[1]) - float(umb_xyz[1]), float(anchor_glob[2]) - float(umb_xyz[0])], dtype=np.float32)
            rn = float(np.linalg.norm(rad_zyx))
            if rn > 1e-3 and float(np.dot(n_ray, rad_zyx / rn)) < 0.0:
                n_ray = -n_ray
        peaks = find_concentric_peaks(enc, anchor0_loc, n_ray, phi0, emb0, offsets, side=side)

        batch_ks = [0]
        batch_anchors = [anchor0_loc]
        batch_frames = [frame.copy()]
        batch_phis = [phi0]
        batch_embs = [emb0]

        def _is_distinct_from_batch(ph_c: float, em_c: np.ndarray) -> bool:
            for ph_prev, em_prev in zip(batch_phis, batch_embs):
                if abs(ph_c - ph_prev) < 0.45 or float(np.dot(em_c, em_prev)) >= 0.50:
                    return False
            return True

        for k in sib_order:
            added = False
            wk_sub = w_sum[k][ra0:rb0, ca0:cb0]
            vk_sub = wk_sub >= 0.05
            if int(vk_sub.sum()) >= 30:
                pk_sub = np.where(vk_sub[..., None], pts_sum[k][ra0:rb0, ca0:cb0] / np.maximum(wk_sub[..., None], 1e-8), 0.0)
                ovk_rr, ovk_cc = np.where(vk_sub)
                ovk_pts = pk_sub[ovk_rr, ovk_cc] - c0[None, :]
                ovk_d2 = ((ovk_rr - (rc - ra0)) ** 2 + (ovk_cc - (cc - ca0)) ** 2).astype(np.float32)
                wk_est = _estimate_winding_from_overlap(enc, ovk_pts, ovk_d2, dev)
                if wk_est is not None:
                    ph_k_t, em_k_t = wk_est
                    ph_k = float(ph_k_t.item())
                    em_k = em_k_t.detach().float().cpu().numpy().reshape(-1)
                    if _is_distinct_from_batch(ph_k, em_k):
                        if vk_sub[rc - ra0, cc - ca0]:
                            a_k = (pk_sub[rc - ra0, cc - ca0] - c0).astype(np.float32)
                        elif k in peaks:
                            a_k = peaks[k][0]
                        else:
                            in_k = ((ovk_pts >= 6.0) & (ovk_pts <= side - 7.0)).all(axis=-1)
                            a_k = ovk_pts[in_k].mean(axis=0).astype(np.float32) if in_k.any() else None
                        if a_k is not None:
                            a_k = _snap_anchor_to_same_winding(enc, a_k, frame[2], ph_k_t, em_k_t, dev)
                            n_ak = sample_enc_nearest_gpu(enc["normal_zyx"], a_k, side)
                            fr_k = align_frame_to_normal(frame, n_ak, blend=0.65, max_deg=55.0)
                            batch_ks.append(k); batch_anchors.append(a_k); batch_frames.append(fr_k)
                            batch_phis.append(ph_k); batch_embs.append(em_k)
                            added = True
            if not added and k in peaks:
                a_k, ph_k, em_k = peaks[k]
                if _is_distinct_from_batch(ph_k, em_k):
                    n_ak = sample_enc_nearest_gpu(enc["normal_zyx"], a_k, side)
                    fr_k = align_frame_to_normal(frame, n_ak, blend=0.65, max_deg=55.0)
                    batch_ks.append(k); batch_anchors.append(a_k); batch_frames.append(fr_k)
                    batch_phis.append(ph_k); batch_embs.append(em_k)

        if len(batch_ks) <= 1:
            continue

        M = len(batch_ks)
        cube_idx = torch.zeros(M, dtype=torch.long, device=dev)
        anc_t = torch.from_numpy(np.stack(batch_anchors).astype(np.float32)).to(dev)
        fr_t = torch.from_numpy(np.stack(batch_frames).astype(np.float32)).to(dev)
        phi_t = torch.tensor(batch_phis, dtype=torch.float32, device=dev)
        emb_t = torch.from_numpy(np.stack(batch_embs).astype(np.float32)).to(dev)

        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
            dec = model.decode_windings(enc, cube_idx, anc_t, fr_t, phi_m=phi_t, emb_m=emb_t)

        pts_batch = dec["pts_33"].float().cpu().numpy()
        val_batch = torch.sigmoid(dec["valid_33"].float()).cpu().numpy()

        pr0 = max(0, half - rc); pr1 = gf - max(0, (rc + half + 1) - H5)
        pc0 = max(0, half - cc); pc1 = gf - max(0, (cc + half + 1) - W5)
        gr0 = rc - half + pr0; gr1 = rc - half + pr1
        gc0 = cc - half + pc0; gc1 = cc - half + pc1

        for bi in range(1, M):
            k = batch_ks[bi]
            p_loc = pts_batch[bi]
            v_loc = (val_batch[bi] >= 0.40) & ((p_loc >= 6.0) & (p_loc <= side - 7.0)).all(axis=-1)
            if int(v_loc.sum()) < 40:
                continue

            v_pts = p_loc[v_loc]
            ph_v = sample_enc_trilinear(enc["phase"], v_pts, (side, side, side))[:, 0]
            bp_v = sample_enc_trilinear(enc["band_p"], v_pts, (side, side, side))[:, 0]
            em_v = sample_enc_trilinear(enc["embedding"], v_pts, (side, side, side))
            em_v /= np.maximum(np.linalg.norm(em_v, axis=-1, keepdims=True), 1e-6)
            ok_w = (np.abs(ph_v - batch_phis[bi]) <= 0.38) & ((em_v @ batch_embs[bi]) >= 0.50) & (bp_v >= 0.05)
            v_new = np.zeros_like(v_loc)
            v_new[v_loc] = ok_w
            v_loc = keep_connected_component(v_new, None, (half, half))
            if int(v_loc.sum()) < 40:
                continue

            p_loc = untangle_tangential_pinwheels(p_loc, v_loc, n_iters=10)
            enc_n_grid = sample_enc_nearest_gpu(enc["normal_zyx"], p_loc, side)
            q_ctr = 0.25 * (p_loc[:-1, :-1] + p_loc[1:, :-1] + p_loc[:-1, 1:] + p_loc[1:, 1:])
            q_bp = sample_enc_nearest_gpu(enc["band_p"], q_ctr, side)
            v_loc = filter_patch_local_geometry(
                p_loc, v_loc, batch_frames[bi][2],
                max_edge=9.375, min_edge=1.5,
                enc_normals_zyx=enc_n_grid, min_enc_normal_cos=0.55, max_edge_normal_slope=0.56,
                quad_band_p=q_bp, min_quad_band_p=0.08,
            )
            v_loc = keep_connected_component(v_loc, None, (half, half))
            if int(v_loc.sum()) < 30:
                continue

            p_glob = p_loc + c0[None, None, :]
            pk_full = np.zeros((gf, gf, 3), dtype=np.float64)
            vk_full = np.zeros((gf, gf), dtype=bool)
            wk_cur = w_sum[k][gr0:gr1, gc0:gc1]
            vk_cur = wk_cur >= 0.05
            if vk_cur.any():
                pk_full[pr0:pr1, pc0:pc1] = np.where(
                    vk_cur[..., None], pts_sum[k][gr0:gr1, gc0:gc1] / np.maximum(wk_cur[..., None], 1e-8), 0.0
                )
                vk_full[pr0:pr1, pc0:pc1] = vk_cur

            ov_full = v_loc & vk_full
            if int(ov_full.sum()) >= 24:
                err_n = np.abs(((p_glob[ov_full] - pk_full[ov_full]) * frame[2][None, :]).sum(axis=-1))
                if float(np.median(err_n)) > 2.8:
                    continue
                p_glob, v_loc, _, _ = align_patch_uv_to_overlap(p_glob, v_loc, pk_full, vk_full, n_iters=5, ridge=15.0, max_disp=4.0)

            pg = p_glob[pr0:pr1, pc0:pc1]
            vg = v_loc[pr0:pr1, pc0:pc1]
            wg = win[pr0:pr1, pc0:pc1]

            # Pairwise non-crossing check against master AND all other already-accumulated sibling wraps!
            collided = False
            other_canvases = [(0, P0[gr0:gr1, gc0:gc1], V0[gr0:gr1, gc0:gc1])]
            for ko in siblings:
                if ko == k:
                    continue
                wko = w_sum[ko][gr0:gr1, gc0:gc1]
                vko = wko >= 0.05
                if vko.any():
                    pko = np.where(vko[..., None], pts_sum[ko][gr0:gr1, gc0:gc1] / np.maximum(wko[..., None], 1e-8), 0.0)
                    other_canvases.append((ko, pko, vko))
            for _, p_oth, v_oth in other_canvases:
                m_both = vg & v_oth
                if m_both.any():
                    d_oth = np.linalg.norm(pg[m_both] - p_oth[m_both], axis=-1)
                    if float(np.median(d_oth)) < args.min_wrap_sep_vx:
                        collided = True
                        break
                    vg_bad = np.zeros_like(vg)
                    vg_bad[m_both] = d_oth < (args.min_wrap_sep_vx - 1.0)
                    vg = vg & (~vg_bad)
            if collided or int(vg.sum()) < 25:
                continue

            p_loc_crop = pg - c0[None, None, :]
            d_wall = np.minimum(p_loc_crop, (side - 1.0) - p_loc_crop).min(axis=-1)
            taper = np.clip(d_wall / 12.0, 0.0, 1.0)
            w_eff = np.where(vg, wg * (0.5 - 0.5 * np.cos(np.pi * taper)), 0.0)
            pts_sum[k][gr0:gr1, gc0:gc1] += pg * w_eff[..., None]
            w_sum[k][gr0:gr1, gc0:gc1] += w_eff
            acc_cnt[k] += 1

        if (ti + 1) % args.progress_every == 0 or ti + 1 == len(tile_coords):
            el = time.time() - t0
            print(
                f"  [propagate] tile {ti + 1}/{len(tile_coords)} ({(ti + 1) / max(el, 1e-3):.2f}/s, {el:.1f}s) | "
                f"accepted={acc_cnt} | {enc_cache.stats_str()} | src={vol_ct.source_reads} disk={vol_ct.disk_hits}",
                flush=True,
            )
        if args.ckpt_path and args.ckpt_every > 0 and (ti + 1) % args.ckpt_every == 0:
            payload = {"next_ti": np.array(ti + 1, dtype=np.int64)}
            for k in siblings:
                payload[f"pts_{k:+d}"] = pts_sum[k].astype(np.float32)
                payload[f"w_{k:+d}"] = w_sum[k].astype(np.float32)
                payload[f"acc_{k:+d}"] = np.array(acc_cnt[k], dtype=np.int64)
            tmp_ck = str(args.ckpt_path) + ".tmp.npz"
            np.savez(tmp_ck, **payload)
            os.replace(tmp_ck, args.ckpt_path)

    enc_cache.flush()

    # Save master k=0 copy into save_dir too so assemble_multiwrap.py finds all offsets uniformly!
    np.savez(save_dir / "wrap_k+0_5vx.npz", pts_zyx=P0.astype(np.float32), valid=V0, weights=w0_grid.astype(np.float32), seed_rc=np.array([sr, sc]))

    for k in siblings:
        vk = w_sum[k] >= 0.05
        pk = np.where(vk[..., None], pts_sum[k] / np.maximum(w_sum[k][..., None], 1e-8), 0.0)
        pk = untangle_tangential_pinwheels(pk, vk, n_iters=15)
        pk, vk, fh, _ = seal_flat_5vx_pinholes(pk.astype(np.float32), vk, max_cells=80, min_normal_cos=0.88)
        np.savez(save_dir / f"wrap_k{k:+d}_5vx.npz", pts_zyx=pk.astype(np.float32), valid=vk, weights=w_sum[k].astype(np.float32), seed_rc=np.array([sr, sc]))
        print(f"Saved {save_dir / f'wrap_k{k:+d}_5vx.npz'}: valid_5vx={int(vk.sum()):,} (pinholes_filled={fh})", flush=True)

        if args.export_dir:
            Pc = pk[::4, ::4].astype(np.float64); Vc = vk[::4, ::4]
            Xc = np.where(Vc[..., None], Pc[..., ::-1], np.nan)
            ar = np.where(Vc.any(axis=1))[0]; ac = np.where(Vc.any(axis=0))[0]
            if len(ar) and len(ac):
                tag = f"{k:+d}".replace("+", "p").replace("-", "m")
                out_d = Path(args.export_dir).expanduser().resolve() / f"{args.out_prefix}{tag}"
                write_tifxyz(Xc[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1], Vc[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1], out_d, voxel_um=args.voxel_um)


if __name__ == "__main__":
    main()
