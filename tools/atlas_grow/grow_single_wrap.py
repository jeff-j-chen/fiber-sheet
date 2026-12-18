"""Step 1: Clean-Slate Single-Wrap Master Sheet Grower powered by AtlasSurfaceModel.patch_grow.

Grows ONE clean, switch-free, 5.0-vx surface sheet from a single seed point using `AtlasSurfaceModel`'s
native `grow_surface_from_seed()` — with zero baggage from legacy sheet switches — and exports:
  - Full 5.0-vx surface canvas (`.npz`) for downstream polishing & multi-wrap propagation
  - Native 20.0-vx (`scale = [0.05, 0.05]`) VC3D `tifxyz` directory
  - Optional unwrapped CT preview PNG

Seeding options (choose one):
  1. Direct coordinates: `--seed-xyz X Y Z --seed-tu ... --seed-tv ...` (tangent vectors in XYZ or ZYX)
  2. From an existing VC3D tifxyz sheet (read-only): `--from-tifxyz path/to/sheet --seed-rc R C`
     or `--from-tifxyz path/to/sheet --near-xyz X Y Z`

The seed frame is automatically aligned to 0.0 deg CT crosshatch papyrus fibers when coherence > 0.35.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from common import (
    CTVolumeAdapter,
    add_common_io_args,
    extract_seed_from_tifxyz,
    load_atlas_model,
    measure_ct_fiber_angle,
    render_preview_png,
    rotate_frame_in_plane,
    seal_flat_5vx_pinholes,
    wrap_model_thermal_governor,
    write_tifxyz,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Grow a clean 5-vx single-wrap master sheet via AtlasSurfaceModel.")
    add_common_io_args(ap)

    ap.add_argument("--out-tifxyz", required=True, help="Output VC3D tifxyz directory path")
    ap.add_argument("--save-npz", required=True, help="Output 5-vx canvas .npz path")
    ap.add_argument("--preview", default=None, help="Optional output preview PNG path")

    # Seed specification
    ap.add_argument("--from-tifxyz", default=None, help="Existing VC3D tifxyz sheet to extract seed & tangent frame from")
    ap.add_argument("--seed-rc", type=int, nargs=2, default=None, metavar=("R", "C"), help="Grid (row, col) in --from-tifxyz")
    ap.add_argument("--near-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Nearest world XYZ in --from-tifxyz")
    ap.add_argument("--seed-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Explicit seed point in world XYZ")
    ap.add_argument("--seed-zyx", type=float, nargs=3, default=None, metavar=("Z", "Y", "X"), help="Explicit seed point in world ZYX")
    ap.add_argument("--seed-tu-zyx", type=float, nargs=3, default=None, help="Downward (+row) tangent vector in ZYX")
    ap.add_argument("--seed-tv-zyx", type=float, nargs=3, default=None, help="Rightward (+col) tangent vector in ZYX")
    ap.add_argument("--no-fiber-align", action="store_true", help="Disable initial CT 4-fold crosshatch seed alignment")

    # Growth hyperparameters
    ap.add_argument("--stride", type=int, default=18, help="Tile stride in 5-vx cells (18 = 90 vx, 63%% overlap)")
    ap.add_argument("--rr", type=int, default=50, help="Vertical tile radius")
    ap.add_argument("--rc", type=int, default=24, help="Horizontal tile radius")
    ap.add_argument("--max-tiles", type=int, default=3500, help="Maximum accepted tiles")
    ap.add_argument("--hole-fill-rounds", type=int, default=3, help="Native patch_grow hole-fill retry rounds")
    ap.add_argument("--pinhole-max-cells", type=int, default=80, help="Max 5-vx flat pinhole size to seal (0 = disable)")
    ap.add_argument("--progress-every", type=int, default=25, help="Print progress every N attempted tiles")
    args = ap.parse_args()

    # Resolve seed point & orthonormal [tu, tv, n] frame in ZYX
    if args.from_tifxyz:
        seed_zyx, seed_frame = extract_seed_from_tifxyz(
            args.from_tifxyz, seed_rc=tuple(args.seed_rc) if args.seed_rc else None, near_xyz=tuple(args.near_xyz) if args.near_xyz else None
        )
    else:
        if args.seed_zyx is not None:
            seed_zyx = np.asarray(args.seed_zyx, dtype=np.float32)
        elif args.seed_xyz is not None:
            seed_zyx = np.asarray(args.seed_xyz[::-1], dtype=np.float32)
        else:
            raise SystemExit("ERROR: Provide `--from-tifxyz` (with `--seed-rc` or `--near-xyz`) OR `--seed-xyz`/`--seed-zyx`.")
        if args.seed_tu_zyx is None or args.seed_tv_zyx is None:
            raise SystemExit("ERROR: Explicit `--seed-xyz`/`--seed-zyx` requires `--seed-tu-zyx` and `--seed-tv-zyx`.")
        tu = np.asarray(args.seed_tu_zyx, dtype=np.float32); tu /= np.linalg.norm(tu)
        tv = np.asarray(args.seed_tv_zyx, dtype=np.float32); tv /= np.linalg.norm(tv)
        n = np.cross(tu, tv); n /= np.linalg.norm(n)
        tv = np.cross(n, tu); tv /= np.linalg.norm(tv)
        seed_frame = np.stack([tu, tv, n], axis=0).astype(np.float32)

    vol_ct = CTVolumeAdapter(
        args.ct,
        zarr_level=args.zarr_level,
        z_min=args.z_min,
        z_max=args.z_max,
        cache_dir=args.ct_cache,
        io_sleep_s=args.io_sleep,
    )

    if not args.no_fiber_align:
        c0 = np.rint(seed_zyx).astype(int) - 96
        ct_seed = vol_ct[c0[0] : c0[0] + 192, c0[1] : c0[1] + 192, c0[2] : c0[2] + 192]
        if ct_seed.shape == (192, 192, 192):
            dt_seed, coh_seed = measure_ct_fiber_angle(ct_seed, np.array([96.0, 96.0, 96.0], np.float32), seed_frame)
            if coh_seed > 0.35:
                print(f"Seed CT fiber check: angle={math.degrees(dt_seed):+.2f} deg, coh={coh_seed:.3f} -> rotating to 0.0 deg", flush=True)
                seed_frame = rotate_frame_in_plane(seed_frame, dt_seed)
            else:
                print(f"Seed CT fiber check: low coh={coh_seed:.3f} (angle={math.degrees(dt_seed):+.2f} deg) -> keeping input frame", flush=True)

    print("Loading AtlasSurfaceModel...", flush=True)
    model = load_atlas_model(
        checkpoint=args.checkpoint,
        device=args.device,
        vesuvius_src=args.vesuvius_src,
        dinovol_src=args.dinovol_src,
        compile_encoder=args.compile,
    )
    therm_state = wrap_model_thermal_governor(model, rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to)

    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import GrowConfig, grow_surface_from_seed

    cfg = GrowConfig(
        cube_side=int(model.cube_side),
        stride_cells=args.stride,
        radius_tiles_r=args.rr,
        radius_tiles_c=args.rc,
        max_tiles=args.max_tiles,
        blend_mode="uv_aligned",
        window_power=2.0,
        valid_thresh=0.40,
        cube_border_vx=6.0,
        min_overlap_cells=28,
        max_overlap_normal_err=2.6,
        max_overlap_normal_p95=4.5,
        loop_conflict_thresh_vx=3.5,
        max_overlap_bad_frac=0.08,
        max_trim_bad_frac=0.40,
        min_overlap_normal_cos=0.50,
        max_overlap_3d_err=9.0,
        uv_align_max_disp=4.0,
        use_overlap_winding=True,
        snap_anchor_to_winding=True,
        use_encoder_normal_align=True,
        encoder_normal_blend=0.70,
        encoder_normal_max_deg=60.0,
        use_confidence_blending=True,
        use_encoder_wrap_verify=True,
        untangle_pinwheels=True,
        pinwheel_tile_iters=10,
        pinwheel_final_iters=15,
        pinwheel_shear_downweight=True,
        filter_winding_cos=0.50,
        filter_winding_dphi=0.38,
        min_vertex_band_p=0.05,
        keep_anchor_component=True,
        filter_local_geometry=True,
        cube_taper_vx=12.0,
        min_quad_enc_normal_cos=0.55,
        max_edge_normal_slope=0.56,
        min_quad_band_p=0.08,
        check_self_overlap=True,
        check_two_wrap_stacking=True,
        two_wrap_min_grid_dist=4.5,
        hole_fill_rounds=args.hole_fill_rounds,
        prefetch_workers=4,
        prefetch_ahead=4,
        snap_seed_to_band=True,
        progress_every=args.progress_every,
    )

    print(
        f"Starting native grow_surface_from_seed at xyz={seed_zyx[::-1].round(1).tolist()}: "
        f"stride={args.stride} ({args.stride * model.spacing:.0f} vx), rr=+-{args.rr}, rc=+-{args.rc}, max_tiles={args.max_tiles}",
        flush=True,
    )
    res = grow_surface_from_seed(model, vol_ct, seed_zyx, seed_frame=seed_frame, config=cfg, device=args.device)
    reasons = Counter(t.reason for t in res.tiles)
    print(f"Finished growth in {res.elapsed_s:.1f}s: tiles={len(res.tiles)}, reasons={dict(reasons)}", flush=True)
    print(f"  CT cache: source={vol_ct.source_reads}, disk={vol_ct.disk_hits}, ram={vol_ct.ram_hits} | thermal_pauses={therm_state['pauses']}", flush=True)

    # Crop to valid bbox aligned to 4-cell subgrid relative to seed_rc
    rs, cs = np.where(res.valid)
    r0 = max(0, int(rs.min()) - ((int(rs.min()) - res.seed_rc[0]) % 4))
    c0 = max(0, int(cs.min()) - ((int(cs.min()) - res.seed_rc[1]) % 4))
    r1, c1 = int(rs.max()) + 1, int(cs.max()) + 1

    pts5_raw = res.pts_zyx[r0:r1, c0:c1]
    val5_raw = res.valid[r0:r1, c0:c1]
    w5 = res.weights[r0:r1, c0:c1]

    if args.pinhole_max_cells > 0:
        pts5, val5, fh, fc = seal_flat_5vx_pinholes(pts5_raw, val5_raw, max_cells=args.pinhole_max_cells, min_normal_cos=0.88)
        print(f"5-vx flat-only pinhole seal: filled {fh} tiny flat holes ({fc} 5-vx cells)", flush=True)
    else:
        pts5, val5 = pts5_raw, val5_raw

    save_npz = Path(args.save_npz).expanduser().resolve()
    save_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_npz,
        pts_zyx=pts5.astype(np.float32),
        valid=val5,
        valid_raw=val5_raw,
        weights=w5.astype(np.float32),
        seed_rc=np.array([res.seed_rc[0] - r0, res.seed_rc[1] - c0], dtype=np.int64),
    )
    print(f"Saved 5-vx canvas to {save_npz}: shape={val5.shape}, valid={int(val5.sum()):,}", flush=True)

    # Export native 20-vx VC3D tifxyz
    Xc_zyx = pts5[::4, ::4].astype(np.float64)
    Vc = val5[::4, ::4]
    Xc_xyz = np.where(Vc[..., None], Xc_zyx[..., ::-1], np.nan)
    ar = np.where(Vc.any(axis=1))[0]; ac = np.where(Vc.any(axis=0))[0]
    Xc_xyz = Xc_xyz[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    Vc = Vc[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]

    q = Vc[:-1, :-1] & Vc[1:, :-1] & Vc[:-1, 1:] & Vc[1:, 1:]
    er = Xc_xyz[1:, :-1] - Xc_xyz[:-1, :-1]; ec = Xc_xyz[:-1, 1:] - Xc_xyz[:-1, :-1]
    lr = np.linalg.norm(er, axis=-1); lc = np.linalg.norm(ec, axis=-1)
    qok = q & (lr < 45) & (lc < 45) & (lr > 1) & (lc > 1)
    sh_deg = np.degrees(np.arcsin(np.clip(np.abs((er[qok] * ec[qok]).sum(-1)) / (lr[qok] * lc[qok]), 0, 1))) if qok.any() else np.array([0.0])
    rat = (lr[qok] / lc[qok]) if qok.any() else np.array([1.0])
    lbl_v, n_vc = nd.label(Vc)
    sz_v = np.bincount(lbl_v.ravel())[1:]
    z_all = Xc_xyz[Vc, 2]
    ttl = (
        f"{Path(args.out_tifxyz).name}: {Vc.shape} valid={int(Vc.sum()):,} Z=[{z_all.min():.0f}..{z_all.max():.0f}] | "
        f"comps={n_vc} (largest {sz_v.max() / Vc.sum() * 100:.1f}%) | "
        f"shear med={np.median(sh_deg):.2f} deg | aspect={np.median(rat):.2f}"
    )
    print(ttl, flush=True)
    write_tifxyz(Xc_xyz, Vc, args.out_tifxyz, voxel_um=args.voxel_um)
    if args.preview:
        render_preview_png(vol_ct, Xc_xyz, Vc, args.preview, ttl)


if __name__ == "__main__":
    main()
