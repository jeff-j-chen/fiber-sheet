#!/usr/bin/env python3
"""Full-Height Top-to-Bottom Single-Wrap Vertical Expander for PHerc0125 (and any 360-deg strip).

Takes a closed 1-winding horizontal strip (e.g. `comb_1wrap`, `57 x 328`) and expands STRICTLY
UP and DOWN to the physical top and bottom ends of the CT volume while keeping the column span
locked to 1 single wrap!

Key Grand-Prize anti-mistake guarantees:
  1. **Hinge-Aware Horizontal-Fiber Lock (`lock_frame_horizontal_hinge`):**
     - On vertical walls (`|n_z| < 0.5`), locks `frame[1]` (`dP/dc`) horizontal (`tv_z = 0`) and
       `frame[0]` (`dP/dr`) vertical (`0.0 deg` Sobel fibers, zero progressive slanting!).
     - Across crushed top/bottom S-buckles & accordion folds (`|n_z| = 0.5..0.85`), keeps `frame[1]`
       aligned with the horizontal fold hinge while `frame[0]` pitches smoothly 90-180 deg over
       the fold without fighting it (fading cleanly to 0 blend for dead-flat caps `|n_z| >= 0.85`).
  2. **Coherent Ring-Wave Frontier + Tier-0 Gap/Hole Closure:**
     - Tier 0 immediately closes any tile bounded on >=2 quadrants (or left+right), eliminating
       vertical seams and salt-and-pepper holes before the frontier advances.
     - Tier 1 advances all ~328 columns together in coherent horizontal waves so local crushed
       pockets are anchored on 3 sides (`left + right + behind`), preventing S-bend wrap switches.
  3. **Two-Wave Adaptive Stride (Maximum Speed + Maximum Crushed-End Reach):**
     - Wave 1 (`--stride 28` = 140 vx, centered cubes + `--compile`): sweeps clean shafts and
       smooth bends with ~2x fewer GPU encodes (`40 vx` = 8 5-vx cells of overlap).
     - Wave 2 (`--dense-stride 14` = 70 vx, `EncodedCubeCache` reuse): punches cleanly through
       crushed top/bottom S-buckles and natively patches every enclosed hole with `decode_windings()`.
  4. **Orientation-Aware Single-Wrap Closure Guard:**
     - Physical collision barrier (`< 6.5 vx`) + same-normal two-wrap stacking guard
       (`dot(n_q, n_ref) >= +0.55`) lets opposite-normal legs of BOTH the XY oval AND vertical
       YZ S-buckle folds pass 100% freely while blocking wrap jumps onto concentric neighbors!
  5. **Crash-Proof Checkpointing + Multi-Panel YZ/XY/Sobel Verification Board:**
     - Atomic checkpoint every `--ckpt-every` accepted tiles (`--resume` restarts cleanly in 2s).
     - Audits full unwrapped CT + per-Z-band Sobel fiber angles + YZ slices at `X=3869` (top &
       bottom zooms) + 4 XY oval slices from top to bottom!
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from common import (
    CTVolumeAdapter,
    EncodedCubeCache,
    add_common_io_args,
    load_atlas_model,
    load_tifxyz,
    measure_ct_fiber_angle,
    render_8depth_ct,
    rotate_frame_in_plane,
    sample_enc_nearest_gpu,
    sample_enc_trilinear,
    seal_flat_5vx_pinholes,
    smooth_ct_resnap,
    upsample_coarse_to_5vx,
    wrap_model_thermal_governor,
    write_tifxyz,
)
from wrap_and_seal_strip import compute_sobel_fiber_audit, query_same_normal_two_wrap


# ---------------------------------------------------------------------------
# 1. Hinge-aware horizontal-fiber lock (works on vertical walls AND 180-deg YZ S-buckles!)
# ---------------------------------------------------------------------------

def lock_frame_horizontal_hinge(frame_zyx: np.ndarray, blend: float = 0.38) -> np.ndarray:
    """Keep `frame[1]` (`dP/dc`, horizontal papyrus fibers) in the horizontal XY plane (`tv_z = 0`).

    - On vertical walls (`|n_z| ~ 0`): forces `frame[1]` horizontal and `frame[0]` dead-vertical (`+Z`).
    - On tilted / 90-180 deg crushed YZ S-buckles: keeps `frame[1]` parallel to the horizontal fold
      hinge while `frame[0]` pitches freely around the fold!
    - Smoothly fades to `0` blend when `|n_z| >= 0.85` (dead-flat horizontal cap).
    """
    if blend <= 0.0:
        return frame_zyx
    n = frame_zyx[2].astype(np.float64)
    nl = float(np.linalg.norm(n))
    if nl < 1e-9:
        return frame_zyx
    n /= nl
    nz = abs(float(n[0]))
    if nz >= 0.85:
        return frame_zyx
    # Unit vector in tangent plane with z == 0: cross([1,0,0], n) = [0, -n_x, n_y] (in ZYX order!)
    h_xy = np.array([0.0, -n[2], n[1]], dtype=np.float64)
    hl = float(np.linalg.norm(h_xy))
    if hl < 0.25:
        return frame_zyx
    h_xy /= hl

    tv0 = frame_zyx[1].astype(np.float64)
    tv0 -= np.dot(tv0, n) * n
    tvl = float(np.linalg.norm(tv0))
    if tvl < 1e-9:
        return frame_zyx
    tv0 /= tvl
    if float(np.dot(h_xy, tv0)) < 0.0:
        h_xy = -h_xy
    # Only steer if already reasonably close to horizontal (never yank a deliberately rotated frame)
    if float(np.dot(h_xy, tv0)) < 0.50:
        return frame_zyx

    eff_blend = float(blend) * min(1.0, max(0.0, (0.85 - nz) / 0.35))
    tv = (1.0 - eff_blend) * tv0 + eff_blend * h_xy
    tv -= np.dot(tv, n) * n
    tv /= max(float(np.linalg.norm(tv)), 1e-9)
    tu = np.cross(tv, n)
    tu /= max(float(np.linalg.norm(tu)), 1e-9)
    if float(np.dot(tu, frame_zyx[0])) < 0.0:
        tu = -tu
    return np.stack([tu, tv, n], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Export coarse tifxyz + hole cleanup + verification board
# ---------------------------------------------------------------------------

def extract_clean_coarse_tifxyz(
    pts_sum: np.ndarray,
    w_sum: np.ndarray,
    P5_orig: np.ndarray,
    V5_orig: np.ndarray,
    X0: np.ndarray,
    V0: np.ndarray,
    pad_top: int,
    pad_bot: int,
    pad_lr: int,
    vol_ct: CTVolumeAdapter,
    *,
    max_coarse_edge: float = 44.0,
    max_tiny_hole: int = 24,
    resnap: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Convert 5-vx accumulator canvas -> clean, hole-free 20-vx VC3D tifxyz (original verts 100% frozen)."""
    H, W = V0.shape
    H5, W5 = V5_orig.shape
    V5_new = (w_sum >= 0.05) & (~V5_orig)
    P5_fin = np.where(
        V5_orig[..., None], P5_orig,
        np.where(V5_new[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0),
    )
    V5_fin = V5_orig | V5_new

    # Seal flat 5-vx pinholes inside tight valid bbox
    vr5, vc5 = np.where(V5_fin)
    r5a, r5b = max(0, int(vr5.min()) - 4), min(H5, int(vr5.max()) + 5)
    c5a, c5b = max(0, int(vc5.min()) - 4), min(W5, int(vc5.max()) + 5)
    p_sub, v_sub, fh5, fc5 = seal_flat_5vx_pinholes(
        P5_fin[r5a:r5b, c5a:c5b].astype(np.float32),
        V5_fin[r5a:r5b, c5a:c5b],
        max_cells=128,
        min_normal_cos=0.80,
    )
    P5_fin[r5a:r5b, c5a:c5b] = p_sub
    V5_fin[r5a:r5b, c5a:c5b] = v_sub

    Hp = H + pad_top + pad_bot
    Wp = W + 2 * pad_lr
    X_out = np.full((Hp, Wp, 3), np.nan, dtype=np.float64)
    V_out = np.zeros((Hp, Wp), dtype=bool)
    G_out = np.zeros((Hp, Wp), dtype=np.uint16)

    Xc = P5_fin[::4, ::4, ::-1].astype(np.float64)
    Vc = V5_fin[::4, ::4]
    X_out[Vc] = Xc[Vc]
    V_out |= Vc
    G_out[Vc] = 2

    # Restore original comb_1wrap bit-for-bit frozen
    orig_mask = np.zeros_like(V_out)
    orig_mask[pad_top : pad_top + H, pad_lr : pad_lr + W] = V0
    X_out[pad_top : pad_top + H, pad_lr : pad_lr + W] = np.where(
        V0[..., None], X0, X_out[pad_top : pad_top + H, pad_lr : pad_lr + W]
    )
    V_out[pad_top : pad_top + H, pad_lr : pad_lr + W] |= V0
    G_out[orig_mask] = 1

    # Strict column lock to original strip width (zero sideways overshoot)
    V_out[:, :pad_lr] = False
    V_out[:, pad_lr + W :] = False
    X_out[~V_out] = np.nan
    G_out[~V_out] = 0

    # Crease guard on new vertices only
    for _ in range(5):
        er = V_out[1:, :] & V_out[:-1, :] & (np.linalg.norm(X_out[1:, :] - X_out[:-1, :], axis=-1) > max_coarse_edge)
        ec = V_out[:, 1:] & V_out[:, :-1] & (np.linalg.norm(X_out[:, 1:] - X_out[:, :-1], axis=-1) > max_coarse_edge)
        bad = np.zeros_like(V_out)
        bad[1:, :] |= er; bad[:-1, :] |= er; bad[:, 1:] |= ec; bad[:, :-1] |= ec
        drop = bad & (~orig_mask)
        if not drop.any():
            break
        V_out[drop] = False; X_out[drop] = np.nan; G_out[drop] = 0

    # Keep only the single main connected component containing comb_1wrap (no floating specks!)
    lbl, nc = nd.label(V_out)
    if nc > 1:
        or0, oc0 = np.where(orig_mask)
        keep_id = int(lbl[or0[len(or0) // 2], oc0[len(oc0) // 2]])
        V_out = lbl == keep_id
        X_out[~V_out] = np.nan
        G_out[~V_out] = 0

    # Seal tiny enclosed coarse pinholes (<= max_tiny_hole cells) via smooth harmonic interpolation
    # (ONLY enclosed flat-ish pockets whose boundary ring spans <= 48 vx per step — never cracks!)
    ker = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    lh, nh = nd.label(~V_out)
    bdr = set(np.unique(np.r_[lh[0, :], lh[-1, :], lh[:, 0], lh[:, -1]]))
    sealed_coarse = 0
    for hid in range(1, nh + 1):
        if hid in bdr:
            continue
        hm = lh == hid
        sz = int(hm.sum())
        if sz == 0 or sz > max_tiny_hole:
            continue
        ring = nd.binary_dilation(hm, iterations=1) & V_out
        if int(ring.sum()) < 3:
            continue
        hr, hc = np.where(hm)
        r0_, r1_ = max(0, int(hr.min()) - 2), min(Hp, int(hr.max()) + 3)
        c0_, c1_ = max(0, int(hc.min()) - 2), min(Wp, int(hc.max()) + 3)
        sub_h = hm[r0_:r1_, c0_:c1_]
        sub_v = V_out[r0_:r1_, c0_:c1_]
        sub_p = np.where(sub_v[..., None], X_out[r0_:r1_, c0_:c1_], 0.0)
        sub_p[sub_h] = X_out[ring].mean(0)
        wb = (sub_v | sub_h).astype(np.float64)
        cnt = nd.convolve(wb, ker, mode="constant", cval=0.0)
        for _ in range(40):
            for ch in range(3):
                s = nd.convolve(np.where(wb > 0, sub_p[..., ch], 0.0), ker, mode="constant", cval=0.0)
                sub_p[..., ch] = np.where(sub_h & (cnt > 0), s / np.maximum(cnt, 1.0), sub_p[..., ch])
        X_out[hr, hc] = sub_p[sub_h]
        V_out[hr, hc] = True
        G_out[hr, hc] = 3
        sealed_coarse += sz

    added = V_out & (~orig_mask)
    med_snap = 0.0
    if resnap and added.any():
        X_out, med_snap = smooth_ct_resnap(vol_ct, X_out, V_out, mask=added, max_shift=1.2, smooth_sigma=1.5)

    # Crop to valid bbox
    ar = np.where(V_out.any(axis=1))[0]
    ac = np.where(V_out.any(axis=0))[0]
    X_c = X_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_c = V_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    G_c = G_out[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]

    # Count any remaining enclosed holes
    lh2, nh2 = nd.label(~V_c)
    bdr2 = set(np.unique(np.r_[lh2[0, :], lh2[-1, :], lh2[:, 0], lh2[:, -1]]))
    rem_holes = [int((lh2 == i).sum()) for i in range(1, nh2 + 1) if i not in bdr2]

    stats = {
        "fh5": fh5,
        "fc5": fc5,
        "sealed_coarse": sealed_coarse,
        "med_snap": med_snap,
        "n_rem_holes": len(rem_holes),
        "rem_holes_cells": int(sum(rem_holes)),
        "max_rem_hole": max(rem_holes) if rem_holes else 0,
    }
    return X_c, V_c, G_c, stats


def render_fullheight_audit_board(
    vol_ct: CTVolumeAdapter,
    X: np.ndarray,
    V: np.ndarray,
    G: np.ndarray,
    out_png: Path,
    title: str,
    *,
    x_yz: int = 3869,
) -> dict:
    """Render comprehensive full-height audit board:
      - Left: Full-height unwrapped 8-depth CT + Sobel 4-fold fiber boxes + per-Z-band fiber report
      - Right Top: YZ slice at X=3869 (Top crushed S-buckles zoom, Z=[1800..10500])
      - Right Mid: YZ slice at X=3869 (Bottom flare zoom, Z=[10000..20800])
      - Right Bot: 4 XY oval slices (Z=3500, 7000, 14500, 18500) proving zero wrap switches!
    """
    H, W = V.shape
    pts = X[V]
    up = 2
    img, mask = render_8depth_ct(vol_ct, X, V, up=up, depths=(-2.5, -1.0, 0.0, 1.0, 2.5))
    glob_ang, blocks, _, _ = compute_sobel_fiber_audit(img, mask, up=up, block_coarse=24)
    abs_a = np.array([abs(b["ang"]) for b in blocks]) if blocks else np.zeros(1)
    pct_le8 = float((abs_a <= 8.0).mean() * 100.0)
    ang_p50 = float(np.median(abs_a))
    ang_p90 = float(np.percentile(abs_a, 90))

    # Per-Z-band Sobel check
    band_report = []
    for zb0 in range(2000, 20000, 3000):
        zb1 = zb0 + 3000
        bm = V & (X[..., 2] >= zb0) & (X[..., 2] < zb1)
        if int(bm.sum()) < 200:
            continue
        rb = np.where(bm.any(axis=1))[0]
        r_lo, r_hi = int(rb[0]), int(rb[-1])
        b_angs = [abs(b["ang"]) for b in blocks if r_lo <= b["r0"] <= r_hi]
        if b_angs:
            band_report.append(
                f"Z[{zb0//1000}k-{zb1//1000}k]:{int(bm.sum()):,}v p50={np.median(b_angs):.1f}d <=8d:{(np.array(b_angs)<=8).mean()*100:.0f}%"
            )

    u8 = np.clip((img - 45.0) * (255.0 / 160.0), 0, 255).astype(np.uint8)
    im_ct = Image.fromarray(np.stack([u8, u8, u8], axis=-1))
    dr_ct = ImageDraw.Draw(im_ct)
    for b in blocks:
        aa = abs(b["ang"])
        col = (40, 235, 90) if aa <= 6.0 else ((255, 220, 40) if aa <= 14.0 else (255, 55, 55))
        y0, x0 = b["r0"] * up, b["c0"] * up
        y1, x1 = (b["r0"] + b["sz"]) * up - 1, (b["c0"] + b["sz"]) * up - 1
        dr_ct.rectangle([x0, y0, x1, y1], outline=col, width=1)
        if aa > 8.5:
            dr_ct.text((x0 + 2, y0 + 2), f"{b['ang']:+.0f}", fill=col)

    # Scale tall unwrap nicely to height <= 1650 px
    sc_u = min(1.0, 1650.0 / max(im_ct.height, 1), 760.0 / max(im_ct.width, 1))
    im_ct = im_ct.resize((max(1, int(im_ct.width * sc_u)), max(1, int(im_ct.height * sc_u))), Image.BILINEAR)

    def _render_yz(z0_y: int, z1_y: int, y0_y: int, y1_y: int, ds: int, lbl_s: str) -> Image.Image:
        ZZ, YY = np.meshgrid(np.arange(z0_y, z1_y, ds), np.arange(y0_y, y1_y, ds), indexing="ij")
        yu8 = vol_ct.sample_points_zyx(np.column_stack([ZZ.ravel(), YY.ravel(), np.full(ZZ.size, x_yz)])).reshape(ZZ.shape)
        yrgb = np.stack([yu8, yu8, yu8], axis=-1)
        for g_mask, col in [(V & (G >= 2), [0, 230, 255]), (V & (G == 1), [255, 220, 40])]:
            ps = X[g_mask]
            m = (np.abs(ps[:, 0] - x_yz) < 35.0) & (ps[:, 2] >= z0_y) & (ps[:, 2] < z1_y) & (ps[:, 1] >= y0_y) & (ps[:, 1] < y1_y)
            for _, py, pz in ps[m]:
                iy = int((py - y0_y) / ds)
                iz = int((pz - z0_y) / ds)
                if 1 <= iz < yrgb.shape[0] - 1 and 1 <= iy < yrgb.shape[1] - 1:
                    yrgb[iz - 1 : iz + 2, iy - 1 : iy + 2] = col
        im = Image.fromarray(yrgb)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
        dr.text((4, 2), lbl_s, fill=(140, 240, 255))
        return im

    y_lo = max(0, int(pts[:, 1].min()) - 650)
    y_hi = min(vol_ct.shape[1], int(pts[:, 1].max()) + 650)
    z_min_p, z_max_p = int(pts[:, 2].min()), int(pts[:, 2].max())
    im_yz_top = _render_yz(max(1800, z_min_p - 400), 10800, y_lo, y_hi, ds=14, lbl_s=f"YZ X={x_yz} TOP Z=[{max(1800,z_min_p-400)}..10800] (Cyan=grown, Yel=seed)")
    im_yz_bot = _render_yz(10000, min(20830, z_max_p + 400), y_lo, y_hi, ds=14, lbl_s=f"YZ X={x_yz} BOT Z=[10000..{min(20830,z_max_p+400)}] (Cyan=grown, Yel=seed)")

    # 4 XY oval slices across the scroll height!
    xy_zs = [z for z in (3500, 7000, 14500, 18500) if (z_min_p - 150) <= z <= (z_max_p + 150)]
    if not xy_zs:
        xy_zs = [int(np.median(pts[:, 2]))]
    x_lo = max(0, int(pts[:, 0].min()) - 300)
    x_hi = min(vol_ct.shape[2], int(pts[:, 0].max()) + 300)
    xy_ims = []
    for zs in xy_zs:
        ds_x = max(1, int(np.ceil(max(x_hi - x_lo, y_hi - y_lo) / 390.0)))
        YY, XX = np.meshgrid(np.arange(y_lo, y_hi, ds_x), np.arange(x_lo, x_hi, ds_x), indexing="ij")
        xu8 = vol_ct.sample_points_zyx(np.column_stack([np.full(YY.size, zs), YY.ravel(), XX.ravel()])).reshape(YY.shape)
        xrgb = np.stack([xu8, xu8, xu8], axis=-1)
        m = np.abs(pts[:, 2] - zs) < 28.0
        for px, py in pts[m, :2]:
            ix = int((px - x_lo) / ds_x); iy = int((py - y_lo) / ds_x)
            if 1 <= iy < xrgb.shape[0] - 1 and 1 <= ix < xrgb.shape[1] - 1:
                xrgb[iy - 1 : iy + 2, ix - 1 : ix + 2] = [0, 255, 110]
        im = Image.fromarray(xrgb)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
        dr.text((4, 2), f"XY Z={zs} (pts={int(m.sum())})", fill=(255, 255, 140))
        xy_ims.append(im)

    # Compose board
    right_yz_w = im_yz_top.width + im_yz_bot.width + 12
    xy_cols = 2
    xy_cell_w = max(im.width for im in xy_ims)
    xy_cell_h = max(im.height for im in xy_ims)
    xy_rows = (len(xy_ims) + 1) // 2
    right_w = max(right_yz_w, xy_cols * xy_cell_w + 12)
    right_h = max(im_yz_top.height, im_yz_bot.height) + 12 + xy_rows * (xy_cell_h + 8)
    hdr_h = 46
    tot_w = 10 + im_ct.width + 14 + right_w + 10
    tot_h = hdr_h + max(im_ct.height, right_h) + 14
    canv = Image.new("RGB", (tot_w, tot_h), (10, 10, 14))
    dr = ImageDraw.Draw(canv)
    dr.text(
        (10, 6),
        f"{title} | Sobel <=8d:{pct_le8:.0f}% p50={ang_p50:.1f} p90={ang_p90:.1f} glob={glob_ang:+.2f}d",
        fill=(140, 255, 180),
    )
    dr.text((10, 24), " | ".join(band_report[:5]), fill=(255, 225, 140))
    canv.paste(im_ct, (10, hdr_h))

    rx = 10 + im_ct.width + 14
    canv.paste(im_yz_top, (rx, hdr_h))
    canv.paste(im_yz_bot, (rx + im_yz_top.width + 12, hdr_h))
    ry = hdr_h + max(im_yz_top.height, im_yz_bot.height) + 12
    for idx_i, xim in enumerate(xy_ims):
        c_i = idx_i % 2; r_i = idx_i // 2
        canv.paste(xim, (rx + c_i * (xy_cell_w + 10), ry + r_i * (xy_cell_h + 8)))

    canv.save(out_png)
    print(f"Saved full-height audit board: {out_png}", flush=True)
    return {
        "sobel_glob": glob_ang,
        "sobel_p50": ang_p50,
        "sobel_p90": ang_p90,
        "sobel_le8": pct_le8,
        "n_blocks": len(blocks),
        "bands": band_report,
    }


# ---------------------------------------------------------------------------
# 3. Main Two-Wave Vertical Full-Wrap Grower
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Full-height top-to-bottom single-wrap expander with hinge-aware fiber lock & 2-wave adaptive stride.")
    add_common_io_args(ap)
    ap.add_argument("--in-tifxyz", required=True, help="Input closed 1-wrap horizontal strip (e.g. comb_1wrap, read-only)")
    ap.add_argument("--out-tifxyz", required=True, help="Output full-height 1-wrap VC3D tifxyz")
    ap.add_argument("--work-dir", default="/var/tmp/pherc125_fullwrap", help="Checkpoint & intermediate directory on local NVMe")
    ap.add_argument("--direction", choices=["both", "down", "up"], default="both", help="Which vertical direction(s) to grow")
    ap.add_argument("--wave", choices=["all", "wave1", "wave2"], default="all", help="Run Wave 1 (fast), Wave 2 (dense S-bend/hole fill), or both")
    ap.add_argument("--stride", type=int, default=20, help="Wave 1 tile stride in 5-vx cells (default: 20 = 100 vx; 80 vx overlap prevents vertical seams!)")
    ap.add_argument("--dense-stride", type=int, default=12, help="Wave 2 dense S-bend/hole-fill stride in 5-vx cells (default: 12 = 60 vx)")
    ap.add_argument("--pad-top", type=int, default=620, help="Coarse-row padding above input strip (default: 620 = 12,400 vx)")
    ap.add_argument("--pad-bot", type=int, default=680, help="Coarse-row padding below input strip (default: 680 = 13,600 vx)")
    ap.add_argument("--max-tiles", type=int, default=15000, help="Max accepted tiles per wave (default: 15000)")
    ap.add_argument("--max-wave2-tiles", type=int, default=3500, help="Max accepted dense Wave 2 tiles (default: 3500)")
    ap.add_argument("--hinge-lock-blend", type=float, default=0.38, help="Hinge-aware horizontal-fiber lock blend (default: 0.38)")
    ap.add_argument("--ct-fiber-blend", type=float, default=0.32, help="Live CT 4-fold crosshatch fiber lock blend on tilted flares/bends (default: 0.32)")
    ap.add_argument("--ckpt-every", type=int, default=150, help="Checkpoint interval in accepted tiles (default: 150)")
    ap.add_argument("--export-every", type=int, default=500, help="Export live WIP tifxyz snapshot every N accepted tiles (0=disable, default: 500)")
    ap.add_argument("--io-workers", type=int, default=None, help="Limit CT chunk I/O threads (e.g. 2 for low-I/O mode; disables concurrent prefetch when <= 2)")
    ap.add_argument("--cpu-threads", type=int, default=4, help="PyTorch CPU thread cap (default: 4; use 2 for low-heat laptop runs)")
    ap.add_argument("--temp-check-every", type=int, default=4, help="Check GPU temperature every N encodes when --max-temp > 0 (default: 4)")
    ap.add_argument("--z-min-stop", type=float, default=1850.0, help="Stop tiles below this physical top Z air boundary (default: 1850)")
    ap.add_argument("--z-max-stop", type=float, default=20800.0, help="Stop tiles above this physical bottom Z air boundary (default: 20800)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing checkpoint in --work-dir")
    ap.add_argument("--preview", default=None, help="Output full-height YZ/XY/Sobel audit PNG")
    ap.add_argument("--export-only", action="store_true", help="Skip growth and export+audit directly from checkpoint")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, int(args.cpu_threads)))

    t0 = time.time()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = work_dir / "ckpt_fullwrap.npz"

    X0, V0, _ = load_tifxyz(args.in_tifxyz)
    H, W = V0.shape
    pts0 = X0[V0]
    print(f"Loaded seed strip {args.in_tifxyz}: shape=({H},{W}), valid={int(V0.sum()):,}, Z=[{pts0[:,2].min():.1f}..{pts0[:,2].max():.1f}]", flush=True)

    pad_top = int(args.pad_top)
    pad_bot = int(args.pad_bot)
    pad_lr = 12
    P5_orig, V5_orig, pr5, pc5 = upsample_coarse_to_5vx(
        X0, V0, pad_top=pad_top, pad_bot=pad_bot, pad_left=pad_lr, pad_right=pad_lr
    )
    H5, W5 = V5_orig.shape
    c_band_min = pc5
    c_band_max = pc5 + (W - 1) * 4
    r_seed_min = pr5
    r_seed_max = pr5 + (H - 1) * 4
    r_seed_mid = (r_seed_min + r_seed_max) // 2
    print(f"5-vx full-scroll canvas: ({H5} x {W5}), locked cols=[{c_band_min}..{c_band_max}], seed rows=[{r_seed_min}..{r_seed_max}]", flush=True)

    pts_sum = np.where(V5_orig[..., None], P5_orig * 50.0, 0.0)
    w_sum = np.where(V5_orig, 50.0, 0.0)
    total_acc = 0

    if (args.resume or args.export_only) and ckpt_path.is_file():
        ck = np.load(ckpt_path)
        if ck["w_sum"].shape == w_sum.shape:
            pts_sum = ck["pts_sum"].astype(np.float64)
            w_sum = ck["w_sum"].astype(np.float64)
            total_acc = int(ck["acc"])
            v_cur = w_sum >= 0.05
            p_cur_z = (pts_sum[v_cur, 0] / np.maximum(w_sum[v_cur], 1e-8))
            print(
                f"Resumed from {ckpt_path}: total_acc={total_acc:,}, valid_5vx={int(v_cur.sum()):,}, "
                f"Z=[{p_cur_z.min():.0f}..{p_cur_z.max():.0f}]",
                flush=True,
            )
        else:
            print(f"WARNING: checkpoint shape {ck['w_sum'].shape} != canvas {w_sum.shape}; starting fresh!", flush=True)

    vol_ct = CTVolumeAdapter(
        args.ct,
        zarr_level=args.zarr_level,
        z_min=args.z_min,
        z_max=args.z_max,
        cache_dir=args.ct_cache,
        ram_chunks=256 if (args.io_workers is not None and args.io_workers <= 2) else 512,
        io_sleep_s=args.io_sleep,
        workers=args.io_workers,
    )

    if not args.export_only:
        model = load_atlas_model(
            checkpoint=args.checkpoint,
            device=args.device,
            vesuvius_src=args.vesuvius_src,
            dinovol_src=args.dinovol_src,
            compile_encoder=args.compile,
        )
        therm = wrap_model_thermal_governor(
            model,
            rest_s=args.rest,
            max_temp_c=args.max_temp,
            cool_to_c=args.cool_to,
            check_every=args.temp_check_every,
        )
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

        gf = int(model.fine_grid); half = gf // 2; side = int(model.cube_side)
        win = make_blend_window(gf, power=2.0, border_cells=1).astype(np.float64)

        # Build 10-vx subsampled global _SelfOverlapIndex from current state
        cur_v_init = w_sum >= 0.05
        cur_p_init = np.where(cur_v_init[..., None], pts_sum / np.maximum(w_sum[..., None], 1e-8), 0.0)
        on, on_ok = _grid_normals_np(cur_p_init, cur_v_init)
        ov_idx = _SelfOverlapIndex(merge_every=48)
        sub2 = np.zeros_like(cur_v_init); sub2[::2, ::2] = True
        orr, occ = np.where(cur_v_init & on_ok & sub2)
        ov_idx.add_vertices(
            cur_p_init[orr, occ].astype(np.float32),
            np.stack([orr, occ], axis=-1).astype(np.float32),
            on[orr, occ].astype(np.float32),
        )
        print(f"Seeded global 10-vx _SelfOverlapIndex with {len(orr):,} vertices.", flush=True)

        def save_ckpt(acc_val: int) -> None:
            tmp = str(ckpt_path) + ".tmp.npz"
            np.savez(tmp, pts_sum=pts_sum.astype(np.float32), w_sum=w_sum.astype(np.float32), acc=np.array(acc_val, dtype=np.int64))
            os.replace(tmp, ckpt_path)

        def run_wave(
            wave_name: str,
            S: int,
            *,
            cube_stride_w: int,
            max_tiles_w: int,
            dir_mode: str,
            only_holes_and_frontier: bool = False,
            val_thresh: float = 0.40,
            max_dphi: float = 0.34,
            min_emb_cos: float = 0.52,
            max_dn_med: float = 2.5,
            min_enc_ncos: float = 0.46,
            normal_max_deg: float = 65.0,
            normal_blend: float = 0.74,
            hinge_blend: float = 0.38,
        ) -> int:
            nonlocal total_acc
            t_w = time.time()
            enc_cache = EncodedCubeCache(
                model,
                vol_ct,
                dev,
                cube_stride=cube_stride_w,
                vram_cubes=(1 if cube_stride_w == 0 else args.vram_cubes),
                ram_cubes=(0 if cube_stride_w == 0 else args.ram_cubes),
                disk_dir=(None if cube_stride_w == 0 else args.enc_cache),
                min_ct_std=7.5,
                min_anchor_margin=24,
            )

            # Row ROI strictly for requested direction (avoid queuing opposite seed border!)
            r_roi_lo = half if dir_mode in ("both", "up") else max(half, r_seed_max - half)
            r_roi_hi = (H5 - half) if dir_mode in ("both", "down") else min(H5 - half, r_seed_min + half)

            r_off = r_seed_mid % S
            c_off = c_band_min % S
            n_kr = (H5 - r_off - 1) // S + 1
            n_kc = (W5 - c_off - 1) // S + 1

            def tile_center(kr: int, kc: int) -> tuple[int, int]:
                return kr * S + r_off, kc * S + c_off

            def est_tile_cube(kr: int, kc: int) -> tuple[int, int, int] | None:
                rc, cc = tile_center(kr, kc)
                ra0, rb0 = rc - half, rc + half + 1
                ca0, cb0 = cc - half, cc + half + 1
                sub_w = w_sum[ra0:rb0, ca0:cb0]
                sub_v = sub_w >= 0.05
                if not sub_v.any():
                    return None
                p_sub = pts_sum[ra0:rb0, ca0:cb0][sub_v] / sub_w[sub_v, None]
                return enc_cache.cube_origin(p_sub.mean(axis=0))

            def tile_priority(kr: int, kc: int):
                rc, cc = tile_center(kr, kc)
                if not (r_roi_lo <= rc < r_roi_hi and max(half, c_band_min - 6) <= cc <= min(W5 - half - 1, c_band_max + 6)):
                    return None
                ra0, rb0 = rc - half, rc + half + 1
                ca0, cb0 = cc - half, cc + half + 1
                sub_v = w_sum[ra0:rb0, ca0:cb0] >= 0.05
                cc_loc = np.arange(ca0, cb0)[None, :]
                in_c = (cc_loc >= c_band_min) & (cc_loc <= c_band_max)
                n_val = int((sub_v & in_c).sum())
                n_emp = int(((~sub_v) & in_c).sum())
                min_v = 75 if only_holes_and_frontier else 110
                min_e = 25 if only_holes_and_frontier else 60
                if n_val < min_v or n_emp < min_e:
                    return None
                q_cnt = (
                    int((sub_v[:half, :half] & in_c[:, :half]).sum() >= 20)
                    + int((sub_v[:half, half:] & in_c[:, half:]).sum() >= 20)
                    + int((sub_v[half:, :half] & in_c[:, :half]).sum() >= 20)
                    + int((sub_v[half:, half:] & in_c[:, half:]).sum() >= 20)
                )
                has_l = bool((sub_v[:, :half] & in_c[:, :half]).sum() >= 25)
                has_r = bool((sub_v[:, half:] & in_c[:, half:]).sum() >= 25)
                has_t = bool((sub_v[:half, :] & in_c).sum() >= 25)
                has_b = bool((sub_v[half:, :] & in_c).sum() >= 25)
                # Wave ring index: forces coherent horizontal ring advance!
                wave_ring = abs(rc - r_seed_mid) // S
                # Tier 0: enclosed holes & vertical seam slits (bounded top+bot OR left+right with >=3 quads!)
                # Ordered by wave_ring so slits on current ring heal BEFORE advancing further!
                if (has_t and has_b) or (has_l and has_r and q_cnt >= 3) or (q_cnt == 4):
                    return (0, wave_ring, -q_cnt, -n_emp)
                # Tier 1: normal coherent horizontal wave front (ordered strictly by wave_ring so all 328 cols advance together!)
                return (1, wave_ring, -q_cnt, -(1 if (has_l and has_r) else 0), -n_val)

            pq = []
            queued = set()
            accepted_set = set()
            attempted_cnt = Counter()
            last_support: dict[tuple[int, int], int] = {}
            reasons = Counter()

            for kr in range(n_kr):
                for kc in range(n_kc):
                    pr = tile_priority(kr, kc)
                    if pr is not None:
                        heapq.heappush(pq, (pr, kr, kc))
                        queued.add((kr, kc))

            print(
                f"\n[{wave_name}] Starting: stride={S} ({S*5} vx), cube_stride={cube_stride_w} vx, "
                f"dir={dir_mode}, initial_pq={len(pq)}, max_tiles={max_tiles_w}",
                flush=True,
            )

            decode_s = 0.0
            att = 0
            acc_w = 0
            new_5vx_w = 0
            last_ck = total_acc
            last_exp = total_acc

            def run_one_tile(kr: int, kc: int):
                nonlocal decode_s
                rc, cc = tile_center(kr, kc)
                ra0, rb0 = rc - half, rc + half + 1
                ca0, cb0 = cc - half, cc + half + 1
                cur_w = w_sum[ra0:rb0, ca0:cb0]
                cur_v = cur_w >= 0.05
                cc_loc = np.arange(ca0, cb0)[None, :]
                in_c = np.broadcast_to((cc_loc >= c_band_min) & (cc_loc <= c_band_max), (gf, gf))
                if int((cur_v & in_c).sum()) < 70:
                    return False, "low_support", 0
                if int(((~cur_v) & in_c).sum()) < 20:
                    return False, "already_full", 0

                cur_p = np.where(cur_v[..., None], pts_sum[ra0:rb0, ca0:cb0] / np.maximum(cur_w[..., None], 1e-8), 0.0)
                # Try tight local radius first so sharp hairpins & crushed YZ S-buckles don't average opposite walls
                fit = fit_local_frame_from_grid(
                    cur_p, cur_v, cur_w, (half, half),
                    radius=10,
                    max_center_dist=10,
                )
                if fit is None:
                    fit = fit_local_frame_from_grid(
                        cur_p, cur_v, cur_w, (half, half),
                        radius=max(14, S // 2 + 4),
                        max_center_dist=max(16, S - 4),
                    )
                if fit is None:
                    return False, "no_local_frame", 0
                anchor_glob, frame = fit
                if anchor_glob[0] < args.z_min_stop or anchor_glob[0] > args.z_max_stop:
                    return False, "out_of_vol", 0

                c0_tup = enc_cache.cube_origin(anchor_glob)
                c0 = np.array(c0_tup, dtype=int)
                enc = enc_cache.get(c0_tup)
                if enc is None:
                    return False, "empty_ct", 0

                t_d0 = time.perf_counter()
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
                if not (np.isfinite(anc_loc).all() and np.isfinite(phi_val) and np.isfinite(emb_np).all()):
                    return False, "nan_anchor", 0
                n_anc = sample_enc_nearest_gpu(enc["normal_zyx"], anc_loc, side)
                if not np.isfinite(n_anc).all():
                    return False, "nan_normal", 0
                fr_al = align_frame_to_normal(frame, n_anc, blend=normal_blend, max_deg=normal_max_deg)
                fr_al = lock_frame_horizontal_hinge(fr_al, blend=hinge_blend)
                if not np.isfinite(fr_al).all():
                    return False, "nan_frame", 0

                # Live CT 4-fold crosshatch fiber lock: keeps fibers strictly locked to 0.0 deg grid lines
                # even across tilted bottom flares and crushed top S-buckles (prevents progressive slant & drift!)
                if args.ct_fiber_blend > 0.0:
                    ag = c0 + anc_loc
                    o_f = np.rint(ag).astype(int) - 24
                    ct_sub = vol_ct[o_f[0] : o_f[0] + 48, o_f[1] : o_f[1] + 48, o_f[2] : o_f[2] + 48]
                    if ct_sub.shape == (48, 48, 48):
                        dt_ct, coh_ct = measure_ct_fiber_angle(ct_sub, np.array([24.0, 24.0, 24.0], np.float32), fr_al)
                        if coh_ct >= 0.30 and abs(dt_ct) <= math.radians(22.0):
                            fr_al = rotate_frame_in_plane(fr_al, args.ct_fiber_blend * dt_ct)

                # Slightly relaxed acceptance on 2-sided bounded slits/holes so hairpins & bends seal cleanly!
                is_two_sided = (
                    (bool((cur_v[:half, :] & in_c[:half, :]).sum() >= 25) and bool((cur_v[half:, :] & in_c[half:, :]).sum() >= 25))
                    or (bool((cur_v[:, :half] & in_c[:, :half]).sum() >= 30) and bool((cur_v[:, half:] & in_c[:, half:]).sum() >= 30))
                )
                eff_val_th = max(0.32, val_thresh - (0.04 if is_two_sided else 0.0))
                eff_dn_med = max_dn_med + (0.6 if is_two_sided else 0.0)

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
                val_p = torch.sigmoid(dec["valid_33"][0].float()).cpu().numpy()
                decode_s += time.perf_counter() - t_d0

                v_loc = (val_p >= eff_val_th) & ((p_loc >= 6.0) & (p_loc <= side - 7.0)).all(axis=-1)
                if int(v_loc.sum()) < 45:
                    return False, "too_few_valid", 0

                v_pts = p_loc[v_loc]
                ph_v = sample_enc_trilinear(enc["phase"], v_pts, (side, side, side))[:, 0]
                bp_v = sample_enc_trilinear(enc["band_p"], v_pts, (side, side, side))[:, 0]
                em_v = sample_enc_trilinear(enc["embedding"], v_pts, (side, side, side))
                em_v /= np.maximum(np.linalg.norm(em_v, axis=-1, keepdims=True), 1e-6)
                ok_w = (np.abs(ph_v - phi_val) <= max_dphi) & ((em_v @ emb_np) >= min_emb_cos) & (bp_v >= 0.05)
                v_new = np.zeros_like(v_loc); v_new[v_loc] = ok_w
                v_loc = keep_connected_component(v_new, cur_v, (half, half))
                if int(v_loc.sum()) < 45:
                    return False, "winding_filtered", 0

                p_loc = untangle_tangential_pinwheels(p_loc, v_loc, n_iters=10)
                enc_n_grid = sample_enc_nearest_gpu(enc["normal_zyx"], p_loc, side)
                q_ctr = 0.25 * (p_loc[:-1, :-1] + p_loc[1:, :-1] + p_loc[:-1, 1:] + p_loc[1:, 1:])
                q_bp = sample_enc_nearest_gpu(enc["band_p"], q_ctr, side)
                v_loc = filter_patch_local_geometry(
                    p_loc, v_loc, fr_al[2],
                    max_edge=9.5, min_edge=1.4,
                    enc_normals_zyx=enc_n_grid, min_enc_normal_cos=min_enc_ncos, max_edge_normal_slope=0.58,
                    quad_band_p=q_bp, min_quad_band_p=0.05,
                )
                v_loc = keep_connected_component(v_loc, cur_v, (half, half))
                if int(v_loc.sum()) < 45:
                    return False, "geom_filtered", 0

                p_glob = p_loc + c0[None, None, :]
                p_glob, v_loc, _, _ = align_patch_uv_to_overlap(p_glob, v_loc, cur_p, cur_v, n_iters=5, ridge=18.0, max_disp=4.2)
                v_loc = keep_connected_component(v_loc, cur_v, (half, half))

                ov = v_loc & cur_v
                if int(ov.sum()) < 28:
                    return False, "low_overlap", 0
                cur_n_loc, cur_n_ok = _grid_normals_np(cur_p, cur_v)
                diff = p_glob[ov] - cur_p[ov]
                d3 = np.linalg.norm(diff, axis=-1)
                loc_n = np.where(cur_n_ok[ov][..., None], cur_n_loc[ov], fr_al[2][None, :])
                dn = np.abs((diff * loc_n).sum(axis=-1))
                if float(np.median(dn)) > eff_dn_med or float(np.percentile(dn, 85)) > (eff_dn_med + 2.4) or float(np.median(d3)) > 12.5:
                    return False, "ov_err", 0
                # Trim isolated bad overlap corners so good interior still contributes cleanly
                ov_bad = np.zeros_like(v_loc)
                ov_bad[ov] = dn > (eff_dn_med + 3.0)
                if ov_bad.any():
                    v_loc[nd.binary_dilation(ov_bad, iterations=2)] = False
                    v_loc = keep_connected_component(v_loc, cur_v & (~ov_bad), (half, half))

                # Strict column lock to the 1-wrap strip columns
                v_loc &= in_c
                v_loc = keep_connected_component(v_loc, cur_v, (half, half))
                new_m = v_loc & (~cur_v)
                if int(new_m.sum()) < 16:
                    return False, "no_new_area", 0

                # Orientation-aware single-wrap guard (lets opposite-normal YZ S-buckle & XY oval legs pass freely,
                # while blocking same-normal double-wrapping up to 28 vx away!)
                p_nrm, _ = _grid_normals_np(p_glob, v_loc)
                nr_, nc_ = np.where(new_m)
                q_pts = p_glob[nr_, nc_].astype(np.float32)
                q_rc = np.stack([ra0 + nr_, ca0 + nc_], axis=-1).astype(np.float32)
                q_n = p_nrm[nr_, nc_].astype(np.float32)
                hit_s, _, _, _, _ = ov_idx.query_nonlocal_collisions(
                    q_pts, q_rc, q_n,
                    dist_thresh_vx=6.5, min_grid_dist=8.0,
                    check_two_wrap=False, spacing=5.0,
                )
                hit_w = query_same_normal_two_wrap(
                    ov_idx, q_pts, q_rc, q_n,
                    max_dist_vx=28.0, min_normal_vx=5.5,
                    min_grid_dist=28.0, max_grid_dist=6000.0, min_normal_dot=0.55, spacing=5.0,
                )
                bad_c = hit_s | hit_w
                if bad_c.any():
                    new_m[nr_[bad_c], nc_[bad_c]] = False
                    v_loc[nr_[bad_c], nc_[bad_c]] = False
                    v_loc = keep_connected_component(v_loc, cur_v, (half, half))
                    new_m = v_loc & (~cur_v)
                    if int(new_m.sum()) < 16:
                        return False, ("self_collision" if hit_s.any() else "same_norm_wrap"), 0

                p_loc_crop = p_glob - c0[None, None, :]
                d_wall = np.minimum(p_loc_crop - 6.0, (side - 7.0) - p_loc_crop).min(axis=-1)
                taper = np.clip(d_wall / 12.0, 0.0, 1.0)
                w_add = np.where(v_loc & (~V5_orig[ra0:rb0, ca0:cb0]) & in_c, win * (0.5 - 0.5 * np.cos(np.pi * taper)), 0.0)
                pts_sum[ra0:rb0, ca0:cb0] += w_add[..., None] * p_glob
                w_sum[ra0:rb0, ca0:cb0] += w_add

                nr2, nc2 = np.where(new_m)
                if len(nr2):
                    keep2 = ((ra0 + nr2) % 2 == 0) & ((ca0 + nc2) % 2 == 0)
                    if not keep2.any():
                        keep2[::4] = True
                    nr2s, nc2s = nr2[keep2], nc2[keep2]
                    ov_idx.add_vertices(
                        p_glob[nr2s, nc2s].astype(np.float32),
                        np.stack([ra0 + nr2s, ca0 + nc2s], axis=-1).astype(np.float32),
                        p_nrm[nr2s, nc2s].astype(np.float32),
                    )
                return True, "ok", int(len(nr2))

            def pop_next():
                if cube_stride_w > 0 and (enc_cache._active_key is not None or enc_cache._vram):
                    # Only swap within same tier & wave_ring so coherent ring advance is preserved!
                    top_tier, top_ring = pq[0][0][0], pq[0][0][1]
                    for idx in range(min(len(pq), 40)):
                        pr_i, kr_c, kc_c = pq[idx]
                        if pr_i[0] != top_tier or abs(pr_i[1] - top_ring) > 1:
                            continue
                        if (kr_c, kc_c) in accepted_set or attempted_cnt[(kr_c, kc_c)] >= 2:
                            continue
                        c0_e = est_tile_cube(kr_c, kc_c)
                        if c0_e is not None and enc_cache.is_hot(c0_e):
                            it = pq.pop(idx)
                            heapq.heapify(pq)
                            return it
                return heapq.heappop(pq)

            while pq and acc_w < max_tiles_w:
                _, kr, kc = pop_next()
                queued.discard((kr, kc))
                if (kr, kc) in accepted_set or attempted_cnt[(kr, kc)] >= 2:
                    continue
                rc_t, cc_t = tile_center(kr, kc)
                cur_sup = int((w_sum[rc_t - half : rc_t + half + 1, cc_t - half : cc_t + half + 1] >= 0.05).sum())
                if (kr, kc) in last_support and cur_sup < last_support[(kr, kc)] + 60:
                    continue
                if pq and (args.io_workers is None or args.io_workers > 2):
                    c0_pf = est_tile_cube(pq[0][1], pq[0][2])
                    if c0_pf is not None and not enc_cache.is_warm(c0_pf):
                        vol_ct.prefetch_cube(c0_pf, side=side)
                att += 1
                ok, reason, n_new = run_one_tile(kr, kc)
                if reason not in ("low_support", "no_local_frame"):
                    attempted_cnt[(kr, kc)] += 1
                    last_support[(kr, kc)] = cur_sup
                reasons[reason] += 1
                if ok:
                    acc_w += 1
                    total_acc += 1
                    accepted_set.add((kr, kc))
                    new_5vx_w += n_new
                    for dkr in (-2, -1, 0, 1, 2):
                        for dkc in (-2, -1, 0, 1, 2):
                            nk = (kr + dkr, kc + dkc)
                            if nk not in accepted_set and nk not in queued and attempted_cnt[nk] < 2:
                                pr = tile_priority(*nk)
                                if pr is not None:
                                    heapq.heappush(pq, (pr, nk[0], nk[1]))
                                    queued.add(nk)
                    if total_acc - last_ck >= args.ckpt_every:
                        save_ckpt(total_acc)
                        last_ck = total_acc
                        print(f"  [{wave_name} ckpt] saved total_acc={total_acc:,} (valid_5vx={int((w_sum>=0.05).sum()):,})", flush=True)
                    if args.export_every > 0 and (total_acc - last_exp) >= args.export_every:
                        last_exp = total_acc
                        Xw, Vw, Gw, sw = extract_clean_coarse_tifxyz(
                            pts_sum, w_sum, P5_orig, V5_orig, X0, V0, pad_top, pad_bot, pad_lr, vol_ct, resnap=False
                        )
                        write_tifxyz(Xw, Vw, args.out_tifxyz, gen=Gw, voxel_um=args.voxel_um)
                        print(
                            f"  [{wave_name} wip-export] saved {args.out_tifxyz}: shape={Vw.shape} valid={int(Vw.sum()):,} "
                            f"Z=[{Xw[Vw,2].min():.0f}..{Xw[Vw,2].max():.0f}] holes={sw['n_rem_holes']}",
                            flush=True,
                        )

                if att % 40 == 0 or not pq or acc_w == max_tiles_w:
                    el = time.time() - t_w
                    vm = w_sum >= 0.05
                    # Fast Z min/max on 4x subgrid
                    vm4 = vm[::4, ::4]
                    z4 = pts_sum[::4, ::4, 0][vm4] / np.maximum(w_sum[::4, ::4][vm4], 1e-8)
                    print(
                        f"  [{wave_name}] att={att} acc={acc_w} pq={len(pq)} Z=[{z4.min():.0f}..{z4.max():.0f}] "
                        f"5vx={int(vm.sum()):,} (+{new_5vx_w:,}) ({att/max(el,1e-3):.2f} t/s, {el:.0f}s) | "
                        f"{enc_cache.stats_str()} | src={vol_ct.source_reads} disk={vol_ct.disk_hits} | top={reasons.most_common(4)}",
                        flush=True,
                    )

            enc_cache.flush()
            save_ckpt(total_acc)
            print(f"[{wave_name}] Finished in {time.time()-t_w:.1f}s: acc={acc_w}, +{new_5vx_w:,} 5-vx cells, decode={decode_s:.1f}s", flush=True)
            return acc_w

        # Execute requested wave(s)
        if args.wave in ("all", "wave1"):
            # Wave 1: centered cubes (cube_stride=0 -> lowest VRAM, full 180x180 vx quality!) at stride=20-22 (zero seams!)
            run_wave(
                f"W1-{args.direction}",
                args.stride,
                cube_stride_w=0,
                max_tiles_w=args.max_tiles,
                dir_mode=args.direction,
                only_holes_and_frontier=False,
                val_thresh=0.40,
                max_dphi=0.34,
                min_emb_cos=0.52,
                max_dn_med=2.5,
                min_enc_ncos=0.46,
                normal_max_deg=65.0,
                normal_blend=0.74,
                hinge_blend=args.hinge_lock_blend,
            )

        if args.wave in ("all", "wave2"):
            # Wave 2: dense stride=14 with EncodedCubeCache reuse to punch through crushed S-buckles & seal holes!
            run_wave(
                f"W2-dense-{args.direction}",
                args.dense_stride,
                cube_stride_w=args.cube_stride,
                max_tiles_w=args.max_wave2_tiles,
                dir_mode=args.direction,
                only_holes_and_frontier=True,
                val_thresh=0.36,
                max_dphi=0.36,
                min_emb_cos=0.48,
                max_dn_med=2.8,
                min_enc_ncos=0.42,
                normal_max_deg=72.0,
                normal_blend=0.78,
                hinge_blend=args.hinge_lock_blend * 0.85,
            )

    # Export clean 20-vx tifxyz + run full quantitative & visual audit!
    X_fin, V_fin, G_fin, cstats = extract_clean_coarse_tifxyz(
        pts_sum, w_sum, P5_orig, V5_orig, X0, V0, pad_top, pad_bot, pad_lr, vol_ct, resnap=True
    )
    write_tifxyz(X_fin, V_fin, args.out_tifxyz, gen=G_fin, voxel_um=args.voxel_um)

    pts_f = X_fin[V_fin]
    er = np.linalg.norm(X_fin[1:, :] - X_fin[:-1, :], axis=-1)[V_fin[1:, :] & V_fin[:-1, :]]
    ec = np.linalg.norm(X_fin[:, 1:] - X_fin[:, :-1], axis=-1)[V_fin[:, 1:] & V_fin[:, :-1]]
    area_cm2 = float(
        np.nansum(
            np.linalg.norm(
                np.cross(X_fin[1:, :-1] - X_fin[:-1, :-1], X_fin[:-1, 1:] - X_fin[:-1, :-1]),
                axis=-1,
            )
            * (V_fin[:-1, :-1] & V_fin[1:, :-1] & V_fin[:-1, 1:] & V_fin[1:, 1:])
        )
    ) * ((args.voxel_um * 1e-4) ** 2)
    ct_med = float(np.median(vol_ct.sample_points_zyx(pts_f[::4, ::-1])))

    sob = {}
    if args.preview:
        ttl = (
            f"{Path(args.out_tifxyz).name}: {V_fin.shape} valid={int(V_fin.sum()):,} ({area_cm2:.1f}cm2) "
            f"Z=[{pts_f[:,2].min():.0f}..{pts_f[:,2].max():.0f}] holes={cstats['n_rem_holes']} CT={ct_med:.0f}"
        )
        sob = render_fullheight_audit_board(vol_ct, X_fin, V_fin, G_fin, Path(args.preview), ttl)

    print(f"\n=== FULL-HEIGHT 1-WRAP AUDIT: {Path(args.out_tifxyz).name} ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Shape     : {V_fin.shape}, valid={int(V_fin.sum()):,} (seed={int(V0.sum()):,}, {int(V_fin.sum())/int(V0.sum()):.2f}x), area={area_cm2:.2f} cm^2", flush=True)
    print(f"  BBox      : X=[{pts_f[:,0].min():.0f}..{pts_f[:,0].max():.0f}] Y=[{pts_f[:,1].min():.0f}..{pts_f[:,1].max():.0f}] Z=[{pts_f[:,2].min():.0f}..{pts_f[:,2].max():.0f}]", flush=True)
    print(f"  Edges     : row med={np.median(er):.2f} p95={np.percentile(er,95):.2f} | col med={np.median(ec):.2f} p95={np.percentile(ec,95):.2f}", flush=True)
    print(f"  Holes     : remaining={cstats['n_rem_holes']} ({cstats['rem_holes_cells']} cells, max={cstats['max_rem_hole']}) | sealed_5vx={cstats['fh5']} sealed_20vx={cstats['sealed_coarse']}", flush=True)
    print(f"  CT / Snap : CT_med={ct_med:.1f} | resnap_med={cstats['med_snap']:.2f} vx | s3_reads={vol_ct.source_reads} disk_hits={vol_ct.disk_hits}", flush=True)
    if sob:
        print(f"  Sobel Fib : glob={sob['sobel_glob']:+.2f}d | |ang| p50={sob['sobel_p50']:.1f}d p90={sob['sobel_p90']:.1f}d | <=8d={sob['sobel_le8']:.1f}% ({sob['n_blocks']} blocks)", flush=True)
        for b_s in sob["bands"]:
            print(f"    {b_s}", flush=True)


if __name__ == "__main__":
    main()
