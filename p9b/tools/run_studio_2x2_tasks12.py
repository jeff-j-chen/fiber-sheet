#!/usr/bin/env python3
"""Tasks 1 & 2: Assemble Zarrs and generate standard Base Studio 2x2 + p1_p995 figures for:
  1) PHerc0125: /HercUeNet/HercUeNet/comb_1wrap_v3_full
  2) PHerc0009B: /HercUeNet/HercUeNet/p9b/20250919125754_wsmv3_snapped

Matches `_ves_tmp/run_comb_pm4_wraps.py` bit-for-bit!
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import zarr
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

REPO = Path("/HercUeNet/HercUeNet")
sys.path.insert(0, str(REPO))

from assemble_test_segments import (
    BUCKET,
    DEFAULT_CHUNK_DEPTH,
    DEFAULT_CHUNK_X,
    DEFAULT_CHUNK_Y,
    EXTRA_VOLUMES,
    render_surface_volume,
)
from utils.fast_figure import RED, _font, colorize, gray_rgb

ZARR_ROOT = REPO / "ves_zarrs2"
MASK_ROOT = REPO / "masks" / "extras"
STUDIO_PY = REPO / ".venv-studio" / "bin" / "python"
STUDIO_CKPT = REPO / "models" / "studio" / "studio-softloss-20261023-ema.safetensors"


def check_depth_order(zpath: Path, name: str) -> bool:
    z = zarr.open(str(zpath), mode="r")
    sub = np.asarray(z[:, ::8, ::8])
    m = sub[14] > 0
    means = [float(sub[l][m].mean()) for l in range(28)]
    peak_z = int(np.argmax(means))
    trough_z = int(np.argmin(means))
    forward = trough_z > peak_z
    print(
        f"[depth] {name}: peak_z={peak_z} ({means[peak_z]:.1f}) "
        f"trough_z={trough_z} ({means[trough_z]:.1f}) -> {'FORWARD' if forward else 'REVERSED'}",
        flush=True,
    )
    return forward


def run_one(
    name: str,
    mesh_dir: Path,
    vol_base: str,
    vol_shape: tuple[int, int, int],
    source_um: float,
    raw_cache_dir: Path,
    prob_cache_dir: Path,
    out_dir: Path,
    cleanup_raw_cache: bool = False,
    force_forward: bool | None = None,
) -> dict:
    t_all = time.time()
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    prob_cache_dir.mkdir(parents=True, exist_ok=True)
    ZARR_ROOT.mkdir(parents=True, exist_ok=True)
    MASK_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_zarr = ZARR_ROOT / f"{name}.zarr"
    mask_path = MASK_ROOT / f"{name}.png"

    # 1) Assemble Zarr + mask (always rebuild if mesh is newer than existing zarr)
    mesh_mtime = max((mesh_dir / f).stat().st_mtime for f in ("x.tif", "y.tif", "z.tif"))
    zarr_ok = out_zarr.is_dir() and mask_path.is_file() and (mask_path.stat().st_mtime >= mesh_mtime)
    if not zarr_ok:
        if out_zarr.is_dir():
            shutil.rmtree(out_zarr)
        t0 = time.time()
        print(f"\n=== [assemble] {name} (source_um={source_um}) ===", flush=True)
        render_surface_volume(
            mesh_dir=str(mesh_dir),
            cache_dir=str(raw_cache_dir),
            vol_base=vol_base,
            vol_shape=vol_shape,
            layers=28,
            normal_step=1.0,
            upsample_factor=20,
            workers=24,
            out_zarr=str(out_zarr),
            out_id=name,
            chunk_depth=DEFAULT_CHUNK_DEPTH,
            chunk_y=DEFAULT_CHUNK_Y,
            chunk_x=DEFAULT_CHUNK_X,
            crop_valid=True,
            mask_dir=str(MASK_ROOT),
            output_dtype="|u1",
            reverse_depth=False,
            source_um=source_um,
        )
        print(f"[assemble] {name} done in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[assemble] {name} already up-to-date, skipping", flush=True)

    if cleanup_raw_cache and raw_cache_dir.is_dir():
        shutil.rmtree(raw_cache_dir, ignore_errors=True)

    # 2) Depth check & Base Studio inference
    forward = check_depth_order(out_zarr, name)
    if force_forward is not None and forward != force_forward:
        print(f"[depth] {name}: overriding depth order -> {'FORWARD' if force_forward else 'REVERSED'} (force_forward={force_forward})", flush=True)
        forward = force_forward
    z = zarr.open(str(out_zarr), mode="r")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    h, w = mask.shape

    planes = np.asarray(z[5:21]) if forward else np.asarray(z[7:23])[::-1].copy()
    ct_src = planes[4:12]
    ct_max8 = np.clip(ct_src.max(axis=0).astype(np.float32), 0, 200) / 200.0 * 255.0
    ct_u8 = np.where(mask, np.rint(ct_max8), 0).astype(np.uint8)

    prob_path = prob_cache_dir / f"{name}_studio_base_prob.npy"
    prob_ok = prob_path.is_file() and (prob_path.stat().st_mtime >= mask_path.stat().st_mtime)
    if not prob_ok:
        shm_planes = Path(f"/dev/shm/{name}_planes16.npy")
        np.save(shm_planes, planes)
        del planes
        gc.collect()
        code = f"""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, {str(REPO / "utils")!r})
import predict_studio as ps

vol = np.load({str(shm_planes)!r}, mmap_mode="r", allow_pickle=False)
h, w = vol.shape[-2:]
active = (np.asarray(vol) > 0).any(0)
model = ps.load_model({str(STUDIO_CKPT)!r}, "cuda")
win = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(96) + 0.5) / 96)
kernel = (win[:, None] * win[None, :]).astype(np.float32)
res, wt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
ys = sorted(set(list(range(0, h, 64)) + [max(h - 96, 0)]))
xs = sorted(set(list(range(0, w, 64)) + [max(w - 96, 0)]))
coords = [(y, x) for y in ys for x in xs if active[y:min(h, y + 96), x:min(w, x + 96)].any()]
t0 = time.time()
bs_env = int(os.environ.get("STUDIO_BATCH", "16"))
with torch.inference_mode():
    for i in range(0, len(coords), bs_env):
        batch = coords[i:i + bs_env]
        raw = np.stack([ps.crop(vol, y - 16, x - 16) for y, x in batch])
        ten = torch.from_numpy(raw[:, None]).to(device="cuda", dtype=torch.float32).clamp_(0, 200).div_(255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ten)
        probs = logits[:, 0, 16:112, 16:112].float().sigmoid().cpu().numpy()
        for (y, x), p in zip(batch, probs):
            hh, ww = min(96, h - y), min(96, w - x)
            res[y:y + hh, x:x + ww] += p[:hh, :ww] * kernel[:hh, :ww]
            wt[y:y + hh, x:x + ww] += kernel[:hh, :ww]
out = np.where(wt > 0, res / np.maximum(wt, 1e-12), 0.0).astype(np.float32)
out[~active] = 0.0
np.save({str(prob_path)!r}, out)
print(f"[infer] {name}: {{len(coords)}} tiles in {{time.time()-t0:.1f}}s", flush=True)
"""
        env = dict(**os.environ)
        env["PYTHONPATH"] = str(REPO / ".venv-studio" / "lib" / "python3.11" / "site-packages")
        subprocess.run([str(STUDIO_PY), "-c", code], check=True, env=env)
        shm_planes.unlink(missing_ok=True)
    else:
        del planes

    # 3) Render standard 2x2 + standalone p1_p995
    prob = np.load(prob_path)
    prob[~mask] = 0.0
    vals = prob[mask]
    p1, p995 = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.5))
    stats = {
        "name": name,
        "shape": [28, h, w],
        "active_px": int(mask.sum()),
        "mean": round(float(vals.mean()), 4),
        "frac_gt_05": round(float((vals > 0.5).mean()), 4),
        "p1": round(p1, 4),
        "p995": round(p995, 4),
        "forward_depth": forward,
    }
    print(f"[stats] {name}: {stats}", flush=True)

    out_p1 = out_dir / f"{name}_studio_base_p1_p995.png"
    out_2x2 = out_dir / f"{name}_studio_base_2x2.png"

    prob_nan = np.where(mask, prob, np.nan)
    panel_raw = colorize(prob_nan, cmap="gray_r", vmin=0.0, vmax=1.0)
    panel_norm = colorize(prob_nan, cmap="gray_r", vmin=p1, vmax=max(p995, p1 + 1e-4))
    a70 = np.clip(0.55 * ct_u8.astype(np.float32) * (1.0 - 0.70 * prob) + 255.0 * 0.70 * prob, 0, 255)
    a70 = np.where(mask, np.rint(a70), 0).astype(np.uint8)
    panel_a70 = gray_rgb(a70)
    panel_ct = gray_rgb(ct_u8)

    Image.fromarray(panel_norm).save(out_p1, compress_level=1)

    # Scale title font gracefully for narrow/wide panels
    scale_f = min(1.0, w / 5500.0)
    gap = max(80, int(round(160 * scale_f)))
    title_h = max(180, int(round(300 * scale_f)))
    font_t = _font(max(90, int(round(170 * scale_f))))
    font_b = _font(max(80, int(round(140 * scale_f))))
    fig_w, fig_h = 2 * w + 3 * gap, 2 * (title_h + h) + 3 * gap
    canvas = np.full((fig_h, fig_w, 3), 255, dtype=np.uint8)
    px_per_cm = 10000.0 / 9.362

    panels = [
        (0, 0, f"{name} | Studio base (raw)", panel_raw, False),
        (0, 1, f"Studio base | p1({p1:.2f})->p99.5({p995:.2f})", panel_norm, False),
        (1, 0, "Studio base | a70 over CT", panel_a70, True),
        (1, 1, "raw CT 8-depth max", panel_ct, True),
    ]
    for r, c, title, img, add_bar in panels:
        y0, x0 = gap + r * (title_h + h + gap), gap + c * (w + gap)
        patch = Image.new("RGB", (w, title_h), (255, 255, 255))
        ImageDraw.Draw(patch).text((w // 2, title_h - 32), title, fill=(15, 15, 15), font=font_t, anchor="mb")
        canvas[y0 : y0 + title_h, x0 : x0 + w] = np.asarray(patch)
        p_panel = img.copy()
        if add_bar:
            pad = min(260, w // 10, h // 10)
            bx1, by = w - pad, h - pad
            bx0 = max(10, int(bx1 - px_per_cm))
            t = 30
            cv2.rectangle(p_panel, (bx0, by - t), (bx1, by), RED, -1)
            by0_box = max(0, by - 240)
            bx0_box = max(0, bx0 - 30)
            bx1_box = min(w, bx1 + 30)
            bpatch = Image.fromarray(p_panel[by0_box:by, bx0_box:bx1_box])
            ImageDraw.Draw(bpatch).text((30, (by - by0_box) - t - 20), "1 cm", fill=RED, font=font_b, anchor="lb")
            p_panel[by0_box:by, bx0_box:bx1_box] = np.asarray(bpatch)
        canvas[y0 + title_h : y0 + title_h + h, x0 : x0 + w] = p_panel

    Image.fromarray(canvas).save(out_2x2, compress_level=1)
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=2))
    print(f"[done] {name}: saved {out_2x2} and {out_p1} in {time.time() - t_all:.1f}s", flush=True)
    del canvas, panel_raw, panel_norm, panel_a70, panel_ct, prob, ct_u8
    gc.collect()
    return stats


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "125", "p9b", "p9b_v2", "p9b_v3"], default="all")
    args = ap.parse_args()

    if args.only in ("all", "125"):
        vol125_base, vol125_shape_s = EXTRA_VOLUMES["PHerc0125"]
        vol125_shape = tuple(int(v) for v in vol125_shape_s.split(","))
        run_one(
            name="comb_1wrap_v3_full",
            mesh_dir=REPO / "comb_1wrap_v3_full",
            vol_base=vol125_base,
            vol_shape=vol125_shape,
            source_um=9.362,
            raw_cache_dir=REPO / "_ves_tmp" / "comb_1wrap_full_cache",
            prob_cache_dir=REPO / "_ves_tmp" / "comb_1wrap_full_cache",
            out_dir=REPO / "output" / "comb_1wrap_v3_full",
            cleanup_raw_cache=False,
        )

    if args.only in ("all", "p9b"):
        run_one(
            name="p9b_20250919125754_wsmv3_snapped",
            mesh_dir=REPO / "p9b" / "20250919125754_wsmv3_snapped",
            vol_base=f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
            vol_shape=(9598, 7837, 7837),
            source_um=8.64,
            raw_cache_dir=Path("/dev/shm/p9b_render_raw_cache"),
            prob_cache_dir=Path("/HercUeNet/p9b_work/studio_probs"),
            out_dir=REPO / "output" / "p9b_20250919125754_wsmv3_snapped",
            cleanup_raw_cache=True,
        )

    if args.only == "p9b_v2":
        run_one(
            name="p9b_20250919125754_wsmv3_v2_fixed_ext",
            mesh_dir=REPO / "p9b" / "20250919125754_wsmv3_v2_fixed_ext",
            vol_base=f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
            vol_shape=(9598, 7837, 7837),
            source_um=8.64,
            raw_cache_dir=Path("/dev/shm/p9b_v2_render_raw_cache"),
            prob_cache_dir=Path("/HercUeNet/p9b_work/studio_probs"),
            out_dir=REPO / "output" / "p9b_20250919125754_wsmv3_v2_fixed_ext",
            cleanup_raw_cache=True,
        )

    if args.only == "p9b_v3":
        run_one(
            name="p9b_20250919125754_wsmv3_v3_perfect",
            mesh_dir=REPO / "p9b" / "20250919125754_wsmv3_v3_perfect",
            vol_base=f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
            vol_shape=(9598, 7837, 7837),
            source_um=8.64,
            raw_cache_dir=Path("/dev/shm/p9b_v3_render_raw_cache"),
            prob_cache_dir=Path("/HercUeNet/p9b_work/studio_probs"),
            out_dir=REPO / "output" / "p9b_20250919125754_wsmv3_v3_perfect",
            cleanup_raw_cache=True,
        )


if __name__ == "__main__":
    import os
    main()
