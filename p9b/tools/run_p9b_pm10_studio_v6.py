#!/usr/bin/env python3
"""Assemble Zarrs + run Base Studio 2x2 inference on PHerc0009B v6 sheets k = -10 .. +10
into ONE clean folder: `/HercUeNet/HercUeNet/output/p9b_pm10_v6_2x2/` + 3x7 21-layer contact sheet!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, "/HercUeNet/HercUeNet")
sys.path.insert(0, "/HercUeNet/p9b_work")

from assemble_test_segments import BUCKET
from run_studio_2x2_tasks12 import run_one
from utils.fast_figure import _font

MESH_ROOT = Path("/HercUeNet/HercUeNet/p9b/sheets_full_v6")
PM3_OUT = Path("/HercUeNet/HercUeNet/output/p9b_pm3_2x2")
OUT_FLAT = Path("/HercUeNet/HercUeNet/output/p9b_pm10_v6_2x2")
OUT_P1_SUB = OUT_FLAT / "p1_p995"
CT_CACHE_BIN = Path("/HercUeNet/p9b_work/ct_cache")
RAW_CACHE_SHM = Path("/dev/shm/p9b_pm10_v6_raw_cache")
PROB_CACHE_DIR = Path("/HercUeNet/HercUeNet/_ves_tmp/p9b_pm10_v6_prob_cache")
SUMMARY_JSON = OUT_FLAT / "pm10_studio_v6_summary.json"
MANIFEST_JSON = MESH_ROOT / "manifest_full_v6.json"


def prepare_symlink_cache() -> int:
    RAW_CACHE_SHM.mkdir(parents=True, exist_ok=True)
    n_linked = 0
    if CT_CACHE_BIN.is_dir():
        for entry in os.scandir(CT_CACHE_BIN):
            if entry.name.endswith(".bin"):
                dst = RAW_CACHE_SHM / (entry.name[:-4] + ".raw")
                if not dst.exists():
                    try:
                        os.symlink(entry.path, dst)
                        n_linked += 1
                    except FileExistsError:
                        pass
    return n_linked


def render_contact_grid(results: list[dict], out_path: Path, ncols: int = 7) -> None:
    results = sorted(results, key=lambda r: r["k"])
    n = len(results)
    if n == 0:
        return
    nrows = (n + ncols - 1) // ncols
    tw, th = 640, 740
    title_h = 48
    gap = 16
    header_h = 84
    cw = ncols * tw + (ncols + 1) * gap
    ch = header_h + nrows * (title_h + th + gap) + gap
    canvas = Image.new("RGB", (cw, ch), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _font(42)
    f_lbl = _font(22)
    draw.text(
        (gap, 18),
        f"PHerc0009B Zero-Hole Exact-PSD-SLIM v6 Sheets (k = {results[0]['k']:+03d} .. {results[-1]['k']:+03d} | Base Studio p1 -> p99.5)",
        fill=(15, 15, 15),
        font=f_hdr,
    )
    for idx, r in enumerate(results):
        row = idx // ncols
        col = idx % ncols
        x0 = gap + col * (tw + gap)
        y0 = header_h + gap + row * (title_h + th + gap)
        area = r.get("area_cm2") or 0.0
        hb3 = r.get("hb3_sw_pct")
        hb3_s = f" | 3h={hb3:.2f}%" if hb3 is not None else ""
        label = f"k={r['k']:+03d} ({area:.1f} cm2) >0.5={100*r['frac_gt_05']:.1f}%{hb3_s}"
        draw.text((x0 + 4, y0 + 10), label, fill=(20, 20, 20), font=f_lbl)
        p1_path = Path(r["out_p1"])
        if p1_path.is_file():
            im = Image.open(p1_path)
            im.thumbnail((tw, th), Image.Resampling.BILINEAR)
            ox = x0 + (tw - im.width) // 2
            oy = y0 + title_h + (th - im.height) // 2
            canvas.paste(im, (ox, oy))
            draw.rectangle([x0, y0 + title_h, x0 + tw - 1, y0 + title_h + th - 1],
                           outline=(200, 200, 200), width=2)
    canvas.save(out_path, compress_level=2)
    print(f"[grid] saved {n}-layer contact sheet -> {out_path} ({cw}x{ch})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=list(range(-10, 11)))
    ap.add_argument("--reuse-unchanged", type=int, nargs="*", default=[-3, -2, 0, 1],
                    help="Copy already-verified unchanged Base Studio 2x2s from p9b_pm3_2x2")
    ap.add_argument("--drop-zarr-after", action="store_true",
                    help="Remove assembled zarr after rendering 2x2 to conserve disk")
    args = ap.parse_args()

    t_all = time.time()
    OUT_FLAT.mkdir(parents=True, exist_ok=True)
    OUT_P1_SUB.mkdir(parents=True, exist_ok=True)
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("STUDIO_BATCH", "24")

    n_linked = prepare_symlink_cache()
    print(f"[pm10-studio] Symlinked {n_linked:,} cached CT chunks into {RAW_CACHE_SHM}", flush=True)

    vol_base = f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0"
    vol_shape = (9598, 7837, 7837)
    source_um = 8.64

    manifest = json.loads(MANIFEST_JSON.read_text()) if MANIFEST_JSON.is_file() else {}
    pm3_sum = {}
    if (PM3_OUT / "pm3_studio_summary.json").is_file():
        for r in json.loads((PM3_OUT / "pm3_studio_summary.json").read_text()):
            pm3_sum[int(r["k"])] = r

    existing = {}
    if SUMMARY_JSON.is_file():
        for r in json.loads(SUMMARY_JSON.read_text()):
            existing[int(r["k"])] = r

    reuse_set = set(args.reuse_unchanged or [])
    try:
        for idx, k in enumerate(args.ks, 1):
            dst_2x2 = OUT_FLAT / f"p9b_k{k:+03d}_studio_base_2x2.png"
            dst_p1 = OUT_P1_SUB / f"p9b_k{k:+03d}_studio_base_p1_p995.png"

            if k in reuse_set and k in pm3_sum:
                s2 = PM3_OUT / f"p9b_k{k:+03d}_studio_base_2x2.png"
                sp = PM3_OUT / "p1_p995" / f"p9b_k{k:+03d}_studio_base_p1_p995.png"
                if s2.is_file() and sp.is_file():
                    shutil.copy2(s2, dst_2x2)
                    shutil.copy2(sp, dst_p1)
                    st = dict(pm3_sum[k])
                    st["out_2x2"] = str(dst_2x2)
                    st["out_p1"] = str(dst_p1)
                    st["reused_from_pm3"] = True
                    existing[int(k)] = st
                    SUMMARY_JSON.write_text(json.dumps([existing[kk] for kk in sorted(existing)], indent=2))
                    print(f"[{idx}/{len(args.ks)}] [k={k:+03d}] reused verified v5 Base Studio 2x2 (>0.5={100*st['frac_gt_05']:.1f}%)", flush=True)
                    continue

            name = f"p9b_v6_k{k:+04d}"
            mesh_dir = MESH_ROOT / f"p9b_k{k:+04d}"
            if not (mesh_dir / "x.tif").is_file():
                print(f"[{idx}/{len(args.ks)}] [k={k:+03d}] MISSING {mesh_dir}, skipping", flush=True)
                continue

            tmp_out = OUT_FLAT / "_work" / name
            tmp_out.mkdir(parents=True, exist_ok=True)
            print(f"\n[{idx}/{len(args.ks)}] ===== {name} (v6 Zero-Hole Exact-PSD-SLIM) =====", flush=True)

            stats = run_one(
                name=name,
                mesh_dir=mesh_dir,
                vol_base=vol_base,
                vol_shape=vol_shape,
                source_um=source_um,
                raw_cache_dir=RAW_CACHE_SHM,
                prob_cache_dir=PROB_CACHE_DIR,
                out_dir=tmp_out,
                cleanup_raw_cache=False,
                force_forward=True,
            )

            shutil.move(str(tmp_out / f"{name}_studio_base_2x2.png"), str(dst_2x2))
            shutil.move(str(tmp_out / f"{name}_studio_base_p1_p995.png"), str(dst_p1))

            # Also mirror updated -1, +2, +3 back into p9b_pm3_2x2 so pm3 folder stays up to date!
            if -3 <= k <= 3 and PM3_OUT.is_dir():
                shutil.copy2(dst_2x2, PM3_OUT / f"p9b_k{k:+03d}_studio_base_2x2.png")
                shutil.copy2(dst_p1, PM3_OUT / "p1_p995" / f"p9b_k{k:+03d}_studio_base_p1_p995.png")

            m_info = manifest.get(f"{k:+04d}", {})
            stats["k"] = int(k)
            stats["area_cm2"] = m_info.get("area_cm2")
            stats["interior_holes"] = m_info.get("interior_holes", 0)
            stats["flipped_quads"] = m_info.get("flipped_quads", 0)
            stats["shear_p50_deg"] = m_info.get("shear_p50_deg")
            stats["hb1_sw_pct"] = m_info.get("hb1_sw_pct")
            stats["hb3_sw_pct"] = m_info.get("hb3_sw_pct")
            stats["band_p50"] = m_info.get("band_p50")
            stats["out_2x2"] = str(dst_2x2)
            stats["out_p1"] = str(dst_p1)
            existing[int(k)] = stats
            SUMMARY_JSON.write_text(json.dumps([existing[kk] for kk in sorted(existing)], indent=2))

            if args.drop_zarr_after:
                zp = Path("/HercUeNet/HercUeNet/ves_zarrs2") / f"{name}.zarr"
                if zp.is_dir():
                    shutil.rmtree(zp, ignore_errors=True)
    finally:
        shutil.rmtree(OUT_FLAT / "_work", ignore_errors=True)
        if RAW_CACHE_SHM.is_dir():
            shutil.rmtree(RAW_CACHE_SHM, ignore_errors=True)
            print(f"[pm10-studio] Cleaned up {RAW_CACHE_SHM}", flush=True)

    results = [existing[kk] for kk in sorted(existing)]
    render_contact_grid(results, OUT_FLAT / "p9b_pm10_v6_contact_sheet.png", ncols=7)
    print(f"\n[pm10-studio] ALL {len(results)} BASE STUDIO 2x2 FIGURES READY IN {OUT_FLAT} in {(time.time()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
