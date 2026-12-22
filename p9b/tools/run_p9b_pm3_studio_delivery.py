#!/usr/bin/env python3
"""Assemble Zarrs + run Base Studio 2x2 inference on the 7 perfected SLIM-flattened PHerc0009B sheets k = -3 .. +3
and place ALL 7 standard 2x2 figures directly into ONE easy folder: `/HercUeNet/HercUeNet/output/p9b_pm3_2x2/`!
"""
from __future__ import annotations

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

MESH_ROOT = Path("/HercUeNet/HercUeNet/p9b/sheets_pm3_perfect")
OUT_FLAT = Path("/HercUeNet/HercUeNet/output/p9b_pm3_2x2")
OUT_P1_SUB = OUT_FLAT / "p1_p995"
CT_CACHE_BIN = Path("/HercUeNet/p9b_work/ct_cache")
RAW_CACHE_SHM = Path("/dev/shm/p9b_pm3_raw_cache")
PROB_CACHE_DIR = Path("/HercUeNet/HercUeNet/_ves_tmp/p9b_pm3_perfect_prob_cache")
SUMMARY_JSON = OUT_FLAT / "pm3_studio_summary.json"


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


def render_7layer_strip(results: list[dict], out_path: Path) -> None:
    results = sorted(results, key=lambda r: r["k"])
    n = len(results)
    tw, th = 760, 880
    title_h = 56
    gap = 18
    header_h = 84
    cw = n * tw + (n + 1) * gap
    ch = header_h + title_h + th + 2 * gap
    canvas = Image.new("RGB", (cw, ch), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _font(44)
    f_lbl = _font(26)
    draw.text(
        (gap, 18),
        "PHerc0009B Perfected Zero-Hole Exact-PSD-SLIM Sheets (k = -3 .. +3 | Base Studio p1 -> p99.5)",
        fill=(15, 15, 15),
        font=f_hdr,
    )
    for idx, r in enumerate(results):
        x0 = gap + idx * (tw + gap)
        y0 = header_h + gap
        label = f"k={r['k']:+03d} ({r.get('area_cm2', 0):.1f} cm2) | >0.5={100*r['frac_gt_05']:.1f}%"
        draw.text((x0 + 4, y0 + 10), label, fill=(20, 20, 20), font=f_lbl)
        p1_path = Path(r["out_p1"])
        if p1_path.is_file():
            im = Image.open(p1_path)
            im.thumbnail((tw, th), Image.Resampling.BILINEAR)
            ox = x0 + (tw - im.width) // 2
            oy = y0 + title_h + (th - im.height) // 2
            canvas.paste(im, (ox, oy))
            draw.rectangle([x0, y0 + title_h, x0 + tw - 1, y0 + title_h + th - 1], outline=(200, 200, 200), width=2)
    canvas.save(out_path, compress_level=2)
    print(f"[strip] saved 7-layer comparison strip -> {out_path} ({cw}x{ch})", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[-3, -2, -1, 0, 1, 2, 3])
    args = ap.parse_args()

    t_all = time.time()
    OUT_FLAT.mkdir(parents=True, exist_ok=True)
    OUT_P1_SUB.mkdir(parents=True, exist_ok=True)
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("STUDIO_BATCH", "24")

    n_linked = prepare_symlink_cache()
    print(f"[pm3-studio] Symlinked {n_linked:,} cached CT chunks into {RAW_CACHE_SHM}", flush=True)

    vol_base = f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0"
    vol_shape = (9598, 7837, 7837)
    source_um = 8.64

    m_v2 = MESH_ROOT / "manifest_pm3_v2.json"
    m_v1 = MESH_ROOT / "manifest_pm3.json"
    manifest = json.loads(m_v1.read_text()) if m_v1.is_file() else {}
    if m_v2.is_file():
        manifest.update(json.loads(m_v2.read_text()))

    existing = {}
    if SUMMARY_JSON.is_file():
        for r in json.loads(SUMMARY_JSON.read_text()):
            existing[int(r["k"])] = r

    try:
        for idx, k in enumerate(args.ks, 1):
            name = f"p9b_pm3_k{k:+03d}"
            mesh_dir = MESH_ROOT / f"p9b_k{k:+03d}"
            tmp_out = OUT_FLAT / "_work" / name
            tmp_out.mkdir(parents=True, exist_ok=True)
            print(f"\n[{idx}/{len(args.ks)}] ===== {name} (Scale-Inv 2D-BP + Exact PSD SLIM, 0 holes) =====", flush=True)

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

            src_2x2 = tmp_out / f"{name}_studio_base_2x2.png"
            src_p1 = tmp_out / f"{name}_studio_base_p1_p995.png"
            dst_2x2 = OUT_FLAT / f"p9b_k{k:+03d}_studio_base_2x2.png"
            dst_p1 = OUT_P1_SUB / f"p9b_k{k:+03d}_studio_base_p1_p995.png"
            shutil.move(str(src_2x2), str(dst_2x2))
            shutil.move(str(src_p1), str(dst_p1))

            m_info = manifest.get(f"{k:+03d}", {})
            stats["k"] = int(k)
            stats["area_cm2"] = m_info.get("area_cm2")
            stats["interior_holes"] = m_info.get("interior_holes", 0)
            stats["flipped_quads"] = m_info.get("flipped_quads", 0)
            stats["shear_p50_deg"] = m_info.get("shear_p50_deg")
            stats["hb1_sw_pct"] = m_info.get("hb1_sw_pct", m_info.get("hb_sw_pct"))
            stats["hb3_sw_pct"] = m_info.get("hb3_sw_pct")
            stats["band_p50"] = m_info.get("band_p50")
            stats["out_2x2"] = str(dst_2x2)
            stats["out_p1"] = str(dst_p1)
            existing[int(k)] = stats
            SUMMARY_JSON.write_text(json.dumps([existing[kk] for kk in sorted(existing)], indent=2))
    finally:
        shutil.rmtree(OUT_FLAT / "_work", ignore_errors=True)
        if RAW_CACHE_SHM.is_dir():
            shutil.rmtree(RAW_CACHE_SHM, ignore_errors=True)
            print(f"[pm3-studio] Cleaned up {RAW_CACHE_SHM}", flush=True)

    results = [existing[kk] for kk in sorted(existing)]
    render_7layer_strip(results, OUT_FLAT / "p9b_pm3_contact_strip.png")
    print(f"\n[pm3-studio] ALL {len(results)} BASE STUDIO 2x2 FIGURES READY IN {OUT_FLAT} in {(time.time()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
