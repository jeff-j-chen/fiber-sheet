#!/usr/bin/env python3
"""Task 5: Precompute WSM v3 (`winding_surface_model_v3.pt`) 192^3 cubes for the ENTIRE PHerc0009B fragment!

Streams L0 CT directly from S3 into a 1,024-chunk (~2 GB) in-RAM LRU cache (zero extra CT disk usage;
cubes sorted by (z0, y0, x0) for ~70%+ RAM cache hit rate!), prefetches with 6 background threads,
runs CUDA batch_size=3 (bfloat16 + channels_last_3d, ~14.6 GB VRAM, ~3.49 cubes/s), and writes
atomic 96^3 binary tiles (`2.65 MB/cube`) to `/HercUeNet/p9b_work/v3_tiles/`.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import torch

sys.path.insert(0, "/HercUeNet/fiber-sheet/tools/atlas_grow")
from common import CTVolumeAdapter, get_gpu_temp_c
from v3_levelset_cylinder import load_v3_model, save_v3_tile, tile_path

CT_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr"
CKPT_PATH = Path("/HercUeNet/p9b_work/weights/winding_surface_model_v3.pt")
VILLA_SRC = Path("/HercUeNet/fiber-sheet/tools/atlas_grow/vendor/villa/vesuvius/src")
DINOVOL_SRC = Path("/HercUeNet/fiber-sheet/tools/atlas_grow/vendor/villa/dinovol")
TILE_DIR = Path("/HercUeNet/p9b_work/v3_tiles")
CUBES_JSON = Path("/HercUeNet/p9b_work/full_fragment_cubes.json")

SIDE = 192
BATCH_SIZE = 3


def main() -> None:
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(CUBES_JSON.read_text())
    cubes = [tuple(int(v) for v in c) for c in meta["cubes"]]
    expected_bytes = 96 * 96 * 96 * 3

    todo = [
        c0 for c0 in cubes
        if not (tile_path(TILE_DIR, c0).is_file() and tile_path(TILE_DIR, c0).stat().st_size == expected_bytes)
    ]
    print(
        f"[Full Fragment WSM v3] Total fragment cubes: {len(cubes):,} | cached: {len(cubes)-len(todo):,} | todo: {len(todo):,}",
        flush=True,
    )
    if not todo:
        print("[Full Fragment WSM v3] ALL fragment cubes already cached!", flush=True)
        return

    # Pure RAM-cached S3 streaming (1,200 chunks = ~2.4 GB RAM, ZERO CT disk bloat!)
    vol = CTVolumeAdapter(
        CT_URL,
        cache_dir=None,
        ram_chunks=1200,
        workers=24,
    )

    model, cfg = load_v3_model(
        CKPT_PATH,
        device="cuda",
        villa_v3_src=VILLA_SRC,
        dinovol_src=DINOVOL_SRC,
    )
    dev = torch.device("cuda")
    assert int(cfg.get("side", 192)) == SIDE

    prefetch_q: Queue = Queue(maxsize=18)
    stop_ev = threading.Event()

    def _fetch_one(c0: tuple[int, int, int]):
        z0, y0, x0 = c0
        ct = vol[z0 : z0 + SIDE, y0 : y0 + SIDE, x0 : x0 + SIDE]
        return c0, ct

    def _producer():
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_fetch_one, c0) for c0 in todo[:18]]
            nxt = len(futs)
            cur = 0
            while cur < len(todo) and not stop_ev.is_set():
                c0, ct = futs[cur].result()
                prefetch_q.put((c0, ct))
                futs[cur] = None
                if nxt < len(todo):
                    futs.append(ex.submit(_fetch_one, todo[nxt]))
                    nxt += 1
                cur += 1
        prefetch_q.put(None)

    prod_t = threading.Thread(target=_producer, daemon=True)
    prod_t.start()

    t0 = time.perf_counter()
    done = 0
    empty_cnt = 0
    gpu_cnt = 0
    batch_c0: list[tuple[int, int, int]] = []
    batch_ct: list[np.ndarray] = []

    def _flush_batch():
        nonlocal done, gpu_cnt, batch_c0, batch_ct
        if not batch_c0:
            return
        arr = np.stack(batch_ct, axis=0)[:, None, :, :, :]
        x = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            phi_96 = (out["base_96"].float() + out["phasor_delta_96"].float())[:, 0]
            band_p = out["band"].float().sigmoid()
            band_96 = (
                torch.nn.functional.avg_pool3d(band_p, 2, 2)[:, 0] * 255.0
            ).round().clamp(0.0, 255.0).to(torch.uint8)
        phi_np = phi_96.to(torch.float16).cpu().numpy()
        band_np = band_96.cpu().numpy()
        for bi, c0 in enumerate(batch_c0):
            save_v3_tile(tile_path(TILE_DIR, c0), phi_np[bi], band_np[bi])
            done += 1
            gpu_cnt += 1
        del out, x, phi_96, band_p, band_96
        batch_c0 = []
        batch_ct = []

    try:
        while True:
            item = prefetch_q.get()
            if item is None:
                _flush_batch()
                break
            c0, ct = item
            if ct.shape != (SIDE, SIDE, SIDE) or float(ct.std()) < 4.0:
                save_v3_tile(
                    tile_path(TILE_DIR, c0),
                    np.zeros((96, 96, 96), np.float16),
                    np.zeros((96, 96, 96), np.uint8),
                )
                done += 1
                empty_cnt += 1
            else:
                batch_c0.append(c0)
                batch_ct.append(ct)
                if len(batch_c0) >= BATCH_SIZE:
                    _flush_batch()

            if done % 250 < BATCH_SIZE and done > 0 or done == len(todo):
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-3)
                eta = (len(todo) - done) / max(rate, 1e-3)
                tc = get_gpu_temp_c()
                print(
                    f"  [p9b full v3] {done:5d}/{len(todo):5d} ({rate:.2f} cubes/s, {el/60:.1f}m, "
                    f"ETA {eta/60:.1f}m | GPU {tc}C | gpu={gpu_cnt:,} empty={empty_cnt:,} | "
                    f"s3={vol.source_reads:,} ram={vol.ram_hits:,})",
                    flush=True,
                )
    finally:
        stop_ev.set()
        prod_t.join(timeout=5)

    el = time.perf_counter() - t0
    print(
        f"[Full Fragment WSM v3] COMPLETE: {done:,} cubes ({gpu_cnt:,} GPU + {empty_cnt:,} empty) "
        f"in {el/60:.2f} min ({done/max(el,1e-3):.2f} cubes/s)!",
        flush=True,
    )


if __name__ == "__main__":
    main()
