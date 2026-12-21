"""Shared portable utilities for the `atlas_grow` winding-surface toolkit.

Provides:
  - `setup_atlas_imports()`: locates `vesuvius` (`atlas_surface`) and `dinovol` from CLI args,
    environment variables (`ATLAS_VESUVIUS_SRC`, `ATLAS_DINOVOL_SRC`), or `vendor/`.
  - `load_atlas_model()`: loads an `AtlasSurfaceModel` checkpoint cleanly without pulling in heavy
    unused `vesuvius` / `vc_reader` dependencies, with optional GPU thermal governor.
  - `CTVolumeAdapter`: unified ZYX sliceable volume reader supporting standard Zarr stores (local
    or remote HTTP/S3 via `zarr`) AND raw uncompressed 128^3 uint8 chunk directories, with optional
    local disk chunk caching, zero-chunk integrity protection, and gentle I/O throttling.
  - CT 4-fold crosshatch fiber orientation measurement & in-plane frame/surface rotation.
  - Strictly flat-only 5-vx pinhole sealing (never bridges curved S-bends or cracks).
  - Standalone VC3D `tifxyz` reader and writer (generates valid `meta.json` with no template folder).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"


# ---------------------------------------------------------------------------
# 1. Dependency discovery & AtlasSurfaceModel loader
# ---------------------------------------------------------------------------

def setup_atlas_imports(
    vesuvius_src: str | Path | None = None,
    dinovol_src: str | Path | None = None,
) -> tuple[Path, Path]:
    """Ensure `vesuvius.neural_tracing.winding_models.atlas_surface` and `dinovol` are importable."""
    v_candidates = [
        vesuvius_src,
        os.environ.get("ATLAS_VESUVIUS_SRC"),
        VENDOR / "villa" / "vesuvius" / "src",
        VENDOR / "villa_wind" / "vesuvius" / "src",
    ]
    d_candidates = [
        dinovol_src,
        os.environ.get("ATLAS_DINOVOL_SRC"),
        VENDOR / "atlas-mini-h" / "villa" / "dinovol",
        VENDOR / "villa" / "dinovol",
    ]

    v_path = next((Path(p).expanduser().resolve() for p in v_candidates if p and (Path(p).expanduser() / "vesuvius" / "neural_tracing" / "winding_models" / "atlas_surface" / "patch_grow.py").is_file()), None)
    d_path = next((Path(p).expanduser().resolve() for p in d_candidates if p and Path(p).expanduser().is_dir()), None)

    if v_path is None:
        raise FileNotFoundError(
            "Could not locate `vesuvius/src` containing `atlas_surface/patch_grow.py`.\n"
            "Run `python tools/atlas_grow/setup_atlas_deps.py` or set `ATLAS_VESUVIUS_SRC` / `--vesuvius-src`."
        )
    if d_path is None:
        raise FileNotFoundError(
            "Could not locate `dinovol` source directory.\n"
            "Run `python tools/atlas_grow/setup_atlas_deps.py` or set `ATLAS_DINOVOL_SRC` / `--dinovol-src`."
        )

    for p in (str(v_path), str(d_path)):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Lightweight stubs avoid importing optional heavy top-level packages (`vc_reader`, full `vesuvius.__init__`).
    if "vc_reader" not in sys.modules:
        _m = types.ModuleType("vc_reader")
        _m.tifxyz = types.SimpleNamespace(Surface=object)
        sys.modules["vc_reader"] = _m
        sys.modules["vc_reader.tifxyz"] = _m.tifxyz

    if "vesuvius" not in sys.modules:
        _pkg = types.ModuleType("vesuvius")
        _pkg.__path__ = [str(v_path / "vesuvius")]
        sys.modules["vesuvius"] = _pkg
    for _sub in ("neural_tracing", "neural_tracing.winding_models"):
        _nm = "vesuvius." + _sub
        if _nm not in sys.modules:
            _mm = types.ModuleType(_nm)
            _mm.__path__ = [str(v_path / "vesuvius" / _sub.replace(".", "/"))]
            sys.modules[_nm] = _mm

    return v_path, d_path


def get_gpu_temp_c() -> int | None:
    """Query current GPU temperature in Celsius via `nvidia-smi` (returns None if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


def wrap_model_thermal_governor(
    model: Any,
    rest_s: float = 0.0,
    max_temp_c: int = 0,
    cool_to_c: int = 70,
    check_every: int = 6,
    empty_cache_every: int = 50,
) -> dict[str, int]:
    """Optionally throttle `model.encode_cube` with per-cube rest, thermal pauses, and periodic cache defrag.

    Calls `torch.cuda.empty_cache()` only every `empty_cache_every` cubes (default 50, ~13 ms/cube amortized)
    to prevent WSL2 WDDM allocator fragmentation over multi-hour runs without paying the +800 ms/cube penalty
    of per-cube teardown.
    """
    import torch

    state = {"calls": 0, "pauses": 0}
    if rest_s <= 0 and max_temp_c <= 0 and empty_cache_every <= 0:
        return state

    orig_encode = model.encode_cube
    check_every = max(1, int(check_every))

    def gentle_encode(ct_t):
        state["calls"] += 1
        if state["calls"] > 1:
            if empty_cache_every > 0 and state["calls"] % empty_cache_every == 0:
                torch.cuda.empty_cache()
            if rest_s > 0:
                time.sleep(rest_s)
            if max_temp_c > 0 and state["calls"] % check_every == 0:
                tc = get_gpu_temp_c()
                if tc is not None and tc >= max_temp_c:
                    state["pauses"] += 1
                    print(f"  [thermal] GPU {tc}C >= {max_temp_c}C — cooling to <={cool_to_c}C...", flush=True)
                    for _ in range(24):
                        time.sleep(5.0)
                        tn = get_gpu_temp_c()
                        if tn is None or tn <= cool_to_c:
                            print(f"  [thermal] resumed at {tn}C", flush=True)
                            break
        return orig_encode(ct_t)

    # Wrap `model.encode_cube` directly (hooking `_compiled_encode_cube` alone is bypassed by `_encode_cube_impl`).
    model.encode_cube = gentle_encode
    if hasattr(model, "_compiled_encode_cube"):
        model._compiled_encode_cube = gentle_encode
    return state


def load_atlas_model(
    checkpoint: str | Path | None = None,
    device: str = "cuda",
    vesuvius_src: str | Path | None = None,
    dinovol_src: str | Path | None = None,
    use_ema: bool = True,
    channels_last_3d: bool = True,
    compile_encoder: bool = False,
):
    """Load an `AtlasSurfaceModel` checkpoint using `patch_grow.load_surface_model`.

    Enables `channels_last_3d` on CUDA by default (~1.4-2.5x faster 3D convs, zero compile delay,
    zero numeric change). Pass `compile_encoder=True` to also `torch.compile` `model.encode_cube`
    (recommended for long runs of 100+ cubes).
    """
    import torch

    ckpt = checkpoint or os.environ.get("ATLAS_CHECKPOINT")
    if not ckpt:
        raise ValueError(
            "No checkpoint provided. Pass `--checkpoint /path/to/atlas_joint_*.pt` "
            "or set the `ATLAS_CHECKPOINT` environment variable."
        )
    ckpt_path = Path(ckpt).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    setup_atlas_imports(vesuvius_src=vesuvius_src, dinovol_src=dinovol_src)
    from vesuvius.neural_tracing.winding_models.atlas_surface import patch_grow as pg

    model = pg.load_surface_model(str(ckpt_path), device=device, use_ema=use_ema, compile_encoder=False)
    dev = torch.device(device)
    if channels_last_3d and dev.type == "cuda" and hasattr(model, "enable_channels_last_3d"):
        model.enable_channels_last_3d()
    if compile_encoder and dev.type == "cuda" and hasattr(torch, "compile"):
        compiled_fn = torch.compile(model.encode_cube, mode="default")
        model.encode_cube = compiled_fn
        model._compiled_encode_cube = compiled_fn
    return model


# ---------------------------------------------------------------------------
# 2. Universal CT Volume Adapter (Zarr v2/v3, remote URLs, or raw 128^3 chunks)
# ---------------------------------------------------------------------------

class CTVolumeAdapter:
    """Sliceable `(Z, Y, X)` uint8 CT volume adapter with optional local disk cache & I/O throttling.

    Supports:
      - Standard Zarr array or OME-Zarr group (auto-selects level `'0'` if a group is given),
        including local paths and HTTP/S3 URLs supported by `zarr`.
      - Raw uncompressed `128^3` uint8 chunk directories (`<dir>/kz/ky/kx`), auto-detected when
        `.zarray`/`zarr.json` is absent or `--raw-chunks` is set.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        zarr_level: str = "0",
        z_min: int | None = None,
        z_max: int | None = None,
        cache_dir: str | Path | None = None,
        ram_chunks: int = 384,
        io_sleep_s: float = 0.0,
        raw_chunk_size: int = 128,
        workers: int | None = None,
    ):
        self.source = str(source)
        self.ram_cap = int(ram_chunks)
        self.io_sleep_s = float(io_sleep_s)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.source_reads = 0
        self.disk_hits = 0
        self.ram_hits = 0
        self.http_404s = 0

        self._zarr_arr = None
        self._raw_dir: Path | None = None
        self._http_raw_base: str | None = None

        src_path = Path(self.source).expanduser()
        is_remote = self.source.startswith("http://") or self.source.startswith("https://")
        n_workers = workers if workers is not None else (1 if self.io_sleep_s > 0 else (12 if is_remote else 4))
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(n_workers))) if n_workers > 1 else None
        has_zarr_meta = (
            ("://" in self.source)
            or (src_path / ".zarray").is_file()
            or (src_path / ".zgroup").is_file()
            or (src_path / "zarr.json").is_file()
        )

        # Fast-path direct HTTP/S3 reader for uncompressed uint8 OME-Zarr volumes (zero zarr/fsspec overhead,
        # atomic PID-safe NVMe caching, and .empty negative caching for exterior 404 air chunks).
        if is_remote:
            raw_meta = self._probe_http_raw_zarr(self.source, zarr_level)
            if raw_meta is not None:
                self._http_raw_base, self.shape, self.chunk_size = raw_meta
                self.z_min = int(z_min) if z_min is not None else 0
                self.z_max = int(z_max) if z_max is not None else self.shape[0]
                return

        if has_zarr_meta:
            import zarr

            obj = zarr.open(self.source, mode="r")
            if hasattr(obj, "keys") and zarr_level in obj:
                obj = obj[zarr_level]
            self._zarr_arr = obj
            self.shape = tuple(int(s) for s in obj.shape)
            self.chunk_size = tuple(int(c) for c in obj.chunks)
            self.z_min = int(z_min) if z_min is not None else 0
            self.z_max = int(z_max) if z_max is not None else self.shape[0]
        else:
            # Raw uncompressed chunk directory (<root>/0/kz/ky/kx or <root>/kz/ky/kx)
            raw_root = src_path / zarr_level if (src_path / zarr_level).is_dir() else src_path
            if not raw_root.is_dir():
                raise FileNotFoundError(f"CT source not found: {self.source}")
            self._raw_dir = raw_root
            C = int(raw_chunk_size)
            self.chunk_size = (C, C, C)
            kz_dirs = sorted(int(d.name) for d in raw_root.iterdir() if d.is_dir() and d.name.isdigit())
            if not kz_dirs:
                raise ValueError(f"No numeric chunk subdirectories found under raw CT dir: {raw_root}")
            self.z_min = int(z_min) if z_min is not None else kz_dirs[0] * C
            self.z_max = int(z_max) if z_max is not None else (kz_dirs[-1] + 1) * C
            self.shape = (max(self.z_max, (kz_dirs[-1] + 1) * C), 8192, 8192)

    @staticmethod
    def _probe_http_raw_zarr(url: str, zarr_level: str) -> tuple[str, tuple[int, int, int], tuple[int, int, int]] | None:
        """Detect uncompressed uint8 Zarr v2 over HTTP/S3 (like Vesuvius open-data S3 volumes)."""
        import urllib.request

        base = url.rstrip("/")
        candidates = [f"{base}/{zarr_level}", base]
        for cand in candidates:
            try:
                raw = urllib.request.urlopen(f"{cand}/.zarray", timeout=10).read()
                meta = json.loads(raw.decode("utf-8"))
                if meta.get("compressor") is None and str(meta.get("dtype", "")) in ("|u1", "uint8") and len(meta.get("shape", [])) == 3:
                    shape = tuple(int(s) for s in meta["shape"])
                    chunks = tuple(int(c) for c in meta["chunks"])
                    return cand, shape, chunks
            except Exception:
                continue
        return None

    def _get_http_session(self):
        if not hasattr(self._tls, "sess"):
            try:
                import requests
                self._tls.sess = requests.Session()
            except Exception:
                self._tls.sess = None
        return self._tls.sess

    def _fetch_chunk_uncached(self, key: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray | None]:
        kz, ky, kx = key
        cz, cy, cx = self.chunk_size
        if kz < 0 or ky < 0 or kx < 0 or kz * cz >= self.shape[0] or ky * cy >= self.shape[1] or kx * cx >= self.shape[2]:
            return key, None
        n_bytes = cz * cy * cx
        blk: np.ndarray | None = None
        ef: Path | None = None

        if self.cache_dir is not None:
            lf = self.cache_dir / f"{kz}_{ky}_{kx}.bin"
            ef = self.cache_dir / f"{kz}_{ky}_{kx}.empty"
            if lf.is_file() and lf.stat().st_size == n_bytes:
                cand = np.fromfile(lf, dtype=np.uint8).reshape(cz, cy, cx)
                if cand.max() > 0:
                    with self._lock:
                        self.disk_hits += 1
                    return key, cand
                try:
                    lf.unlink()
                except OSError:
                    pass
            elif ef.is_file():
                with self._lock:
                    self.disk_hits += 1
                return key, None

        if self._http_raw_base is not None:
            import urllib.error
            import urllib.request

            url = f"{self._http_raw_base}/{kz}/{ky}/{kx}"
            sess = self._get_http_session()
            for attempt in range(3):
                try:
                    if sess is not None:
                        r = sess.get(url, timeout=15)
                        if r.status_code == 404:
                            if ef is not None:
                                ef.touch()
                            with self._lock:
                                self.http_404s += 1
                            return key, None
                        r.raise_for_status()
                        raw = r.content
                    else:
                        raw = urllib.request.urlopen(url, timeout=15).read()
                    if len(raw) == n_bytes:
                        cand = np.frombuffer(raw, dtype=np.uint8).reshape(cz, cy, cx).copy()
                        with self._lock:
                            self.source_reads += 1
                        if cand.max() > 0:
                            blk = cand
                        elif ef is not None:
                            ef.touch()
                        break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        if ef is not None:
                            ef.touch()
                        with self._lock:
                            self.http_404s += 1
                        return key, None
                    time.sleep(0.5 * (attempt + 1))
                except Exception:
                    time.sleep(0.5 * (attempt + 1))
        elif self._raw_dir is not None:
            uf = self._raw_dir / str(kz) / str(ky) / str(kx)
            if uf.is_file() and uf.stat().st_size == n_bytes:
                cand = np.fromfile(uf, dtype=np.uint8).reshape(cz, cy, cx)
                with self._lock:
                    self.source_reads += 1
                if cand.max() > 0:
                    blk = cand
        else:
            z0, z1 = kz * cz, min((kz + 1) * cz, self.shape[0])
            y0, y1 = ky * cy, min((ky + 1) * cy, self.shape[1])
            x0, x1 = kx * cx, min((kx + 1) * cx, self.shape[2])
            if z1 > z0 and y1 > y0 and x1 > x0:
                sub = np.asarray(self._zarr_arr[z0:z1, y0:y1, x0:x1])
                with self._lock:
                    self.source_reads += 1
                if sub.dtype != np.uint8:
                    sub = (sub >> 8).astype(np.uint8) if sub.dtype == np.uint16 else np.clip(sub, 0, 255).astype(np.uint8)
                if sub.max() > 0:
                    if sub.shape == (cz, cy, cx):
                        blk = sub
                    else:
                        blk = np.zeros((cz, cy, cx), dtype=np.uint8)
                        blk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub

        if blk is not None and self.cache_dir is not None:
            lf = self.cache_dir / f"{kz}_{ky}_{kx}.bin"
            tmp = self.cache_dir / f".{kz}_{ky}_{kx}.{os.getpid()}.{threading.get_ident()}.tmp"
            blk.tofile(tmp)
            os.replace(tmp, lf)
        if self.io_sleep_s > 0 and blk is not None:
            time.sleep(self.io_sleep_s)
        return key, blk

    def _read_chunks_batch(self, keys: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], np.ndarray | None]:
        res: dict[tuple[int, int, int], np.ndarray | None] = {}
        missing: list[tuple[int, int, int]] = []
        with self._lock:
            for k in keys:
                if k in res:
                    continue
                if k in self.cache:
                    self.cache.move_to_end(k)
                    self.ram_hits += 1
                    res[k] = self.cache[k]
                else:
                    missing.append(k)
        if not missing:
            return res
        # Deduplicate missing keys while preserving order
        missing = list(dict.fromkeys(missing))
        if self._pool is not None and len(missing) > 1:
            fetched = list(self._pool.map(self._fetch_chunk_uncached, missing))
        else:
            fetched = [self._fetch_chunk_uncached(k) for k in missing]
        with self._lock:
            for k, blk in fetched:
                self.cache[k] = blk
                self.cache.move_to_end(k)
                if len(self.cache) > self.ram_cap:
                    self.cache.popitem(last=False)
                res[k] = blk
        return res

    def _read_chunk(self, kz: int, ky: int, kx: int) -> np.ndarray | None:
        return self._read_chunks_batch([(kz, ky, kx)])[(kz, ky, kx)]

    def prefetch_cube(self, c0: tuple[int, int, int] | np.ndarray, side: int = 192) -> None:
        """Fire-and-forget background prefetch of all CT chunks intersecting `[c0, c0+side)`."""
        if self._pool is None:
            return
        z0, y0, x0 = int(c0[0]), int(c0[1]), int(c0[2])
        z1, y1, x1 = z0 + side, y0 + side, x0 + side
        if z1 <= self.z_min + 16 or z0 >= self.z_max - 16:
            return
        cz, cy, cx = self.chunk_size
        keys = [
            (kz, ky, kx)
            for kz in range(max(0, z0 // cz), (z1 - 1) // cz + 1)
            for ky in range(max(0, y0 // cy), (y1 - 1) // cy + 1)
            for kx in range(max(0, x0 // cx), (x1 - 1) // cx + 1)
        ]
        self._pool.submit(self._read_chunks_batch, keys)

    def __getitem__(self, sl) -> np.ndarray:
        sz, sy, sx = sl
        z0, z1 = int(sz.start), int(sz.stop)
        y0, y1 = int(sy.start), int(sy.stop)
        x0, x1 = int(sx.start), int(sx.stop)
        if z1 <= self.z_min + 16 or z0 >= self.z_max - 16:
            return np.zeros((0, 0, 0), dtype=np.uint8)

        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        cz, cy, cx = self.chunk_size
        keys = [
            (kz, ky, kx)
            for kz in range(max(0, z0 // cz), (z1 - 1) // cz + 1)
            for ky in range(max(0, y0 // cy), (y1 - 1) // cy + 1)
            for kx in range(max(0, x0 // cx), (x1 - 1) // cx + 1)
        ]
        chunks = self._read_chunks_batch(keys)
        for kz, ky, kx in keys:
            blk = chunks.get((kz, ky, kx))
            if blk is None:
                continue
            cz0 = kz * cz; dz0 = max(z0, cz0); dz1 = min(z1, cz0 + cz)
            cy0 = ky * cy; dy0 = max(y0, cy0); dy1 = min(y1, cy0 + cy)
            cx0 = kx * cx; dx0 = max(x0, cx0); dx1 = min(x1, cx0 + cx)
            if dz1 > dz0 and dy1 > dy0 and dx1 > dx0:
                out[dz0 - z0 : dz1 - z0, dy0 - y0 : dy1 - y0, dx0 - x0 : dx1 - x0] = blk[
                    dz0 - cz0 : dz1 - cz0, dy0 - cy0 : dy1 - cy0, dx0 - cx0 : dx1 - cx0
                ]
        return out

    def sample_points_zyx(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Fast chunk-grouped parallel nearest-neighbor CT lookup at `(N, 3)` ZYX coordinates."""
        pts = np.rint(pts_zyx).astype(np.int64)
        out = np.zeros(len(pts), dtype=np.uint8)
        if not len(pts):
            return out
        cz, cy, cx = self.chunk_size
        kz_a = pts[:, 0] // cz
        ky_a = pts[:, 1] // cy
        kx_a = pts[:, 2] // cx
        ok = (kz_a >= 0) & (ky_a >= 0) & (kx_a >= 0)
        if not ok.any():
            return out
        idx_ok = np.where(ok)[0]
        key = kz_a[idx_ok] * 1_000_000 + ky_a[idx_ok] * 1000 + kx_a[idx_ok]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        bnd = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1, len(ks)]
        groups = []
        uniq_keys = []
        for a_, b_ in zip(bnd[:-1], bnd[1:]):
            sel = idx_ok[order[a_:b_]]
            k3 = (int(kz_a[sel[0]]), int(ky_a[sel[0]]), int(kx_a[sel[0]]))
            groups.append((k3, sel))
            uniq_keys.append(k3)
        chunks = self._read_chunks_batch(uniq_keys)
        for (kz, ky, kx), sel in groups:
            blk = chunks.get((kz, ky, kx))
            if blk is not None:
                out[sel] = blk[pts[sel, 0] - kz * cz, pts[sel, 1] - ky * cy, pts[sel, 2] - kx * cx]
        return out


# ---------------------------------------------------------------------------
# 2b. Fast 3-Tier Encoded-Cube Cache & GPU-Side Point Samplers
# ---------------------------------------------------------------------------

def sample_enc_trilinear(vol_t, pts_zyx: np.ndarray, c_shape: tuple[int, int, int]) -> np.ndarray:
    """Trilinearly sample a `(1, C, D, H, W)` encoder tensor at `(N, 3)` local ZYX coords on GPU."""
    import torch
    import torch.nn.functional as F

    if len(pts_zyx) == 0:
        return np.empty((0, int(vol_t.shape[1])), dtype=np.float32)
    D, H, W = c_shape
    p = torch.as_tensor(pts_zyx, dtype=torch.float32, device=vol_t.device)
    gx = (2.0 / (W - 1)) * p[:, 2] - 1.0
    gy = (2.0 / (H - 1)) * p[:, 1] - 1.0
    gz = (2.0 / (D - 1)) * p[:, 0] - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    out = F.grid_sample(vol_t.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, :, 0, 0, :].T.detach().cpu().numpy()


def sample_enc_nearest_gpu(vol_t, pts_zyx: np.ndarray, side: int) -> np.ndarray:
    """Index a `(1, C, D, H, W)` encoder tensor at rounded `(..., 3)` local ZYX coords on GPU (<0.3 ms).

    Avoids copying full 192^3 float32 volumes (108 MB/tile = ~70 ms) from GPU to CPU!
    Returns array of shape `(..., C)` (or `(...)` if `C == 1`).
    """
    import torch

    orig_shape = pts_zyx.shape[:-1]
    p = np.clip(np.rint(pts_zyx.reshape(-1, 3)).astype(np.int64), 0, side - 1)
    pt = torch.from_numpy(p).to(vol_t.device, non_blocking=True)
    vals = vol_t[0, :, pt[:, 0], pt[:, 1], pt[:, 2]].T.float().cpu().numpy()
    C = vals.shape[-1]
    return vals.reshape(*orig_shape) if C == 1 else vals.reshape(*orig_shape, C)


def _compact_enc_bf16(raw_enc: dict) -> dict:
    """Drop unused keys (`band`, `normal`) and cast to bf16 (2,113 MB -> 940 MB VRAM, 0.011 vx med err)."""
    import torch

    return {
        k: v.to(dtype=torch.bfloat16)
        for k, v in raw_enc.items()
        if k not in ("band", "normal")
    }


def _pack_enc_int8(enc_bf16: dict, *, to_cpu: bool = False) -> dict:
    """Quantize a bf16 GPU `enc` dict to compact int8/u8/fp16 (481 MB/cube, 0.017 vx med err)."""
    import torch

    def _q8(t):
        s = t.abs().amax(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-6) / 127.0
        q = (t / s).round().clamp(-127, 127).to(torch.int8)
        sf = s.to(torch.float16)
        return (q.cpu(), sf.cpu()) if to_cpu else (q, sf)

    qf, sf = _q8(enc_bf16["feat"])
    qe, se = _q8(enc_bf16["embedding"])
    tp = enc_bf16["tok_proj"].to(torch.float16)
    bp = (enc_bf16["band_p"] * 255.0).round().clamp(0, 255).to(torch.uint8)
    ni = (enc_bf16["normal_zyx"] * 127.0).round().clamp(-127, 127).to(torch.int8)
    ph = enc_bf16["phase"].to(torch.float16)
    if to_cpu:
        tp, bp, ni, ph = tp.cpu(), bp.cpu(), ni.cpu(), ph.cpu()
    return {
        "tok_proj": tp,
        "q_feat": qf,
        "s_feat": sf,
        "q_emb": qe,
        "s_emb": se,
        "bp_u8": bp,
        "n_i8": ni,
        "phase": ph,
    }


def _packed_to_cpu(packed: dict) -> dict:
    return {k: (v.cpu() if v.is_cuda else v) for k, v in packed.items()}


def _unpack_enc_int8_gpu(packed: dict, device) -> dict:
    """Dequantize a compact GPU or CPU `packed` dict back to a GPU bf16 `enc` dict (~7.5 ms on GPU)."""
    import torch
    import torch.nn.functional as F

    tok = packed["tok_proj"].to(device, dtype=torch.bfloat16, non_blocking=True)
    feat = packed["q_feat"].to(device, non_blocking=True).to(torch.bfloat16) * packed["s_feat"].to(device, dtype=torch.bfloat16, non_blocking=True)
    emb = packed["q_emb"].to(device, non_blocking=True).to(torch.bfloat16) * packed["s_emb"].to(device, dtype=torch.bfloat16, non_blocking=True)
    bp = packed["bp_u8"].to(device, non_blocking=True).to(torch.bfloat16) * (1.0 / 255.0)
    nzyx = packed["n_i8"].to(device, non_blocking=True).to(torch.bfloat16) * (1.0 / 127.0)
    ph = packed["phase"].to(device, dtype=torch.bfloat16, non_blocking=True)
    return {
        "tok_proj": tok,
        "feat": feat,
        "band_p": bp,
        "normal_zyx": nzyx,
        "embedding": emb,
        "phase": ph,
        "band_64": F.avg_pool3d(bp, 2),
        "normal_64": F.normalize(F.avg_pool3d(nzyx, 2), dim=1, eps=1e-6),
        "emb_64": F.normalize(F.avg_pool3d(emb, 2), dim=1, eps=1e-6),
        "phase_64": F.avg_pool3d(ph, 2),
    }


class EncodedCubeCache:
    """3-tier (Active bf16 + VRAM int8 LRU -> Host RAM int8 LRU -> optional NVMe int8 disk) cache for `encode_cube`.

    Keeps ONE active bf16 cube (0.94 GB) plus up to `vram_cubes` compact int8 cubes on GPU (0.48 GB each,
    ~7.5 ms on-GPU dequant, zero PCIe) so 6 hot cubes fit in < 3.8 GB VRAM with zero WDDM memory spill!
    Decouples the 3D `192^3` encoder lattice (`cube_stride`, default 112 vx) from the 2D surface tile
    lattice so overlapping tiles, retries, hole-fills, AND all concentric wraps inside the same cube
    reuse ONE `encode_cube()` call (450-850 ms) while running `decode_windings()` in ~8-25 ms!
    """

    def __init__(
        self,
        model: Any,
        vol_ct: CTVolumeAdapter,
        device: Any,
        *,
        cube_stride: int = 112,
        vram_cubes: int = 3,
        ram_cubes: int = 14,
        disk_dir: str | Path | None = None,
        min_ct_std: float = 8.0,
        min_anchor_margin: int = 24,
    ):
        self.model = model
        self.vol_ct = vol_ct
        self.dev = device
        self.side = int(model.cube_side)
        self.cube_stride = int(cube_stride)
        self.vram_cap = max(1, int(vram_cubes))
        self.ram_cap = max(0, int(ram_cubes))
        self.disk_dir = Path(disk_dir).expanduser() if disk_dir else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.min_ct_std = float(min_ct_std)
        self.min_margin = int(min_anchor_margin)

        self._active_key: tuple[int, int, int] | None = None
        self._active_enc: dict | None = None
        self._vram: OrderedDict[tuple[int, int, int], dict] = OrderedDict()  # GPU-resident int8 packed dicts
        self._ram: OrderedDict[tuple[int, int, int], dict] = OrderedDict()   # CPU-resident int8 packed dicts
        self._disk_pool = ThreadPoolExecutor(max_workers=2) if self.disk_dir is not None else None
        self._disk_futs = []
        self.hits_vram = 0
        self.hits_ram = 0
        self.hits_disk = 0
        self.misses = 0
        self.encode_time_s = 0.0

    def cube_origin(self, anchor_zyx: np.ndarray) -> tuple[int, int, int]:
        """Snap `anchor_zyx` to the nearest 3D lattice cube origin (keeping anchor >= `min_margin` from walls)."""
        half = self.side // 2
        if self.cube_stride <= 0:
            c0 = np.rint(anchor_zyx).astype(int) - half
            return int(c0[0]), int(c0[1]), int(c0[2])
        s = self.cube_stride
        c0 = np.rint((anchor_zyx - half) / s).astype(int) * s
        loc = anchor_zyx - c0
        lo = self.min_margin
        hi = self.side - 1 - self.min_margin
        for ax in range(3):
            if loc[ax] < lo or loc[ax] > hi:
                c0[ax] = int(round(float(anchor_zyx[ax]))) - half
        return int(c0[0]), int(c0[1]), int(c0[2])

    def is_hot(self, c0: tuple[int, int, int]) -> bool:
        return (c0 == self._active_key) or (c0 in self._vram)

    def is_warm(self, c0: tuple[int, int, int]) -> bool:
        return self.is_hot(c0) or (c0 in self._ram)

    def _disk_path(self, c0: tuple[int, int, int]) -> Path | None:
        if self.disk_dir is None:
            return None
        return self.disk_dir / f"enc_{self.side}_{c0[0]}_{c0[1]}_{c0[2]}.raw"

    @staticmethod
    def _save_disk(dp: Path, packed_cpu: dict) -> None:
        """Write compact int8/u8/fp16 cube as raw contiguous binary (zero zip/pickle -> ~7x faster NVMe I/O)."""
        keys = ("tok_proj", "q_feat", "s_feat", "q_emb", "s_emb", "bp_u8", "n_i8", "phase")
        meta = []
        arrs = []
        for k in keys:
            a = np.ascontiguousarray(packed_cpu[k].numpy())
            meta.append((k, str(a.dtype), list(a.shape), a.nbytes))
            arrs.append(a)
        hdr = json.dumps(meta).encode("utf-8")
        tmp = dp.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "wb") as f:
            f.write(len(hdr).to_bytes(4, "little"))
            f.write(hdr)
            for a in arrs:
                f.write(memoryview(a))
        os.replace(tmp, dp)

    @staticmethod
    def _load_disk(dp: Path) -> dict:
        import torch

        with open(dp, "rb") as f:
            hlen = int.from_bytes(f.read(4), "little")
            meta = json.loads(f.read(hlen).decode("utf-8"))
            raw = np.fromfile(f, dtype=np.uint8)
        out = {}
        off = 0
        for k, dt_s, shp, nb in meta:
            view = raw[off : off + nb].view(np.dtype(dt_s)).reshape(shp)
            out[k] = torch.from_numpy(view.copy())
            off += nb
        return out

    def _demote_active(self) -> None:
        """Move current active bf16 cube into compact GPU int8 LRU so only 1 full bf16 cube lives in VRAM."""
        if self._active_key is None or self._active_enc is None:
            return
        k = self._active_key
        enc_bf16 = self._active_enc
        self._active_key = None
        self._active_enc = None
        if self.cube_stride > 0 and k not in self._vram:
            packed_gpu = _pack_enc_int8(enc_bf16, to_cpu=False)
            self._vram[k] = packed_gpu
            self._vram.move_to_end(k)
            while len(self._vram) > self.vram_cap:
                old_k, old_gpu = self._vram.popitem(last=False)
                if self.ram_cap > 0 and old_k not in self._ram:
                    old_cpu = _packed_to_cpu(old_gpu)
                    self._ram[old_k] = old_cpu
                    self._ram.move_to_end(old_k)
                    while len(self._ram) > self.ram_cap:
                        self._ram.popitem(last=False)
                del old_gpu
        del enc_bf16

    def _schedule_disk_save(self, c0: tuple[int, int, int], enc_bf16: dict) -> None:
        dp = self._disk_path(c0)
        if dp is None or dp.is_file() or self._disk_pool is None:
            return
        packed_cpu = _pack_enc_int8(enc_bf16, to_cpu=True)
        if self.ram_cap > 0:
            self._ram[c0] = packed_cpu
            self._ram.move_to_end(c0)
            while len(self._ram) > self.ram_cap:
                self._ram.popitem(last=False)
        self._disk_futs.append(self._disk_pool.submit(self._save_disk, dp, packed_cpu))
        # Prune completed futures
        self._disk_futs = [f for f in self._disk_futs if not f.done()]

    def flush(self) -> None:
        """Wait for any background NVMe disk cache writes to complete."""
        for f in self._disk_futs:
            try:
                f.result()
            except Exception:
                pass
        self._disk_futs.clear()

    def get(self, c0: tuple[int, int, int]) -> dict | None:
        """Return compact bf16 GPU `enc` dict for cube origin `c0` (or `None` if CT is empty/OOB)."""
        import torch

        if c0 == self._active_key and self._active_enc is not None:
            self.hits_vram += 1
            return self._active_enc

        if c0 in self._vram:
            packed_gpu = self._vram[c0]
            self._vram.move_to_end(c0)
            self._demote_active()
            self._active_key = c0
            self._active_enc = _unpack_enc_int8_gpu(packed_gpu, self.dev)
            self.hits_vram += 1
            return self._active_enc

        if c0 in self._ram:
            packed_cpu = self._ram[c0]
            self._ram.move_to_end(c0)
            self._demote_active()
            self._active_key = c0
            self._active_enc = _unpack_enc_int8_gpu(packed_cpu, self.dev)
            self.hits_ram += 1
            return self._active_enc

        dp = self._disk_path(c0)
        if dp is not None and dp.is_file():
            try:
                packed_cpu = self._load_disk(dp)
                if self.ram_cap > 0:
                    self._ram[c0] = packed_cpu
                    self._ram.move_to_end(c0)
                    while len(self._ram) > self.ram_cap:
                        self._ram.popitem(last=False)
                self._demote_active()
                self._active_key = c0
                self._active_enc = _unpack_enc_int8_gpu(packed_cpu, self.dev)
                self.hits_disk += 1
                return self._active_enc
            except Exception:
                try:
                    dp.unlink()
                except OSError:
                    pass

        ct_np = self.vol_ct[c0[0] : c0[0] + self.side, c0[1] : c0[1] + self.side, c0[2] : c0[2] + self.side]
        if ct_np.shape != (self.side, self.side, self.side) or float(ct_np.std()) < self.min_ct_std:
            return None

        # Free active bf16 tensor before encoding so VRAM peak stays well below 24 GB!
        self._demote_active()

        t_e0 = time.perf_counter()
        ct_t = torch.from_numpy(ct_np).to(self.dev, dtype=torch.float32, non_blocking=True)[None]
        with torch.inference_mode(), torch.autocast(self.dev.type, dtype=torch.bfloat16):
            raw_enc = self.model.encode_cube(ct_t)
            enc_bf16 = _compact_enc_bf16(raw_enc)
        del raw_enc, ct_t
        self.encode_time_s += time.perf_counter() - t_e0
        self.misses += 1
        self._active_key = c0
        self._active_enc = enc_bf16
        if self.disk_dir is not None:
            self._schedule_disk_save(c0, enc_bf16)
        return enc_bf16

    def stats_str(self) -> str:
        tot = self.hits_vram + self.hits_ram + self.hits_disk + self.misses
        hits = self.hits_vram + self.hits_ram + self.hits_disk
        pct = 100.0 * hits / max(tot, 1)
        avg_ms = 1000.0 * self.encode_time_s / max(self.misses, 1)
        return (
            f"enc={self.misses} ({avg_ms:.0f}ms/cube) "
            f"cache={hits}/{tot} ({pct:.0f}%: vram={self.hits_vram} ram={self.hits_ram} disk={self.hits_disk})"
        )


# ---------------------------------------------------------------------------
# 3. CT 4-fold crosshatch fiber alignment & purely on-surface rotation
# ---------------------------------------------------------------------------

_FIB_R = 18
_fib_lin = np.arange(-_FIB_R, _FIB_R + 1, 1.0, dtype=np.float32)
_FIB_A, _FIB_B = np.meshgrid(_fib_lin, _fib_lin, indexing="ij")
_FIB_GAUSS = np.exp(-0.5 * (_FIB_A**2 + _FIB_B**2) / (9.0**2)).astype(np.float32)


def measure_ct_fiber_angle(ct_np: np.ndarray, anc_loc: np.ndarray, frame_zyx: np.ndarray) -> tuple[float, float]:
    """Measure 4-fold CT papyrus crosshatch misalignment (radians) and coherence in the tangent plane."""
    side = ct_np.shape[0]
    tu = frame_zyx[0].astype(np.float32)
    tv = frame_zyx[1].astype(np.float32)
    n = frame_zyx[2].astype(np.float32)
    base_pts = anc_loc[None, None, :] + _FIB_A[..., None] * tu + _FIB_B[..., None] * tv
    patch = np.zeros(_FIB_A.shape, dtype=np.float32)
    for off in (-1.0, 0.0, 1.0):
        pts = base_pts + off * n[None, None, :]
        iz = np.clip(np.rint(pts[..., 0]).astype(np.int32), 0, side - 1)
        iy = np.clip(np.rint(pts[..., 1]).astype(np.int32), 0, side - 1)
        ix = np.clip(np.rint(pts[..., 2]).astype(np.int32), 0, side - 1)
        patch += ct_np[iz, iy, ix].astype(np.float32) / 3.0
    patch = nd.gaussian_filter(patch, sigma=1.2)
    ga, gb = np.gradient(patch)
    w = (ga * ga + gb * gb) * _FIB_GAUSS
    tot = float(w.sum())
    if tot < 1e-4:
        return 0.0, 0.0
    ph = np.arctan2(gb, ga)
    z = complex(float(np.sum(w * np.cos(4.0 * ph))), float(np.sum(w * np.sin(4.0 * ph))))
    return math.atan2(z.imag, z.real) / 4.0, abs(z) / tot


def rotate_frame_in_plane(frame_zyx: np.ndarray, dtheta_rad: float) -> np.ndarray:
    """Rotate `[tu, tv]` around `n` by `dtheta_rad` (from `tu` toward `+tv`)."""
    if abs(dtheta_rad) < 1e-5:
        return frame_zyx
    c, s = math.cos(dtheta_rad), math.sin(dtheta_rad)
    tu = c * frame_zyx[0] + s * frame_zyx[1]
    tv = -s * frame_zyx[0] + c * frame_zyx[1]
    tu /= max(float(np.linalg.norm(tu)), 1e-8)
    tv /= max(float(np.linalg.norm(tv)), 1e-8)
    return np.stack([tu, tv, frame_zyx[2]], axis=0).astype(np.float32)


def lock_frame_to_vertical_fiber(
    frame_zyx: np.ndarray,
    v_ref_zyx: np.ndarray,
    blend: float = 0.45,
) -> np.ndarray:
    """Steer `frame[0]` (`dP/dr`, vertical row axis) toward the projection of `v_ref_zyx` onto the tangent plane.

    Prevents corner-warping and cumulative drift during aggressive frontier growth while preserving
    orthonormality and leaving the surface normal `frame[2]` untouched.
    """
    n = frame_zyx[2].astype(np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-9)
    u = frame_zyx[0].astype(np.float64)
    u -= np.dot(u, n) * n
    u /= max(float(np.linalg.norm(u)), 1e-9)
    vr = v_ref_zyx.astype(np.float64)
    vt = vr - np.dot(vr, n) * n
    vn = float(np.linalg.norm(vt))
    if vn < 0.25:
        return frame_zyx
    vt /= vn
    if float(np.dot(vt, u)) < 0.0:
        vt = -vt
    u_new = (1.0 - blend) * u + blend * vt
    u_new -= np.dot(u_new, n) * n
    u_new /= max(float(np.linalg.norm(u_new)), 1e-9)
    v_new = np.cross(n, u_new)
    v_new /= max(float(np.linalg.norm(v_new)), 1e-9)
    if float(np.dot(v_new, frame_zyx[1])) < 0.0:
        v_new = -v_new
    return np.stack([u_new, v_new, n], axis=0).astype(np.float32)


def upsample_coarse_to_5vx(
    X_xyz: np.ndarray,
    V: np.ndarray,
    *,
    pad_top: int = 0,
    pad_bot: int = 0,
    pad_left: int = 0,
    pad_right: int = 0,
    max_quad_edge: float = 44.0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Bilinearly upsample a 20-vx `(H, W, 3)` XYZ coarse grid onto a padded 5-vx ZYX canvas.

    Returns `(P5_zyx, V5, pad_top_5, pad_left_5)` where coarse `(r, c)` maps to `(pad_top_5 + 4*r, pad_left_5 + 4*c)`.
    """
    H, W = V.shape
    pr5, pc5 = int(pad_top) * 4, int(pad_left) * 4
    H5 = (H + pad_top + pad_bot - 1) * 4 + 1
    W5 = (W + pad_left + pad_right - 1) * 4 + 1
    P5 = np.zeros((H5, W5, 3), dtype=np.float64)
    V5 = np.zeros((H5, W5), dtype=bool)
    X_zyx = np.where(V[..., None], X_xyz[..., ::-1], 0.0).astype(np.float64)

    # 4-corner quads
    q = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]
    e_ok = (
        (np.linalg.norm(X_zyx[1:, :-1] - X_zyx[:-1, :-1], axis=-1) < max_quad_edge)
        & (np.linalg.norm(X_zyx[:-1, 1:] - X_zyx[:-1, :-1], axis=-1) < max_quad_edge)
        & (np.linalg.norm(X_zyx[1:, 1:] - X_zyx[1:, :-1], axis=-1) < max_quad_edge)
        & (np.linalg.norm(X_zyx[1:, 1:] - X_zyx[:-1, 1:], axis=-1) < max_quad_edge)
    )
    qm = q & e_ok
    p00, p10, p01, p11 = X_zyx[:-1, :-1], X_zyx[1:, :-1], X_zyx[:-1, 1:], X_zyx[1:, 1:]
    for dr in range(5):
        fr = dr * 0.25
        for dc in range(5):
            fc = dc * 0.25
            sub_p = (1 - fr) * (1 - fc) * p00 + fr * (1 - fc) * p10 + (1 - fr) * fc * p01 + fr * fc * p11
            r_sl = slice(pr5 + dr, pr5 + (H - 1) * 4 + dr, 4)
            c_sl = slice(pc5 + dc, pc5 + (W - 1) * 4 + dc, 4)
            P5[r_sl, c_sl] = np.where(qm[..., None], sub_p, P5[r_sl, c_sl])
            V5[r_sl, c_sl] |= qm

    # Preserve isolated boundary coarse edges and vertices too
    ev = V[:-1, :] & V[1:, :] & (np.linalg.norm(X_zyx[1:, :] - X_zyx[:-1, :], axis=-1) < max_quad_edge)
    for dr in (1, 2, 3):
        fr = dr * 0.25
        r_sl = slice(pr5 + dr, pr5 + (H - 1) * 4 + dr, 4)
        c_sl = slice(pc5, pc5 + (W - 1) * 4 + 1, 4)
        add = ev & (~V5[r_sl, c_sl])
        P5[r_sl, c_sl] = np.where(add[..., None], (1 - fr) * X_zyx[:-1, :] + fr * X_zyx[1:, :], P5[r_sl, c_sl])
        V5[r_sl, c_sl] |= add

    eh = V[:, :-1] & V[:, 1:] & (np.linalg.norm(X_zyx[:, 1:] - X_zyx[:, :-1], axis=-1) < max_quad_edge)
    for dc in (1, 2, 3):
        fc = dc * 0.25
        r_sl = slice(pr5, pr5 + (H - 1) * 4 + 1, 4)
        c_sl = slice(pc5 + dc, pc5 + (W - 1) * 4 + dc, 4)
        add = eh & (~V5[r_sl, c_sl])
        P5[r_sl, c_sl] = np.where(add[..., None], (1 - fc) * X_zyx[:, :-1] + fc * X_zyx[:, 1:], P5[r_sl, c_sl])
        V5[r_sl, c_sl] |= add

    r_sl0 = slice(pr5, pr5 + (H - 1) * 4 + 1, 4)
    c_sl0 = slice(pc5, pc5 + (W - 1) * 4 + 1, 4)
    P5[r_sl0, c_sl0] = np.where(V[..., None], X_zyx, P5[r_sl0, c_sl0])
    V5[r_sl0, c_sl0] |= V
    return P5, V5, pr5, pc5


def smooth_ct_resnap(
    vol_ct: CTVolumeAdapter,
    X_xyz: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    max_shift: float = 1.5,
    smooth_sigma: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Gently re-snap surface vertices along their local normal to the peak CT lamina centerline (`+-max_shift` vx)."""
    H, W = V.shape
    m = V if mask is None else (V & mask)
    X_out = X_xyz.astype(np.float64).copy()
    rr, cc = np.where(m)
    if not len(rr):
        return X_out, 0.0

    # Vectorized local unit normals on coarse grid (handles boundary one-sided diffs cleanly)
    Xp = np.where(V[..., None], X_out, 0.0)
    r_has_p = np.zeros((H, W), dtype=bool); r_has_p[:-1, :] = V[1:, :]
    r_has_m = np.zeros((H, W), dtype=bool); r_has_m[1:, :] = V[:-1, :]
    c_has_p = np.zeros((H, W), dtype=bool); c_has_p[:, :-1] = V[:, 1:]
    c_has_m = np.zeros((H, W), dtype=bool); c_has_m[:, 1:] = V[:, :-1]

    p_rp = np.empty_like(Xp); p_rp[:-1, :] = Xp[1:, :]; p_rp[-1, :] = Xp[-1, :]
    p_rm = np.empty_like(Xp); p_rm[1:, :] = Xp[:-1, :]; p_rm[0, :] = Xp[0, :]
    p_cp = np.empty_like(Xp); p_cp[:, :-1] = Xp[:, 1:]; p_cp[:, -1] = Xp[:, -1]
    p_cm = np.empty_like(Xp); p_cm[:, 1:] = Xp[:, :-1]; p_cm[:, 0] = Xp[:, 0]

    du = np.where(r_has_p[..., None], p_rp, Xp) - np.where(r_has_m[..., None], p_rm, Xp)
    dv = np.where(c_has_p[..., None], p_cp, Xp) - np.where(c_has_m[..., None], p_cm, Xp)
    has_du = r_has_p | r_has_m
    has_dv = c_has_p | c_has_m
    nn_all = np.cross(du, dv)
    nl_all = np.linalg.norm(nn_all, axis=-1)
    has_n = m & has_du & has_dv & (nl_all > 1e-6)
    N_grid = np.zeros((H, W, 3), dtype=np.float64)
    N_grid[has_n] = nn_all[has_n] / nl_all[has_n, None]
    rn, cn = np.where(has_n)
    if not len(rn):
        return X_out, 0.0

    offs = np.linspace(-max_shift, max_shift, 7, dtype=np.float64)
    pts = X_out[rn, cn]
    nrm = N_grid[rn, cn]
    vals = np.empty((len(rn), len(offs)), dtype=np.float32)
    for oi, off in enumerate(offs):
        p_zyx = (pts + off * nrm)[:, ::-1]
        vals[:, oi] = vol_ct.sample_points_zyx(p_zyx).astype(np.float32)

    best_i = np.argmax(vals, axis=1)
    # Only snap where there is a genuine bright peak above surroundings
    gain = vals[np.arange(len(rn)), best_i] - vals[:, len(offs) // 2]
    raw_shift = np.where(gain > 2.0, offs[best_i], 0.0)
    sh_grid = np.zeros((H, W), dtype=np.float64)
    sh_grid[rn, cn] = raw_shift
    wt_grid = has_n.astype(np.float64)
    sm_num = nd.gaussian_filter(sh_grid * wt_grid, sigma=smooth_sigma)
    sm_den = nd.gaussian_filter(wt_grid, sigma=smooth_sigma)
    sm_shift = np.clip(np.where(sm_den > 1e-4, sm_num / np.maximum(sm_den, 1e-4), 0.0), -max_shift, max_shift)
    X_out[rn, cn] = pts + sm_shift[rn, cn, None] * nrm
    return X_out, float(np.median(np.abs(sm_shift[rn, cn])))


def render_8depth_ct(
    vol_ct: CTVolumeAdapter,
    X_xyz: np.ndarray,
    V: np.ndarray,
    r0: int = 0,
    r1: int | None = None,
    c0: int = 0,
    c1: int | None = None,
    *,
    up: int = 3,
    depths: tuple[float, ...] = (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Render an 8-depth-mean unwrapped CT slab over `[r0:r1, c0:c1]` at `up` subpixels per coarse cell."""
    H, W = V.shape
    r1 = H if r1 is None else min(H, r1)
    c1 = W if c1 is None else min(W, c1)
    Xs = X_xyz[r0:r1, c0:c1].astype(np.float64)
    Vs = V[r0:r1, c0:c1]
    Hs, Ws = Vs.shape
    if Hs < 2 or Ws < 2:
        return np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=bool)

    q = Vs[:-1, :-1] & Vs[:-1, 1:] & Vs[1:, :-1] & Vs[1:, 1:]
    e = np.maximum(
        np.linalg.norm(Xs[:-1, 1:] - Xs[:-1, :-1], axis=-1),
        np.linalg.norm(Xs[1:, :-1] - Xs[:-1, :-1], axis=-1),
    )
    qm = q & (e < 45.0)

    def lift(rr, cc):
        ri = np.clip(np.floor(rr).astype(int), 0, Hs - 2)
        ci = np.clip(np.floor(cc).astype(int), 0, Ws - 2)
        v = (rr - ri)[..., None]; u = (cc - ci)[..., None]
        p = (1 - u) * (1 - v) * Xs[ri, ci] + u * (1 - v) * Xs[ri, ci + 1] + (1 - u) * v * Xs[ri + 1, ci] + u * v * Xs[ri + 1, ci + 1]
        p[~qm[ri, ci]] = np.nan
        return p

    rr = np.arange(0, Hs - 1, 1.0 / up)
    cc = np.arange(0, Ws - 1, 1.0 / up)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    P = lift(R, C)
    eps = 0.25
    a = lift(R, C + eps) - lift(R, C - eps)
    b = lift(R + eps, C) - lift(R - eps, C)
    n = np.cross(a, b)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    ok = np.isfinite(P[..., 0]) & np.isfinite(n[..., 0])
    img = np.zeros(R.shape, dtype=np.float32)
    idx = np.where(ok)
    if len(idx[0]):
        inv_d = 1.0 / len(depths)
        for o in depths:
            pts_zyx = (P[idx] + o * n[idx])[:, ::-1]
            img[idx] += vol_ct.sample_points_zyx(pts_zyx).astype(np.float32) * inv_d
    return img, ok


def measure_angle_4fold(patch_ct: np.ndarray, patch_valid: np.ndarray, min_coh: float = 0.12) -> float:
    """Measure 4-fold crosshatch fiber tilt (degrees) inside an unwrapped CT patch (returns NaN if weak)."""
    if patch_valid.mean() < 0.70:
        return float("nan")
    sm = nd.gaussian_filter(patch_ct.astype(np.float32), sigma=1.2)
    gy, gx = np.gradient(sm)
    w = (gx * gx + gy * gy) * patch_valid
    tot = float(w.sum())
    if tot < 1e-3:
        return float("nan")
    ph = np.arctan2(gy, gx)
    z = complex(float(np.sum(w * np.cos(4.0 * ph))), float(np.sum(w * np.sin(4.0 * ph))))
    if abs(z) / tot < min_coh:
        return float("nan")
    return math.degrees(math.atan2(z.imag, z.real) / 4.0)


def measure_region_fiber_angle(
    vol: CTVolumeAdapter,
    P5: np.ndarray,
    V5: np.ndarray,
    mask: np.ndarray | None = None,
    step: int = 22,
    min_coh: float = 0.28,
) -> tuple[float, int]:
    """Return median CT fiber angle (degrees) over valid 5-vx points inside `mask`."""
    H5, W5 = V5.shape
    m = V5 if mask is None else (V5 & mask)
    rs, cs = np.where(m)
    if not len(rs):
        return 0.0, 0
    r0, r1 = max(3, int(rs.min())), min(H5 - 3, int(rs.max()))
    c0, c1 = max(3, int(cs.min())), min(W5 - 3, int(cs.max()))
    angs = []
    for r in range(r0, r1, step):
        for c in range(c0, c1, step):
            if not (m[r, c] and V5[r - 2, c] and V5[r + 2, c] and V5[r, c - 2] and V5[r, c + 2]):
                continue
            tu = P5[r + 2, c] - P5[r - 2, c]
            tv = P5[r, c + 2] - P5[r, c - 2]
            if np.linalg.norm(tu) < 1.0 or np.linalg.norm(tv) < 1.0:
                continue
            tu /= np.linalg.norm(tu); tv /= np.linalg.norm(tv)
            n = np.cross(tu, tv); nl = np.linalg.norm(n)
            if nl < 1e-6:
                continue
            n /= nl; tv = np.cross(n, tu); tv /= np.linalg.norm(tv)
            fr = np.stack([tu, tv, n], axis=0).astype(np.float32)
            o = np.rint(P5[r, c]).astype(int) - 64
            ct = vol[o[0] : o[0] + 128, o[1] : o[1] + 128, o[2] : o[2] + 128]
            if ct.shape != (128, 128, 128):
                continue
            ang, coh = measure_ct_fiber_angle(ct, np.array([64.0, 64.0, 64.0], np.float32), fr)
            if coh >= min_coh:
                angs.append(math.degrees(ang))
    return (float(np.median(angs)), len(angs)) if angs else (0.0, 0)


def rotate_surface_in_plane(P5: np.ndarray, V5: np.ndarray, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Purely on-surface rigid in-plane rotation of `(r, c)` by `+deg` (zero normal drift)."""
    if abs(deg) < 1.0:
        return P5.copy(), V5.copy()
    H, W = V5.shape
    rs, cs = np.where(V5)
    cr, cc = float(rs.mean()), float(cs.mean())
    th = math.radians(deg)
    ct, st = math.cos(th), math.sin(th)
    dr_s = rs - cr; dc_s = cs - cc
    rn = ct * dr_s + st * dc_s
    cn = -st * dr_s + ct * dc_s
    r_min, r_max = int(math.floor(rn.min())) - 2, int(math.ceil(rn.max())) + 2
    c_min, c_max = int(math.floor(cn.min())) - 2, int(math.ceil(cn.max())) + 2

    rr, cc_g = np.meshgrid(
        np.arange(r_min, r_max + 1, dtype=np.float64),
        np.arange(c_min, c_max + 1, dtype=np.float64),
        indexing="ij",
    )
    src_r = cr + ct * rr - st * cc_g
    src_c = cc + st * rr + ct * cc_g
    ri = np.floor(src_r).astype(int)
    ci = np.floor(src_c).astype(int)
    in_b = (ri >= 0) & (ri < H - 1) & (ci >= 0) & (ci < W - 1)
    ri_c = np.clip(ri, 0, H - 2); ci_c = np.clip(ci, 0, W - 2)
    ok = in_b & V5[ri_c, ci_c] & V5[ri_c + 1, ci_c] & V5[ri_c, ci_c + 1] & V5[ri_c + 1, ci_c + 1]
    fr = (src_r - ri_c)[..., None]; fc = (src_c - ci_c)[..., None]
    Pn = (
        (1 - fr) * (1 - fc) * P5[ri_c, ci_c]
        + fr * (1 - fc) * P5[ri_c + 1, ci_c]
        + (1 - fr) * fc * P5[ri_c, ci_c + 1]
        + fr * fc * P5[ri_c + 1, ci_c + 1]
    )
    Pn[~ok] = 0.0
    return Pn, ok


# ---------------------------------------------------------------------------
# 4. Flat-only 5-vx pinhole sealer
# ---------------------------------------------------------------------------

def seal_flat_5vx_pinholes(
    pts_zyx: np.ndarray,
    valid: np.ndarray,
    max_cells: int = 80,
    min_normal_cos: float = 0.88,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Seal ONLY tiny enclosed flat pinholes on a 5-vx canvas (never S-curves, cracks, or large gaps)."""
    H5, W5 = valid.shape
    lbl, nh = nd.label(~valid)
    border = set(np.unique(np.r_[lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    P = pts_zyx.astype(np.float64).copy()
    V = valid.copy()
    filled_h = 0
    filled_c = 0
    k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float64)
    for hid in range(1, nh + 1):
        if hid in border:
            continue
        hm = lbl == hid
        sz = int(hm.sum())
        if sz > max_cells:
            continue
        ring = nd.binary_dilation(hm, iterations=2) & valid
        if int(ring.sum()) < 8:
            continue
        rr, cc = np.where(ring)
        ns = []
        step = max(1, len(rr) // 24)
        for r_, c_ in zip(rr[::step], cc[::step]):
            if 1 <= r_ < H5 - 1 and 1 <= c_ < W5 - 1 and valid[r_ - 1, c_] and valid[r_ + 1, c_] and valid[r_, c_ - 1] and valid[r_, c_ + 1]:
                nn = np.cross(P[r_ + 1, c_] - P[r_ - 1, c_], P[r_, c_ + 1] - P[r_, c_ - 1])
                nl = np.linalg.norm(nn)
                if nl > 1e-6:
                    ns.append(nn / nl)
        if len(ns) < 4:
            continue
        ns_arr = np.asarray(ns)
        nm = ns_arr.mean(0)
        nml = np.linalg.norm(nm)
        if nml < 1e-6 or float((ns_arr @ (nm / nml)).min()) < min_normal_cos:
            continue
        hr, hc = np.where(hm)
        r0, r1 = max(0, int(hr.min()) - 2), min(H5, int(hr.max()) + 3)
        c0, c1 = max(0, int(hc.min()) - 2), min(W5, int(hc.max()) + 3)
        sub_h = hm[r0:r1, c0:c1]
        sub_v = V[r0:r1, c0:c1]
        sub_p = P[r0:r1, c0:c1].copy()
        sub_p[sub_h] = P[ring].mean(0)
        w_base = (sub_v | sub_h).astype(np.float64)
        cnt = nd.convolve(w_base, k, mode="constant", cval=0.0)
        for _ in range(40):
            for ch in range(3):
                s = nd.convolve(np.where(w_base > 0, sub_p[..., ch], 0.0), k, mode="constant", cval=0.0)
                sub_p[..., ch] = np.where(sub_h & (cnt > 0), s / np.maximum(cnt, 1.0), sub_p[..., ch])
        P[r0:r1, c0:c1] = sub_p
        V[r0:r1, c0:c1] |= sub_h
        filled_h += 1
        filled_c += sz
    return P.astype(np.float32), V, filled_h, filled_c


# ---------------------------------------------------------------------------
# 5. Standalone VC3D tifxyz reader/writer & preview renderer
# ---------------------------------------------------------------------------

def load_tifxyz(sheet_dir: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load a VC3D tifxyz folder -> `(X_xyz (H, W, 3) float64, valid (H, W) bool, meta dict)`."""
    d = Path(sheet_dir).expanduser().resolve()
    x, y, z = [tifffile.imread(d / f"{c}.tif").astype(np.float64) for c in "xyz"]
    V = (x > 0) | (y > 0) | (z > 0)
    X = np.where(V[..., None], np.stack([x, y, z], axis=-1), np.nan)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").is_file() else {}
    return X, V, meta


def extract_seed_from_tifxyz(
    sheet_dir: str | Path,
    *,
    seed_rc: tuple[int, int] | None = None,
    near_xyz: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(seed_zyx, frame_zyx)` from an existing VC3D tifxyz sheet at `(r, c)` or nearest `(x, y, z)`."""
    X, V, _ = load_tifxyz(sheet_dir)
    H, W = V.shape
    if seed_rc is not None:
        r, c = int(seed_rc[0]), int(seed_rc[1])
    elif near_xyz is not None:
        from scipy.spatial import cKDTree

        rc_v = np.argwhere(V)
        _, idx = cKDTree(X[V]).query(np.asarray(near_xyz, dtype=np.float64), k=1)
        r, c = int(rc_v[idx, 0]), int(rc_v[idx, 1])
    else:
        raise ValueError("Provide either `seed_rc` or `near_xyz` when seeding from a tifxyz sheet.")

    if not (1 <= r < H - 1 and 1 <= c < W - 1 and V[r, c] and V[r - 1, c] and V[r + 1, c] and V[r, c - 1] and V[r, c + 1]):
        raise ValueError(f"Seed ({r}, {c}) in {sheet_dir} does not have all 4 valid grid neighbors.")

    seed_zyx = X[r, c][::-1].astype(np.float32)
    tu = (X[r + 1, c] - X[r - 1, c])[::-1].astype(np.float32)
    tv = (X[r, c + 1] - X[r, c - 1])[::-1].astype(np.float32)
    tu /= np.linalg.norm(tu); tv /= np.linalg.norm(tv)
    n = np.cross(tu, tv); n /= np.linalg.norm(n)
    tv = np.cross(n, tu); tv /= np.linalg.norm(tv)
    return seed_zyx, np.stack([tu, tv, n], axis=0).astype(np.float32)


def write_tifxyz(
    X_xyz: np.ndarray,
    V: np.ndarray,
    out_dir: str | Path,
    *,
    gen: np.ndarray | None = None,
    scale: tuple[float, float] = (0.05, 0.05),
    voxel_um: float = 9.362,
    extra_meta: dict | None = None,
) -> Path:
    """Write a standalone VC3D-compatible `tifxyz` directory (`x/y/z.tif`, `generations.tif`, `meta.json`)."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = out.name

    A = np.where(V[..., None], X_xyz, -1.0).astype(np.float32)
    for k, nm in enumerate("xyz"):
        tifffile.imwrite(out / f"{nm}.tif", A[..., k])
    gen_arr = np.where(V, 1, 0).astype(np.uint16) if gen is None else np.where(V, gen, 0).astype(np.uint16)
    tifffile.imwrite(out / "generations.tif", gen_arr)

    q = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]
    e1 = np.linalg.norm(X_xyz[1:, :-1] - X_xyz[:-1, :-1], axis=-1)
    e2 = np.linalg.norm(X_xyz[:-1, 1:] - X_xyz[:-1, :-1], axis=-1)
    q_ok = q & (e1 < 45.0) & (e2 < 45.0)
    area_vx2 = float(
        np.nansum(
            np.linalg.norm(
                np.cross(X_xyz[1:, :-1] - X_xyz[:-1, :-1], X_xyz[:-1, 1:] - X_xyz[:-1, :-1]),
                axis=-1,
            )
            * q_ok
        )
    )
    area_cm2 = area_vx2 * ((voxel_um * 1e-4) ** 2)
    pts = X_xyz[V]
    bbox = [pts.min(0).tolist(), pts.max(0).tolist()] if len(pts) else [[0, 0, 0], [0, 0, 0]]

    meta = {
        "type": "seg",
        "format": "tifxyz",
        "uuid": name,
        "name": name,
        "seed_surface_id": name,
        "vc3d_segment_display_id": name,
        "scale": [float(scale[0]), float(scale[1])],
        "bbox": bbox,
        "area_vx2": area_vx2,
        "area_cm2": area_cm2,
        "voxel_size_um": float(voxel_um),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=4))
    print(f"Wrote {out}: shape={X_xyz.shape[:2]} valid={int(V.sum()):,} area={area_cm2:.2f} cm^2", flush=True)
    return out


def render_preview_png(
    vol_ct: CTVolumeAdapter,
    X_xyz: np.ndarray,
    V: np.ndarray,
    out_png: str | Path,
    title: str,
    up: int = 2,
) -> None:
    """Render an unwrapped CT preview PNG of a coarse 20-vx surface grid (uses matplotlib if available, else PIL)."""
    img, _ = render_8depth_ct(vol_ct, X_xyz, V, up=up, depths=(-1.0, 0.0, 1.0))
    H, W = V.shape
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(20, 16), dpi=95)
        ax.imshow(img, cmap="gray", extent=[0, W, H, 0], vmin=55, vmax=200, aspect="equal")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Column (20-vx)"); ax.set_ylabel("Row (20-vx)")
        fig.savefig(out_png, dpi=95, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        from PIL import Image, ImageDraw

        u8 = np.clip((img - 55.0) * (255.0 / 145.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="L").convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, im.width, 24], fill=(0, 0, 0))
        draw.text((8, 5), title[:180], fill=(255, 255, 0))
        im.save(out_png)
    print(f"Saved preview {out_png}", flush=True)


def add_common_io_args(ap) -> None:
    """Attach shared CT volume, model path, and thermal throttling CLI arguments."""
    ap.add_argument("--ct", required=True, help="Path or URL to CT Zarr store (or raw 128^3 uint8 chunk directory)")
    ap.add_argument("--zarr-level", default="0", help="Sub-array level inside an OME-Zarr group (default: 0)")
    ap.add_argument("--z-min", type=int, default=None, help="Optional lower valid CT Z bound (voxels)")
    ap.add_argument("--z-max", type=int, default=None, help="Optional upper valid CT Z bound (voxels)")
    ap.add_argument("--ct-cache", default=None, help="Optional local NVMe folder for caching CT chunks")
    ap.add_argument("--io-sleep", type=float, default=0.0, help="Optional sleep (seconds) on cold CT reads (e.g. 0.06 for USB HDD)")
    ap.add_argument("--checkpoint", default=None, help="Path to AtlasSurfaceModel .pt checkpoint (or set ATLAS_CHECKPOINT)")
    ap.add_argument("--vesuvius-src", default=None, help="Path to villa/vesuvius/src (or set ATLAS_VESUVIUS_SRC)")
    ap.add_argument("--dinovol-src", default=None, help="Path to dinovol source (or set ATLAS_DINOVOL_SRC)")
    ap.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Voxel size in micrometers for area_cm2 metadata (default: 9.362)")
    ap.add_argument("--rest", type=float, default=0.0, help="Optional per-tile rest in seconds for laptop cooling (default: 0)")
    ap.add_argument("--max-temp", type=int, default=0, help="Optional GPU temp cap in C (0 = disabled; e.g. 78 on laptops)")
    ap.add_argument("--cool-to", type=int, default=70, help="Cool-down target temp in C when --max-temp triggers (default: 70)")
    ap.add_argument("--compile", action="store_true", help="Compile model.encode_cube with torch.compile (~40s warmup, faster on 100+ cubes)")
    ap.add_argument("--cube-stride", type=int, default=112, help="3D lattice stride (vx) for EncodedCubeCache reuse (0 = disable, default: 112)")
    ap.add_argument("--enc-cache", default=None, help="Optional NVMe folder for compact int8 encoded-cube disk cache (~480 MB/cube)")
    ap.add_argument("--vram-cubes", type=int, default=3, help="Max compact int8 encoded cubes kept hot in GPU VRAM LRU (default: 3)")
    ap.add_argument("--ram-cubes", type=int, default=14, help="Max compact int8 encoded cubes kept warm in host RAM LRU (default: 14)")
