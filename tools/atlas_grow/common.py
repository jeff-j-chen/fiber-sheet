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
import time
import types
from collections import OrderedDict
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
) -> dict[str, int]:
    """Optionally throttle `model.encode_cube` with CUDA cache cleanup, per-cube rest, and thermal pauses.

    Pass `rest_s=0` and `max_temp_c=0` for unthrottled desktop/server runs; use e.g. `rest_s=0.65,
    max_temp_c=74` on laptops to prevent thermal crashes.
    """
    import torch

    state = {"calls": 0, "pauses": 0}
    if rest_s <= 0 and max_temp_c <= 0:
        return state

    orig_encode = model.encode_cube

    def gentle_encode(ct_t):
        state["calls"] += 1
        if state["calls"] > 1:
            torch.cuda.empty_cache()
            if rest_s > 0:
                time.sleep(rest_s)
            if max_temp_c > 0 and state["calls"] % 2 == 0:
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

    model._compiled_encode_cube = gentle_encode
    return state


def load_atlas_model(
    checkpoint: str | Path | None = None,
    device: str = "cuda",
    vesuvius_src: str | Path | None = None,
    dinovol_src: str | Path | None = None,
    use_ema: bool = True,
):
    """Load an `AtlasSurfaceModel` checkpoint using `patch_grow.load_surface_model`."""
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

    return pg.load_surface_model(str(ckpt_path), device=device, use_ema=use_ema)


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
        ram_chunks: int = 240,
        io_sleep_s: float = 0.0,
        raw_chunk_size: int = 128,
    ):
        self.source = str(source)
        self.ram_cap = int(ram_chunks)
        self.io_sleep_s = float(io_sleep_s)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self.source_reads = 0
        self.disk_hits = 0
        self.ram_hits = 0

        self._zarr_arr = None
        self._raw_dir: Path | None = None

        src_path = Path(self.source).expanduser()
        is_remote = "://" in self.source
        has_zarr_meta = (
            is_remote
            or (src_path / ".zarray").is_file()
            or (src_path / ".zgroup").is_file()
            or (src_path / "zarr.json").is_file()
        )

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

    def _read_chunk(self, kz: int, ky: int, kx: int) -> np.ndarray | None:
        key = (kz, ky, kx)
        if key in self.cache:
            self.cache.move_to_end(key)
            self.ram_hits += 1
            return self.cache[key]

        cz, cy, cx = self.chunk_size
        n_bytes = cz * cy * cx
        blk: np.ndarray | None = None

        if self.cache_dir is not None:
            lf = self.cache_dir / f"{kz}_{ky}_{kx}.bin"
            if lf.is_file() and lf.stat().st_size == n_bytes:
                cand = np.fromfile(lf, dtype=np.uint8).reshape(cz, cy, cx)
                if cand.max() > 0:
                    blk = cand
                    self.disk_hits += 1
                else:
                    try:
                        lf.unlink()
                    except OSError:
                        pass

        if blk is None:
            if self._raw_dir is not None:
                uf = self._raw_dir / str(kz) / str(ky) / str(kx)
                if uf.is_file() and uf.stat().st_size == n_bytes:
                    cand = np.fromfile(uf, dtype=np.uint8).reshape(cz, cy, cx)
                    self.source_reads += 1
                    if cand.max() > 0:
                        blk = cand
            else:
                z0, z1 = kz * cz, min((kz + 1) * cz, self.shape[0])
                y0, y1 = ky * cy, min((ky + 1) * cy, self.shape[1])
                x0, x1 = kx * cx, min((kx + 1) * cx, self.shape[2])
                if z1 > z0 and y1 > y0 and x1 > x0:
                    sub = np.asarray(self._zarr_arr[z0:z1, y0:y1, x0:x1])
                    self.source_reads += 1
                    if sub.dtype != np.uint8:
                        # Handle uint16 CT stores cleanly if encountered
                        sub = (sub >> 8).astype(np.uint8) if sub.dtype == np.uint16 else np.clip(sub, 0, 255).astype(np.uint8)
                    if sub.max() > 0:
                        if sub.shape == (cz, cy, cx):
                            blk = sub
                        else:
                            blk = np.zeros((cz, cy, cx), dtype=np.uint8)
                            blk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub

            if blk is not None and self.cache_dir is not None:
                lf = self.cache_dir / f"{kz}_{ky}_{kx}.bin"
                tmp = str(lf) + ".tmp"
                blk.tofile(tmp)
                os.replace(tmp, lf)
            if self.io_sleep_s > 0 and self.source_reads > 0:
                time.sleep(self.io_sleep_s)

        self.cache[key] = blk
        if len(self.cache) > self.ram_cap:
            self.cache.popitem(last=False)
        return blk

    def __getitem__(self, sl) -> np.ndarray:
        sz, sy, sx = sl
        z0, z1 = int(sz.start), int(sz.stop)
        y0, y1 = int(sy.start), int(sy.stop)
        x0, x1 = int(sx.start), int(sx.stop)
        if z1 <= self.z_min + 16 or z0 >= self.z_max - 16:
            return np.zeros((0, 0, 0), dtype=np.uint8)

        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        cz, cy, cx = self.chunk_size
        for kz in range(max(0, z0 // cz), (z1 - 1) // cz + 1):
            cz0 = kz * cz; dz0 = max(z0, cz0); dz1 = min(z1, cz0 + cz)
            if dz1 <= dz0:
                continue
            for ky in range(max(0, y0 // cy), (y1 - 1) // cy + 1):
                cy0 = ky * cy; dy0 = max(y0, cy0); dy1 = min(y1, cy0 + cy)
                if dy1 <= dy0:
                    continue
                for kx in range(max(0, x0 // cx), (x1 - 1) // cx + 1):
                    cx0 = kx * cx; dx0 = max(x0, cx0); dx1 = min(x1, cx0 + cx)
                    if dx1 <= dx0:
                        continue
                    blk = self._read_chunk(kz, ky, kx)
                    if blk is not None:
                        out[dz0 - z0 : dz1 - z0, dy0 - y0 : dy1 - y0, dx0 - x0 : dx1 - x0] = blk[
                            dz0 - cz0 : dz1 - cz0, dy0 - cy0 : dy1 - cy0, dx0 - cx0 : dx1 - cx0
                        ]
        return out

    def sample_points_zyx(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Fast chunk-grouped nearest-neighbor CT lookup at `(N, 3)` ZYX coordinates."""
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
        for a_, b_ in zip(bnd[:-1], bnd[1:]):
            sel = idx_ok[order[a_:b_]]
            kz, ky, kx = int(kz_a[sel[0]]), int(ky_a[sel[0]]), int(kx_a[sel[0]])
            blk = self._read_chunk(kz, ky, kx)
            if blk is not None:
                out[sel] = blk[pts[sel, 0] - kz * cz, pts[sel, 1] - ky * cy, pts[sel, 2] - kx * cx]
        return out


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
    """Render an unwrapped CT preview PNG of a coarse 20-vx surface grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W, _ = X_xyz.shape
    q = V[:-1, :-1] & V[:-1, 1:] & V[1:, :-1] & V[1:, 1:]
    e = np.maximum(
        np.linalg.norm(X_xyz[:-1, 1:] - X_xyz[:-1, :-1], axis=-1),
        np.linalg.norm(X_xyz[1:, :-1] - X_xyz[:-1, :-1], axis=-1),
    )
    qm = q & (e < 45.0)

    def lift(rr, cc):
        ri = np.clip(np.floor(rr).astype(int), 0, H - 2)
        ci = np.clip(np.floor(cc).astype(int), 0, W - 2)
        v = (rr - ri)[..., None]; u = (cc - ci)[..., None]
        p = (1 - u) * (1 - v) * X_xyz[ri, ci] + u * (1 - v) * X_xyz[ri, ci + 1] + (1 - u) * v * X_xyz[ri + 1, ci] + u * v * X_xyz[ri + 1, ci + 1]
        p[~qm[ri, ci]] = np.nan
        return p

    rr = np.arange(0, H - 1, 1.0 / up)
    cc = np.arange(0, W - 1, 1.0 / up)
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
        for o in (-1.0, 0.0, 1.0):
            pts_zyx = (P[idx] + o * n[idx])[:, ::-1]
            img[idx] += vol_ct.sample_points_zyx(pts_zyx).astype(np.float32) / 3.0

    fig, ax = plt.subplots(figsize=(20, 16), dpi=95)
    ax.imshow(img, cmap="gray", extent=[0, W, H, 0], vmin=55, vmax=200, aspect="equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Column (20-vx)"); ax.set_ylabel("Row (20-vx)")
    fig.savefig(out_png, dpi=95, bbox_inches="tight")
    plt.close(fig)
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
    ap.add_argument("--max-temp", type=int, default=0, help="Optional GPU temp cap in C (0 = disabled; e.g. 74 on laptops)")
    ap.add_argument("--cool-to", type=int, default=70, help="Cool-down target temp in C when --max-temp triggers (default: 70)")
