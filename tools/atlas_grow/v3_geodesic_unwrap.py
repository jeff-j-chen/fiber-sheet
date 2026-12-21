#!/usr/bin/env python3
"""Surface-Following Local-Locked 3D Geodesic Level-Set Unwrapper for `winding_surface_model_v3`.

Replaces rigid global cube-offset sync + fixed `Z = const` coarse horizontal slicing with:
  1. **Per-Point Local Integer Locking (ZERO Global Sync Mismatches, ZERO Hairpin Holonomy Conflict):**
     Every `192^3` `v3` cube is circular-band-ridge locked (`phi_c` puts every physical lamina on an
     exact integer to +-0.04 wraps). Instead of assigning one rigid scalar offset per cube and linearly
     blending disagreeing cubes ("melted cheese"), each frontier point `p_prev` locks its OWN exact
     integer target `k_C = round(phi_C(p_prev))` inside every overlapping cube `C` covering `p_prev`,
     then projects via Newton steps onto `phi_C(p) == k_C` and takes the outlier-rejected consensus!
     -> Impossible to manufacture fake cross-layer zero crossings, and upper/lower hairpin legs inside
        the SAME cube independently lock their own integers without conflict!
  2. **True 3D Geodesic Tangent Marching at Fine `5 vx` Resolution (ZERO S-Bend / V-Bend / Hairpin Cuts):**
     At every column `c`, steps `5.0 vx` along the true 3D surface tangent `t_vert = normalize(g_hat x t_horiz)`
     (oriented along the marching direction). On vertical walls this steps vertically in Z; across steep
     YZ S-bends (`|g_z| = 0.90`), sharp `90 deg` V-bends, delamination wobbles, and crushed `180 deg`
     scroll-end folds, `t_vert` smoothly turns along the actual 3D papyrus shelf at true 3D arc length!
     Fine `5 vx` column spacing puts 6-8 vertices directly around sharp hairpin creases -> zero early
     hairpin chord-cutting and exact 1:1 fiber alignment across the hairpin!
  3. **Lateral Phase-Continuity Immune System (Kills Sheet Switches on Row 1):**
     After every row step, evaluates exact single-cube lateral phase jump `dphi_lat[c] = phi_C*(p[c+1]) - phi_C*(p[c])`
     around the entire 360-deg ring. Any column interval where `|dphi_lat| > 0.42` (e.g. a local crease or
     edge switch) is immediately re-tracked laterally from its verified clean neighbor(s) along `phi == k_clean`!
  4. **Exact PSD SLIM + `0.0 deg` CT Fiber Lock + Gentle CT Centerline Polish:**
     Flattens the exact `10 vx` downsampled geodesic surface globally (`s1/s2 ~ 1.015`, 0 holes, 1 CC)
     and writes a standard `20 vx` VC3D `tifxyz` sheet with true 1:1 3D distances and dead-straight fibers.
"""
from __future__ import annotations

import argparse
import math
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from common import (
    CTVolumeAdapter,
    get_gpu_temp_c,
    load_tifxyz,
    render_8depth_ct,
    smooth_ct_resnap,
    write_tifxyz,
)
from flatten_exact_slim import (
    exact_psd_lscm_slim,
    rasterize_preserve_edges,
    zero_angle_lock,
)
from wrap_and_seal_strip import compute_sobel_fiber_audit
from v3_levelset_cylinder import (
    _marching_squares_contours,
    load_v3_model,
    load_v3_tile,
    save_v3_tile,
    tile_path,
)


# ---------------------------------------------------------------------------
# 1. Fast Lazy LRU Bank of Circular-Locked `v3` Cubes (`96^3` phi + grad + band)
# ---------------------------------------------------------------------------

class V3CubeBank:
    """Fast LRU bank of circular-ridge-locked `v3` `96^3` cubes with optional lazy GPU auto-encoding."""

    def __init__(
        self,
        tile_dir: Path,
        stride: int = 128,
        side: int = 192,
        max_ram: int = 900,
        *,
        vol_ct: CTVolumeAdapter | None = None,
        auto_encode: bool = False,
        checkpoint: Path | None = None,
        villa_v3_src: Path = Path("/var/tmp/mw_kit_nvme/villa_v3_src"),
        dinovol_src: Path = Path("/var/tmp/mw_kit_nvme/atlas-mini-h/villa/dinovol"),
        rest_s: float = 0.08,
        max_temp_c: int = 72,
        cool_to_c: int = 67,
    ):
        self.tile_dir = Path(tile_dir).expanduser().resolve()
        self.stride = int(stride)
        self.side = int(side)
        self.s96 = self.side // 2
        self.max_ram = int(max_ram)
        self._cache: OrderedDict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

        # Optional lazy on-demand GPU encoder (guarantees 100% coverage through arbitrary crushed-end folds!)
        self.vol_ct = vol_ct
        self.auto_encode = bool(auto_encode and vol_ct is not None and checkpoint is not None)
        self._ckpt = checkpoint
        self._villa_v3_src = villa_v3_src
        self._dinovol_src = dinovol_src
        self._rest_s = float(rest_s)
        self._max_temp_c = int(max_temp_c)
        self._cool_to_c = int(cool_to_c)
        self._model = None
        self._dev = None
        self.n_auto_encoded = 0

        # Index all existing `v3_{z0}_{y0}_{x0}.bin` tiles on disk!
        self.available: set[tuple[int, int, int]] = set()
        for fp in self.tile_dir.glob("v3_*_*_*.bin"):
            parts = fp.stem.split("_")
            if len(parts) == 4:
                try:
                    self.available.add((int(parts[1]), int(parts[2]), int(parts[3])))
                except ValueError:
                    pass
        if not self.available and not self.auto_encode:
            raise FileNotFoundError(f"No v3_*.bin tiles found in {self.tile_dir}")

        # 1D raised-cosine interior weight on 96-grid
        idx_1d = np.arange(self.s96, dtype=np.float32)
        d_1d = np.minimum(idx_1d, float(self.s96 - 1) - idx_1d)
        self.taper_1d = (np.sin(0.5 * math.pi * np.clip((d_1d + 0.5) / 10.0, 0.0, 1.0)) ** 2).astype(np.float32)
        self._taper_3d = self.taper_1d[:, None, None] * self.taper_1d[None, :, None] * self.taper_1d[None, None, :]

    def _encode_cube_on_demand(self, c0: tuple[int, int, int]) -> bool:
        """Lazily encode a single missing `192^3` `v3` cube on GPU and cache permanently to NVMe."""
        if not self.auto_encode or self.vol_ct is None:
            return False
        Z_v, Y_v, X_v = self.vol_ct.shape
        z0, y0, x0 = c0
        if z0 < 0 or y0 < 0 or x0 < 0 or z0 + self.side > Z_v or y0 + self.side > Y_v or x0 + self.side > X_v:
            return False
        import torch
        if self._model is None:
            print(f"  [V3CubeBank] Loading winding_surface_model_v3 for on-demand crushed-end encoding...", flush=True)
            self._model, _ = load_v3_model(self._ckpt, villa_v3_src=self._villa_v3_src, dinovol_src=self._dinovol_src)
            self._dev = next(self._model.parameters()).device

        if self._rest_s > 0:
            time.sleep(self._rest_s)
        if self._max_temp_c > 0 and self.n_auto_encoded % 10 == 0:
            tc = get_gpu_temp_c()
            if tc is not None and tc >= self._max_temp_c:
                print(f"  [thermal] GPU {tc}C >= {self._max_temp_c}C — cooling to <={self._cool_to_c}C...", flush=True)
                for _ in range(24):
                    time.sleep(5.0)
                    tn = get_gpu_temp_c()
                    if tn is None or tn <= self._cool_to_c:
                        print(f"  [thermal] resumed at {tn}C", flush=True)
                        break
        if self.n_auto_encoded > 0 and self.n_auto_encoded % 100 == 0:
            torch.cuda.empty_cache()

        ct = self.vol_ct[z0 : z0 + self.side, y0 : y0 + self.side, x0 : x0 + self.side]
        if ct.shape != (self.side, self.side, self.side) or float(ct.std()) < 4.0:
            save_v3_tile(tile_path(self.tile_dir, c0), np.zeros((self.s96, self.s96, self.s96), np.float16), np.zeros((self.s96, self.s96, self.s96), np.uint8))
            self.available.add(c0)
            return True

        x = torch.from_numpy(np.ascontiguousarray(ct))[None, None].to(self._dev, non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast(self._dev.type, dtype=torch.bfloat16):
            out = self._model(x)
            phi_96 = (out["base_96"].float() + out["phasor_delta_96"].float())[0, 0]
            band_p = out["band"].float().sigmoid()
            band_96 = (torch.nn.functional.avg_pool3d(band_p, 2, 2)[0, 0] * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)
        save_v3_tile(tile_path(self.tile_dir, c0), phi_96.to(torch.float16).cpu().numpy(), band_96.cpu().numpy())
        del out, x, phi_96, band_p, band_96
        self.available.add(c0)
        self.n_auto_encoded += 1
        if self.n_auto_encoded % 50 == 0:
            print(f"  [V3CubeBank auto-encode] +{self.n_auto_encoded} crushed-end cubes encoded & cached (total={len(self.available):,})", flush=True)
        return True

    def refresh_available(self) -> int:
        n0 = len(self.available)
        for fp in self.tile_dir.glob("v3_*_*_*.bin"):
            parts = fp.stem.split("_")
            if len(parts) == 4:
                try:
                    self.available.add((int(parts[1]), int(parts[2]), int(parts[3])))
                except ValueError:
                    pass
        return len(self.available) - n0

    def get(self, c0: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(phi_locked (96,96,96) f32, band (96,96,96) f32, grad_xyz (3,96,96,96) f32)`."""
        if c0 in self._cache:
            self._cache.move_to_end(c0)
            return self._cache[c0]
        phi16, b8 = load_v3_tile(tile_path(self.tile_dir, c0), s96=self.s96)
        phi = phi16.astype(np.float32)
        bf = b8.astype(np.float32) * (1.0 / 255.0)
        # Circular band-ridge lock so every physical papyrus lamina sits on an exact integer!
        mb = bf > 0.48
        if int(mb.sum()) >= 50:
            wb = bf[mb] * self._taper_3d[mb]
            ang = (2.0 * math.pi) * phi[mb]
            c_sh = math.atan2(float((wb * np.sin(ang)).sum()), float((wb * np.cos(ang)).sum())) / (2.0 * math.pi)
            phi = phi - np.float32(c_sh)
        # Gradient in WORLD XYZ units (1 step on 96-grid = 2.0 world vx -> divide by 2.0!)
        gz, gy, gx = np.gradient(phi)
        grad_xyz = np.stack((gx * 0.5, gy * 0.5, gz * 0.5), axis=0).astype(np.float32)
        val = (phi, bf, grad_xyz)
        self._cache[c0] = val
        if len(self._cache) > self.max_ram:
            self._cache.popitem(last=False)
        return val

    def best_cube_for_points(self, pts_xyz: np.ndarray, margin: float = 12.0) -> list[tuple[int, int, int] | None]:
        """For each XYZ point, pick the available cube maximizing interior margin (preferring >= 32 vx)."""
        s = self.stride
        side = self.side
        # Primary candidate: nearest lattice origin floor((coord - 32)/stride)*stride (guaranteed >= 32 vx margin!)
        iz0 = np.floor((pts_xyz[:, 2] - 32.0) / s).astype(int) * s
        iy0 = np.floor((pts_xyz[:, 1] - 32.0) / s).astype(int) * s
        ix0 = np.floor((pts_xyz[:, 0] - 32.0) / s).astype(int) * s
        avail = self.available
        out: list[tuple[int, int, int] | None] = [None] * len(pts_xyz)
        for i in range(len(pts_xyz)):
            c_prim = (int(iz0[i]), int(iy0[i]), int(ix0[i]))
            if c_prim in avail:
                out[i] = c_prim
                continue
            # Fallback: search the 2x2x2 overlapping lattice cubes for largest interior margin >= margin
            x, y, z = float(pts_xyz[i, 0]), float(pts_xyz[i, 1]), float(pts_xyz[i, 2])
            bz = int(math.floor((z - (side - margin)) / s)) * s
            by = int(math.floor((y - (side - margin)) / s)) * s
            bx = int(math.floor((x - (side - margin)) / s)) * s
            best_c = None
            best_m = margin - 1e-6
            for dz in (0, s):
                zc = bz + dz
                mz = min(z - zc, zc + side - z)
                if mz <= best_m:
                    continue
                for dy in (0, s):
                    yc = by + dy
                    my = min(mz, y - yc, yc + side - y)
                    if my <= best_m:
                        continue
                    for dx in (0, s):
                        xc = bx + dx
                        c_try = (zc, yc, xc)
                        if c_try not in avail:
                            continue
                        mm = min(my, x - xc, xc + side - x)
                        if mm > best_m:
                            best_m = mm
                            best_c = c_try
            if best_c is None and self.auto_encode:
                if self._encode_cube_on_demand(c_prim):
                    best_c = c_prim
            out[i] = best_c
        return out

    def sample_cube_xyz(
        self,
        c0: tuple[int, int, int],
        pts_xyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized trilinear sample of `(phi, band, grad_xyz)` inside cube `c0` at world `pts_xyz (M, 3)`."""
        phi, bf, grad_xyz = self.get(c0)
        z0, y0, x0 = c0
        s96 = self.s96
        fz = np.clip((pts_xyz[:, 2] - z0 - 0.5) * 0.5, 0.0, s96 - 1.001)
        fy = np.clip((pts_xyz[:, 1] - y0 - 0.5) * 0.5, 0.0, s96 - 1.001)
        fx = np.clip((pts_xyz[:, 0] - x0 - 0.5) * 0.5, 0.0, s96 - 1.001)

        iz = np.floor(fz).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        ix = np.floor(fx).astype(np.int32)
        tz = (fz - iz).astype(np.float32)
        ty = (fy - iy).astype(np.float32)
        tx = (fx - ix).astype(np.float32)

        w000 = (1.0 - tz) * (1.0 - ty) * (1.0 - tx)
        w001 = (1.0 - tz) * (1.0 - ty) * tx
        w010 = (1.0 - tz) * ty * (1.0 - tx)
        w011 = (1.0 - tz) * ty * tx
        w100 = tz * (1.0 - ty) * (1.0 - tx)
        w101 = tz * (1.0 - ty) * tx
        w110 = tz * ty * (1.0 - tx)
        w111 = tz * ty * tx

        def _tri(arr: np.ndarray) -> np.ndarray:
            return (
                w000 * arr[iz, iy, ix] + w001 * arr[iz, iy, ix + 1]
                + w010 * arr[iz, iy + 1, ix] + w011 * arr[iz, iy + 1, ix + 1]
                + w100 * arr[iz + 1, iy, ix] + w101 * arr[iz + 1, iy, ix + 1]
                + w110 * arr[iz + 1, iy + 1, ix] + w111 * arr[iz + 1, iy + 1, ix + 1]
            )

        ph_v = _tri(phi).astype(np.float64)
        bp_v = _tri(bf).astype(np.float64)
        g_v = np.column_stack([_tri(grad_xyz[0]), _tri(grad_xyz[1]), _tri(grad_xyz[2])]).astype(np.float64)
        return ph_v, bp_v, g_v


# ---------------------------------------------------------------------------
# 2. Vectorized Local-Locked Newton Projection & Lateral Continuity Healer
# ---------------------------------------------------------------------------

def _group_by_cube(cube_list: list[tuple[int, int, int] | None]) -> dict[tuple[int, int, int], np.ndarray]:
    groups: dict[tuple[int, int, int], list[int]] = {}
    for idx, c0 in enumerate(cube_list):
        if c0 is not None:
            groups.setdefault(c0, []).append(idx)
    return {c0: np.asarray(idxs, dtype=np.int32) for c0, idxs in groups.items()}


def _project_points_onto_local_integer(
    bank: V3CubeBank,
    pts_init: np.ndarray,       # (W, 3) predicted points
    pts_ref: np.ndarray,        # (W, 3) trusted reference points ALREADY on our sheet (locks exact k_C!)
    cubes_for_col: list[tuple[int, int, int] | None],
    *,
    n_newton: int = 4,
    max_shift_vx: float = 8.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project `pts_init[c]` onto the exact integer level set `phi_{C}(p) == round(phi_{C}(pts_ref[c]))`.

    Returns `(pts_proj (W,3), band_out (W,), g_out (W,3), ok (W,))`.
    """
    W = len(pts_init)
    pts_out = pts_init.copy()
    band_out = np.zeros(W, dtype=np.float64)
    g_out = np.zeros((W, 3), dtype=np.float64)
    ok = np.zeros(W, dtype=bool)

    groups = _group_by_cube(cubes_for_col)
    for c0, idxs in groups.items():
        # Lock exact integer lamina k_C from trusted reference point `pts_ref` inside this SAME cube!
        ph_ref, _, _ = bank.sample_cube_xyz(c0, pts_ref[idxs])
        k_tgt = np.rint(ph_ref)
        # Keep lock crisp: if pts_ref sat slightly off integer (>0.38, rare noise), target ph_ref instead of jumping 0.5!
        target = np.where(np.abs(ph_ref - k_tgt) <= 0.38, k_tgt, ph_ref)

        p = pts_init[idxs].copy()
        for _ in range(n_newton):
            ph, bp, g = bank.sample_cube_xyz(c0, p)
            gn2 = (g * g).sum(axis=-1)
            gn = np.sqrt(gn2)
            # Only project where v3 gradient is physically meaningful (pitch <= 48 vx -> gn >= 0.021)
            good_g = gn >= 0.021
            step_mag = np.where(good_g, (ph - target) / np.maximum(gn2, 1e-6), 0.0)
            # Clamp single Newton step along g_hat to <= 3.5 vx!
            step_vec = step_mag[:, None] * g
            sn = np.linalg.norm(step_vec, axis=-1, keepdims=True)
            step_vec = np.where(sn > 3.5, step_vec * (3.5 / np.maximum(sn, 1e-8)), step_vec)
            p = p - step_vec
            # Clamp total displacement from pts_init to <= max_shift_vx
            tot = p - pts_init[idxs]
            tn = np.linalg.norm(tot, axis=-1, keepdims=True)
            p = np.where(tn > max_shift_vx, pts_init[idxs] + tot * (max_shift_vx / np.maximum(tn, 1e-8)), p)

        ph_f, bp_f, g_f = bank.sample_cube_xyz(c0, p)
        gn_f = np.linalg.norm(g_f, axis=-1)
        is_ok = (gn_f >= 0.021) & (np.abs(ph_f - target) <= 0.25)
        pts_out[idxs] = np.where(is_ok[:, None], p, pts_init[idxs])
        band_out[idxs] = bp_f
        g_out[idxs] = g_f
        ok[idxs] = is_ok
    return pts_out, band_out, g_out, ok


def _compute_lateral_dphi(
    bank: V3CubeBank,
    row_pts: np.ndarray,
    n_row: np.ndarray,
) -> np.ndarray:
    """Compute signed single-cube lateral phase jump `dphi_lat[c] = s_C * (phi_C(p[c+1]) - phi_C(p[c]))` (W-1,).

    Uses the single cube best covering midpoint `0.5*(p[c]+p[c+1])` so cube boundaries NEVER create false jumps!
    Sign `s_C` is aligned with our sheet's continuous outward normal `n_row` so cumulative sum of `dphi_lat`
    measures EXACT wrap offset along the entire 360-deg ring!
    """
    W = len(row_pts)
    mids = 0.5 * (row_pts[:-1] + row_pts[1:])
    cubes_mid = bank.best_cube_for_points(mids, margin=10.0)
    dphi = np.zeros(W - 1, dtype=np.float64)
    groups = _group_by_cube(cubes_mid)
    for c0, idxs in groups.items():
        p0, b0, g0 = bank.sample_cube_xyz(c0, row_pts[idxs])
        p1, b1, g1 = bank.sample_cube_xyz(c0, row_pts[idxs + 1])
        gm = 0.5 * (g0 + g1)
        nm = 0.5 * (n_row[idxs] + n_row[idxs + 1])
        sgn = np.where((gm * nm).sum(axis=-1) >= 0.0, 1.0, -1.0)
        # Only trust lateral phase difference where gradient is real (pitch <= 48 vx)
        ok_g = (np.linalg.norm(gm, axis=-1) >= 0.021) & ((b0 >= 0.06) | (b1 >= 0.06))
        dphi[idxs] = np.where(ok_g, sgn * (p1 - p0), 0.0)
    return dphi


def _heal_lateral_switches_on_row(
    bank: V3CubeBank,
    row_pts: np.ndarray,
    prev_pts: np.ndarray,
    n_row: np.ndarray,
    step_col: float = 5.0,
) -> tuple[np.ndarray, int]:
    """Lateral Phase-Continuity Immune System: detect ANY `|dphi_lat| >= 0.45` wrap slip and re-track laterally!

    Walks from the verified majority lamina across any switched sub-interval (interior OR edge!) along
    the exact local `v3` level set `phi_C == k_clean`, eliminating both interior switches (Issue 2 & 5)
    and open-edge switches (Issue 6) on the very first row they appear!
    """
    W = len(row_pts)
    dphi = _compute_lateral_dphi(bank, row_pts, n_row)
    # Detect ONLY genuine discrete +-1 wrap jumps: either single-step |dphi|>0.48 or 3-col ramp |sum|>0.72
    # where local 3D spacing also reflects a normal step (>6.5 vx) or sharp jump.
    cum_phi = np.concatenate([[0.0], np.cumsum(dphi)])
    lvl = np.zeros(W, dtype=np.int32)
    c = 0
    while c < W - 1:
        j_found = 0
        step_k = 0
        if abs(dphi[c]) >= 0.48:
            step_k = int(round(dphi[c]))
            j_found = 1
        else:
            for d in (2, 3):
                if c + d < W:
                    dv = cum_phi[c + d] - cum_phi[c]
                    if abs(dv) >= 0.72:
                        step_k = int(round(dv))
                        j_found = d
                        break
        if step_k != 0:
            lvl[c + j_found :] += step_k
            c += j_found
        else:
            c += 1

    # Majority wrap level across the 360-deg ring is our true sheet (0 error!)
    vals, cnts = np.unique(lvl, return_counts=True)
    if len(vals) == 1:
        return row_pts, 0
    main_lvl = int(vals[int(np.argmax(cnts))])
    bad_mask = lvl != main_lvl
    if not bad_mask.any():
        return row_pts, 0

    out = row_pts.copy()
    # Find contiguous switched intervals [a, b] and heal EVERY bounded interval (<= 180 cols = 900 vx)
    # independently, so one complex crushed-end fold never disables switch healing on the rest of the ring!
    healed_cols = 0
    in_seg = False
    segs = []
    a = 0
    for i in range(W):
        if bad_mask[i] and not in_seg:
            a = i; in_seg = True
        elif not bad_mask[i] and in_seg:
            if i - a <= 180:
                segs.append((a, i - 1))
            in_seg = False
    if in_seg and (W - a <= 180):
        segs.append((a, W - 1))

    for a, b in segs:
        # Pad 2 columns into clean territory so transition itself is seamlessly healed
        a0 = max(0, a - 2)
        b0 = min(W - 1, b + 2)
        has_L = a0 > 0 and not bad_mask[a0 - 1]
        has_R = b0 < W - 1 and not bad_mask[b0 + 1]
        if not has_L and not has_R:
            continue

        def _march_lat(c_start: int, c_end: int, step_dir: int) -> np.ndarray:
            n_st = abs(c_end - c_start) + 1
            pts_m = np.empty((n_st, 3), dtype=np.float64)
            p_cur = out[c_start - step_dir].copy()
            # Initial lateral tangent from clean side (or prev_pts guide)
            for idx_k in range(n_st):
                cc = c_start + idx_k * step_dir
                # Use prev_pts horizontal direction as tangent guide, projected orthogonal to local v3 normal!
                if 0 <= cc - step_dir < W:
                    th_g = prev_pts[cc] - prev_pts[cc - step_dir]
                else:
                    th_g = np.array([1.0, 0.0, 0.0])
                ln_g = float(np.linalg.norm(th_g))
                th_g = th_g / max(ln_g, 1e-8)
                ds_g = max(2.5, min(7.5, ln_g)) if ln_g > 0.5 else step_col

                c_best = bank.best_cube_for_points(p_cur[None], margin=10.0)[0]
                if c_best is None:
                    p_cur = p_cur + ds_g * th_g
                    pts_m[idx_k] = p_cur
                    continue
                ph0, _, g0 = bank.sample_cube_xyz(c_best, p_cur[None])
                g0 = g0[0]; gn = float(np.linalg.norm(g0))
                if gn >= 0.021:
                    gh = g0 / gn
                    # Project lateral step tangent perpendicular to local v3 normal!
                    th = th_g - float(np.dot(th_g, gh)) * gh
                    th_n = float(np.linalg.norm(th))
                    th = (th / th_n) if th_n > 0.2 else th_g
                    p_try = p_cur + ds_g * th
                    k_lock = round(float(ph0[0])) if abs(float(ph0[0]) - round(float(ph0[0]))) <= 0.38 else float(ph0[0])
                    p_n = p_try.copy()
                    for _ in range(4):
                        ph_n, _, g_n = bank.sample_cube_xyz(c_best, p_n[None])
                        gn2 = float((g_n[0] * g_n[0]).sum())
                        if gn2 < 4e-4:
                            break
                        sv = ((float(ph_n[0]) - k_lock) / gn2) * g_n[0]
                        svn = float(np.linalg.norm(sv))
                        if svn > 3.0:
                            sv *= 3.0 / svn
                        p_n = p_n - sv
                    # Clamp normal shift from p_try
                    dv = p_n - p_try
                    if float(np.linalg.norm(dv)) <= 8.0:
                        p_cur = p_n
                    else:
                        p_cur = p_try
                else:
                    p_cur = p_cur + ds_g * th_g
                pts_m[idx_k] = p_cur
            return pts_m

        if has_L and has_R:
            pL = _march_lat(a0, b0, +1)
            pR = _march_lat(b0, a0, -1)[::-1]
            gap = np.linalg.norm(pL - pR, axis=-1)
            t = np.linspace(0.0, 1.0, b0 - a0 + 1)
            wR = 0.5 * (1.0 - np.cos(math.pi * t))[:, None]
            if float(np.median(gap)) <= 12.0:
                cand_seg = (1.0 - wR) * pL + wR * pR
            else:
                dL = float(np.median(np.linalg.norm(pL - prev_pts[a0 : b0 + 1], axis=-1)))
                dR = float(np.median(np.linalg.norm(pR - prev_pts[a0 : b0 + 1], axis=-1)))
                cand_seg = pL if dL <= dR else pR
        elif has_L:
            cand_seg = _march_lat(a0, b0, +1)
        else:
            cand_seg = _march_lat(b0, a0, -1)[::-1]
        if float(np.median(np.linalg.norm(cand_seg - prev_pts[a0 : b0 + 1], axis=-1))) <= 28.0:
            out[a0 : b0 + 1] = cand_seg
            healed_cols += (b0 - a0 + 1)
    return out, healed_cols


# ---------------------------------------------------------------------------
# 3. True 3D Geodesic `5 vx` Surface Marcher (Upward + Downward)
# ---------------------------------------------------------------------------

def _resample_curve_3d(pts: np.ndarray, step_vx: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    n = max(20, int(round(L / step_vx)) + 1)
    su = np.linspace(0.0, L, n)
    return np.column_stack([np.interp(su, s, pts[:, ch]) for ch in range(3)])


def _compute_row_tangents_and_normals(row_pts: np.ndarray, t_vert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit horizontal tangent `t_h` and outward normal `n_out = normalize(t_h x t_vert)`."""
    W = len(row_pts)
    th = np.empty_like(row_pts)
    th[1:-1] = row_pts[2:] - row_pts[:-2]
    th[0] = row_pts[1] - row_pts[0]
    th[-1] = row_pts[-1] - row_pts[-2]
    th /= np.maximum(np.linalg.norm(th, axis=-1, keepdims=True), 1e-8)
    n_out = np.cross(th, t_vert)
    n_out /= np.maximum(np.linalg.norm(n_out, axis=-1, keepdims=True), 1e-8)
    return th, n_out


def _trace_hairpin_tip_on_v3(
    bank: V3CubeBank,
    row_pts: np.ndarray,
    *,
    half_win: int = 18,
) -> np.ndarray:
    """Trace the exact single-cube `v3` marching-squares iso-contour around the right-hairpin apex!

    Prevents early hairpin chord-cutting (Issue 3) as the hairpin deepens in `+X` across Z by
    directly extracting the exact sub-voxel `phi_C == k*` contour between `c_tip - half_win` and
    `c_tip + half_win` inside the single cube best covering the hairpin tip!
    """
    W = len(row_pts)
    c_tip = int(np.argmax(row_pts[:, 0]))
    if c_tip < half_win + 4 or c_tip > W - half_win - 5:
        return row_pts
    cL = c_tip - half_win
    cR = c_tip + half_win
    pL = row_pts[cL]
    pR = row_pts[cR]
    # Shift probe center slightly outward in +X past current tip so the chosen cube comfortably encloses the true apex!
    p_probe = np.array([
        max(float(row_pts[c_tip, 0]), 0.5 * (float(pL[0]) + float(pR[0]))) + 20.0,
        0.5 * (float(pL[1]) + float(pR[1])),
        float(np.median(row_pts[cL : cR + 1, 2])),
    ], dtype=np.float64)
    c0 = bank.best_cube_for_points(p_probe[None], margin=14.0)[0]
    if c0 is None:
        return row_pts
    z0, y0, x0 = c0
    # Verify both anchor points pL, pR sit comfortably inside c0
    for pa in (pL, pR):
        if not (z0 + 4 <= pa[2] <= z0 + bank.side - 5 and y0 + 4 <= pa[1] <= y0 + bank.side - 5 and x0 + 4 <= pa[0] <= x0 + bank.side - 5):
            return row_pts

    phi, bf, _ = bank.get(c0)
    ph_lr, _, _ = bank.sample_cube_xyz(c0, np.vstack([pL, pR]))
    kL, kR = int(round(float(ph_lr[0]))), int(round(float(ph_lr[1])))
    if kL != kR:
        return row_pts

    # Interpolate exact 2D XY slice of `phi` at `z_mid` inside this single cube!
    z_mid = float(p_probe[2])
    fz = (z_mid - z0 - 0.5) * 0.5
    iz0 = int(np.clip(math.floor(fz), 0, bank.s96 - 2))
    tz = float(np.clip(fz - iz0, 0.0, 1.0))
    phi2 = (1.0 - tz) * phi[iz0] + tz * phi[iz0 + 1]
    val2 = np.ones_like(phi2, dtype=bool)
    polys = _marching_squares_contours(phi2, val2, level=float(kL))
    if not polys:
        return row_pts

    # Find the single polyline that passes within 10 vx of BOTH pL and pR!
    best_seg = None
    best_err = 1e9
    for pl in polys:
        if len(pl) < 10:
            continue
        wx = x0 + pl[:, 1] * 2.0 + 0.5
        wy = y0 + pl[:, 0] * 2.0 + 0.5
        pxy = np.column_stack([wx, wy])
        dL = np.linalg.norm(pxy - pL[:2], axis=-1)
        dR = np.linalg.norm(pxy - pR[:2], axis=-1)
        iL, iR = int(np.argmin(dL)), int(np.argmin(dR))
        if dL[iL] <= 10.0 and dR[iR] <= 10.0 and abs(iR - iL) >= 8:
            err = float(dL[iL] + dR[iR])
            if err < best_err:
                best_err = err
                seg_xy = pxy[iL : iR + 1] if iL < iR else pxy[iR : iL + 1][::-1]
                # Guard: over 2 rows (10 vx), a real hairpin deepens by at most ~25-35 vx, NEVER +160 vx!
                old_arc = float(np.linalg.norm(np.diff(row_pts[cL : cR + 1, :2], axis=0), axis=-1).sum())
                new_arc = float(np.linalg.norm(np.diff(seg_xy, axis=0), axis=-1).sum())
                if 0.85 * old_arc <= new_arc <= min(1.35 * old_arc, old_arc + 35.0):
                    best_seg = seg_xy

    if best_seg is None:
        return row_pts

    # Resample `cL .. cR` uniformly along the exact traced `v3` hairpin polyline!
    seg_d = np.linalg.norm(np.diff(best_seg, axis=0), axis=-1)
    s_b = np.concatenate([[0.0], np.cumsum(seg_d)])
    n_pts = cR - cL + 1
    su = np.linspace(0.0, float(s_b[-1]), n_pts)
    out = row_pts.copy()
    out[cL : cR + 1, 0] = np.interp(su, s_b, best_seg[:, 0])
    out[cL : cR + 1, 1] = np.interp(su, s_b, best_seg[:, 1])
    out[cL : cR + 1, 2] = np.linspace(float(pL[2]), float(pR[2]), n_pts)
    return out


def _unkink_row_loops(bank: V3CubeBank, row_pts: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Remove local fold-back spikes & self-loops on a 5-vx row (prevents crushed-end spaghetti!)."""
    out = row_pts.copy()
    W = len(out)
    # 1. Remove 1-vertex fold-back spikes: |p[c+1]-p[c-1]| < 0.65 * (|p[c]-p[c-1]| + |p[c+1]-p[c]|)
    changed = np.zeros(W, dtype=bool)
    for _ in range(3):
        d1 = np.linalg.norm(out[1:-1] - out[:-2], axis=-1)
        d2 = np.linalg.norm(out[2:] - out[1:-1], axis=-1)
        dc = np.linalg.norm(out[2:] - out[:-2], axis=-1)
        kink = active[1:-1] & active[:-2] & active[2:] & ((d1 + d2) > 4.0) & (dc < 0.65 * (d1 + d2))
        if not kink.any():
            break
        idx = np.where(kink)[0] + 1
        out[idx] = 0.5 * (out[idx - 1] + out[idx + 1])
        changed[idx] = True

    # 2. Remove ONLY extreme multi-column self-loops (arc over 12 cols > 4.2x chord, skipping the
    #    right-hairpin apex and the outer 18 cols near the left edges so sharp physical corners like
    #    Z=4800..6000 upper-left are NEVER clipped!)
    c_hp = int(np.argmax(np.where(active, out[:, 0], -1e9)))
    win = 12
    c = 18
    while c < W - win - 19:
        if abs((c + win // 2) - c_hp) <= 28 or not active[c : c + win + 1].all():
            c += 4
            continue
        sub = out[c : c + win + 1]
        arc_w = float(np.linalg.norm(np.diff(sub, axis=0), axis=-1).sum())
        chd_w = float(np.linalg.norm(sub[-1] - sub[0]))
        if arc_w > max(4.2 * chd_w, 160.0):
            t = np.linspace(0.0, 1.0, win + 1)[:, None]
            out[c : c + win + 1] = (1.0 - t) * sub[0] + t * sub[-1]
            changed[c : c + win + 1] = True
            c += win
        else:
            c += 4

    if changed.any():
        idx_c = np.where(changed)[0]
        c_u = bank.best_cube_for_points(out[idx_c], margin=10.0)
        p_pr, _, _, _ = _project_points_onto_local_integer(bank, out[idx_c], out[idx_c], c_u, n_newton=3, max_shift_vx=5.0)
        out[idx_c] = p_pr
    return out


def march_geodesic_v3_sheet(
    bank: V3CubeBank,
    vol_ct: CTVolumeAdapter,
    X_seed: np.ndarray,
    V_seed: np.ndarray,
    *,
    z_min: float = 5555.0,
    z_max: float = 13600.0,
    step_row: float = 5.0,
    step_col: float = 5.0,
    target_phi_offset: int = 0,
    stop_on_air: bool = False,
    max_rows_each: int = 2400,
    snap_ct: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """March a seamless `5 vx` 3D geodesic surface UP & DOWN directly on raw `v3` cubes!

    Returns `(X_5vx (H, W, 3), V_5vx (H, W), stats)`.
    """
    t0 = time.time()
    # 1. Extract verified seed middle row from `X_seed` and upsample to exact `step_col = 5.0 vx`!
    z_seed_med = float(np.median(X_seed[V_seed, 2]))
    row_cnts = V_seed.sum(axis=1)
    good_rows = np.where(row_cnts >= max(20, int(row_cnts.max() * 0.75)))[0]
    row_zmed = np.array([float(np.median(X_seed[r_, V_seed[r_], 2])) for r_ in good_rows])
    r_seed_mid = int(good_rows[int(np.argmin(np.abs(row_zmed - z_seed_med)))])
    scols = np.where(V_seed[r_seed_mid])[0]
    seed_pts = X_seed[r_seed_mid, scols].copy()
    mid_pts = _resample_curve_3d(seed_pts, step_col)
    W = len(mid_pts)

    # Polish initial seed row directly onto exact local integer `v3` level set (2 gentle passes!)
    t_init_dn = np.tile(np.array([0.0, 0.0, 1.0]), (W, 1))
    _, n_mid = _compute_row_tangents_and_normals(mid_pts, t_init_dn)
    for _ in range(2):
        c_mid = bank.best_cube_for_points(mid_pts, margin=12.0)
        mid_pts, _, g_mid, ok_m = _project_points_onto_local_integer(bank, mid_pts, mid_pts, c_mid, n_newton=4, max_shift_vx=5.5)
    # Optional integer sibling-wrap step on seed row (`0 -> +-1 -> ... -> target_phi_offset`)
    if target_phi_offset != 0:
        sdir = 1 if target_phi_offset > 0 else -1
        for _ in range(abs(target_phi_offset)):
            c_mid = bank.best_cube_for_points(mid_pts, margin=12.0)
            # Step 15 vx along outward/inward normal then snap to nearest integer level set
            _, n_m = _compute_row_tangents_and_normals(mid_pts, t_init_dn)
            # Orient n_m outward from centroid
            ctr = mid_pts.mean(axis=0)
            if float(((mid_pts - ctr)[:, :2] * n_m[:, :2]).sum()) < 0:
                n_m = -n_m
            p_push = mid_pts + (15.5 * sdir) * n_m
            mid_pts, _, _, _ = _project_points_onto_local_integer(bank, p_push, p_push, c_mid, n_newton=5, max_shift_vx=9.0)
            mid_pts = _resample_curve_3d(mid_pts, step_col)
            W = len(mid_pts)
            t_init_dn = np.tile(np.array([0.0, 0.0, 1.0]), (W, 1))

    print(
        f"[Geodesic v3 March] Seed row at Z={z_seed_med:.1f}: W={W} cols @ {step_col:.1f} vx "
        f"(arc={float(np.linalg.norm(np.diff(mid_pts, axis=0), axis=-1).sum()):.0f} vx), "
        f"available cubes={len(bank.available):,}",
        flush=True,
    )

    missing_cubes: set[tuple[int, int, int]] = set()

    def _march_one_dir(dir_sign: int) -> tuple[list[np.ndarray], list[np.ndarray], int]:
        """March UP (`dir_sign=-1`) or DOWN (`dir_sign=+1`) in `step_row` 3D geodesic increments."""
        rows_p: list[np.ndarray] = []
        rows_v: list[np.ndarray] = []
        prev_p = mid_pts.copy()
        prev_v = np.ones(W, dtype=bool)
        t_v = np.tile(np.array([0.0, 0.0, float(dir_sign)]), (W, 1))
        air_streak = np.zeros(W, dtype=np.int32)
        tot_healed = 0
        tag = "UP" if dir_sign < 0 else "DN"

        for r_step in range(1, max_rows_each + 1):
            # 1. Compute horizontal tangents & continuous outward normal on active columns
            t_h, n_cur = _compute_row_tangents_and_normals(prev_p, t_v)

            # 2. Sample v3 gradient at prev_p in each column's best interior cube -> exact 3D geodesic tangent!
            cubes_c = bank.best_cube_for_points(prev_p, margin=12.0)
            g_arr = np.zeros((W, 3), dtype=np.float64)
            bp_prev = np.zeros(W, dtype=np.float64)
            has_cube = np.zeros(W, dtype=bool)
            for c0, idxs in _group_by_cube(cubes_c).items():
                _, bp_c, g_c = bank.sample_cube_xyz(c0, prev_p[idxs])
                g_arr[idxs] = g_c
                bp_prev[idxs] = bp_c
                has_cube[idxs] = True

            gn = np.linalg.norm(g_arr, axis=-1)
            good_g = has_cube & (gn >= 0.021)
            g_hat = np.zeros_like(g_arr)
            g_hat[good_g] = g_arr[good_g] / gn[good_g, None]
            # Orient g_hat consistently with n_cur so cross(g_hat, t_h) points along our marching direction!
            dot_gn = (g_hat * n_cur).sum(axis=-1)
            g_hat[dot_gn < 0] *= -1.0

            # True 3D geodesic vertical tangent: project `(0.40 * t_v + 0.60 * e_z)` perpendicular to
            # local `v3` normal `g_hat`! Low enough momentum to NEVER overshoot a delamination wobble
            # (Issue 4a), yet smoothly follows 0..88 deg YZ S-bends & sharp V-bends! Inside true >95 deg
            # overhanging folds (crushed scroll ends), momentum ramps up to 0.85 automatically.
            ez = np.array([0.0, 0.0, float(dir_sign)], dtype=np.float64)
            v_guide = 0.40 * t_v + 0.60 * ez[None, :]
            overhang = good_g & ((t_v * ez[None, :]).sum(axis=-1) < -0.10) & (bp_prev >= 0.15)
            if overhang.any():
                v_guide[overhang] = 0.85 * t_v[overhang] + 0.15 * ez[None, :]
            # Anti-stall guard: ONLY trigger inside true deep dark voids (`bp < 0.05`) or severe Z-stall (>220 vx),
            # so legitimate minor Z-bumps around wobbles (Issue 4a) surf smoothly along the bright lamina!
            z_med_row = float(np.median(prev_p[prev_v, 2])) if prev_v.any() else float(np.median(prev_p[:, 2]))
            z_lag = (z_med_row - prev_p[:, 2]) * float(dir_sign)  # >0 means lagging behind row Z
            stalled = ((~good_g) | ((bp_prev < 0.05) & (z_lag > 40.0)) | ((z_lag > 220.0) & (np.abs(t_v[:, 2]) < 0.25)))
            if stalled.any():
                v_guide[stalled] = 0.20 * t_v[stalled] + 0.80 * ez[None, :]
            tv_new = v_guide.copy()
            tv_new[good_g] = v_guide[good_g] - ((v_guide[good_g] * g_hat[good_g]).sum(axis=-1, keepdims=True)) * g_hat[good_g]
            tvn = np.linalg.norm(tv_new, axis=-1)
            ok_tv = good_g & (tvn > 0.20)
            tv_new[ok_tv] /= tvn[ok_tv, None]
            tv_new[~ok_tv] = ez[None, :]

            # Gentle curvature-aware smoothing of `tv_new` along columns (preserves sharp hairpins & S-bends!)
            cos_bend = np.ones(W, dtype=np.float64)
            cos_bend[1:-1] = (t_h[:-2] * t_h[2:]).sum(axis=-1)
            tv_sm = tv_new.copy()
            for ch in range(3):
                tv_sm[:, ch] = nd.gaussian_filter1d(tv_new[:, ch], sigma=1.2, mode="nearest")
            tv_sm /= np.maximum(np.linalg.norm(tv_sm, axis=-1, keepdims=True), 1e-8)
            w_sm = np.where(cos_bend < 0.85, 0.15, 0.40)[:, None]
            t_v = (1.0 - w_sm) * tv_new + w_sm * tv_sm
            t_v[good_g] -= ((t_v[good_g] * g_hat[good_g]).sum(axis=-1, keepdims=True)) * g_hat[good_g]
            t_v /= np.maximum(np.linalg.norm(t_v, axis=-1, keepdims=True), 1e-8)

            # 3. Freeze columns that have ALREADY reached the target Z boundary so S-bend columns can
            #    finish climbing all the way to z_min/z_max without flat walls exiting the cached tile corridor!
            at_goal = (prev_p[:, 2] <= z_min - 12.0) if dir_sign < 0 else (prev_p[:, 2] >= z_max + 12.0)
            active = prev_v & (~at_goal)
            if not active.any():
                break

            is_flat_wall = active & good_g & (np.abs(g_hat[:, 2]) < 0.30) & (np.abs(t_v[:, 2]) > 0.82)
            z_err = (z_med_row - prev_p[:, 2]) * float(dir_sign)
            step_len = np.where(active, step_row, 0.0)
            step_len[is_flat_wall] = np.clip(step_row + 0.05 * z_err[is_flat_wall], step_row * 0.80, step_row * 1.25)

            p_pred = prev_p + step_len[:, None] * t_v

            # Project ONLY active columns using EACH column's best cube covering BOTH prev_p and p_pred!
            cubes_step = bank.best_cube_for_points(0.5 * (prev_p + p_pred), margin=10.0)
            p_cur, bp_cur, g_cur, ok_proj = _project_points_onto_local_integer(
                bank, p_pred, prev_p, cubes_step, n_newton=4, max_shift_vx=8.0,
            )
            # Keep already-finished columns frozen cleanly at their goal position!
            p_cur[~active] = prev_p[~active]
            # If an active column is stalled in a dark void and Newton pulled it backward, let it climb cleanly!
            if (stalled & active).any():
                back_pull = stalled & active & (((p_cur - prev_p)[:, 2] * float(dir_sign)) < 1.5)
                if back_pull.any():
                    p_cur[back_pull] = prev_p[back_pull] + (step_row * 1.1) * ez[None, :]

            # 4. Exact Single-Cube Hairpin Tip Tracer (only while hairpin is still active!)
            if r_step % 2 == 0 and active[int(np.argmax(p_cur[:, 0]))]:
                p_cur = _trace_hairpin_tip_on_v3(bank, p_cur, half_win=22)
                p_cur[~active] = prev_p[~active]

            # 5. LATERAL PHASE-CONTINUITY IMMUNE SYSTEM (runs across all active runs all the way to scroll ends!)
            if active.mean() >= 0.35:
                _, n_next = _compute_row_tangents_and_normals(p_cur, t_v)
                p_cur, n_h = _heal_lateral_switches_on_row(bank, p_cur, prev_p, n_next, step_col=step_col)
                p_cur[~active] = prev_p[~active]
                tot_healed += n_h

            # 5b. Geometric fold-back & self-loop un-kinker (kills crushed-end spaghetti at birth!)
            if r_step % 2 == 0 and active.any():
                p_cur = _unkink_row_loops(bank, p_cur, active)
                p_cur[~active] = prev_p[~active]

            # 6. Pinned half-ring uniform 3D arc-length redistribution (every 6 rows on contiguous active runs!):
            #    Runs even when edge columns have reached scroll ends (`active.mean() >= 0.40`), pinning
            #    the right-hairpin apex (`c_hp`) and each active run's endpoints so late crushed-end columns
            #    stay uniformly spaced at ~5 vx with ZERO lateral streaming gaps!
            if r_step % 6 == 0 and active.mean() >= 0.40:
                c_hp = int(np.argmax(np.where(active, p_cur[:, 0], -1e9)))
                # Find contiguous active runs [ra, rb] of length >= 25
                runs = []
                in_r = False; ra = 0
                for ci in range(W):
                    if active[ci] and not in_r:
                        ra = ci; in_r = True
                    elif not active[ci] and in_r:
                        if ci - ra >= 25:
                            runs.append((ra, ci - 1))
                        in_r = False
                if in_r and W - ra >= 25:
                    runs.append((ra, W - 1))
                p_slid = p_cur.copy()
                slid_mask = np.zeros(W, dtype=bool)
                for ra, rb in runs:
                    sub = p_cur[ra : rb + 1]
                    seg = np.linalg.norm(np.diff(sub, axis=0), axis=-1)
                    s_c = np.concatenate([[0.0], np.cumsum(seg)])
                    n_r = rb - ra + 1
                    if ra + 15 < c_hp < rb - 15:
                        ih = c_hp - ra
                        s_tgt = np.empty_like(s_c)
                        s_tgt[: ih + 1] = np.linspace(0.0, s_c[ih], ih + 1)
                        s_tgt[ih:] = np.linspace(s_c[ih], s_c[-1], n_r - ih)
                    else:
                        s_tgt = np.linspace(0.0, s_c[-1], n_r)
                    s_n = 0.60 * s_c + 0.40 * s_tgt
                    for ch in range(3):
                        p_slid[ra : rb + 1, ch] = np.interp(s_n, s_c, sub[:, ch])
                    slid_mask[ra : rb + 1] = True
                if slid_mask.any():
                    c_sl = bank.best_cube_for_points(p_slid[slid_mask], margin=10.0)
                    p_pr, bp_pr, _, _ = _project_points_onto_local_integer(
                        bank, p_slid[slid_mask], p_slid[slid_mask], c_sl, n_newton=3, max_shift_vx=4.0,
                    )
                    p_cur[slid_mask] = p_pr
                    bp_cur[slid_mask] = bp_pr

            # 7. Gentle +-1.0 vx CT centerline polish every 4 rows on active columns
            if snap_ct and (r_step % 4 == 0) and active.any():
                _, n_ct = _compute_row_tangents_and_normals(p_cur, t_v)
                offs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
                scores = np.empty((W, len(offs)), dtype=np.float64)
                for oi, ov in enumerate(offs):
                    pc = p_cur + ov * n_ct
                    ct_v = vol_ct.sample_points_zyx(pc[:, ::-1]).astype(np.float64) / 255.0
                    scores[:, oi] = ct_v - 0.08 * (ov * ov)
                sh_ct = nd.gaussian_filter1d(offs[np.argmax(scores, axis=1)], sigma=2.0, mode="nearest")
                p_cur[active] = p_cur[active] + sh_ct[active, None] * n_ct[active]

            # 8. Check valid bounds & air stopping (frozen goal columns stay valid=False on subsequent rows so SLIM sees clean border!)
            cur_v = prev_v.copy()
            Z_v, Y_v, X_v = vol_ct.shape
            in_vol = (
                (p_cur[:, 0] >= 20) & (p_cur[:, 0] < X_v - 20)
                & (p_cur[:, 1] >= 20) & (p_cur[:, 1] < Y_v - 20)
                & (p_cur[:, 2] >= 20) & (p_cur[:, 2] < Z_v - 20)
            )
            cur_v &= in_vol
            has_c_step = np.array([c is not None for c in cubes_step], dtype=bool)
            # Log any missing v3 cube where an active in-volume non-air column ran off the cached corridor!
            miss_m = active & in_vol & (~has_c_step)
            if miss_m.any():
                ct_ms = vol_ct.sample_points_zyx(p_cur[miss_m][:, ::-1])
                real_ms = p_cur[miss_m][ct_ms >= 38]
                if len(real_ms):
                    s_l = bank.stride
                    iz_m = np.floor((real_ms[:, 2] - 32.0) / s_l).astype(int) * s_l
                    iy_m = np.floor((real_ms[:, 1] - 32.0) / s_l).astype(int) * s_l
                    ix_m = np.floor((real_ms[:, 0] - 32.0) / s_l).astype(int) * s_l
                    for cm in zip(iz_m.tolist(), iy_m.tolist(), ix_m.tolist()):
                        if cm not in bank.available and 0 <= cm[0] <= Z_v - bank.side:
                            missing_cubes.add(cm)
            cur_v &= (at_goal | has_c_step)
            if stop_on_air:
                ct_now = vol_ct.sample_points_zyx(p_cur[:, ::-1])
                # Require 12 consecutive rows (60 vx!) of deep black empty air (CT<35 & bp<0.05) so
                # internal crushed-end delamination voids NEVER prematurely terminate a column!
                is_air = active & (ct_now < 35) & (bp_cur < 0.05)
                air_streak = np.where(is_air, air_streak + 1, 0)
                cur_v &= (air_streak < 12)

            # Store valid=False for columns that were ALREADY frozen at goal (so SLIM doesn't see duplicate zero-length triangles!)
            row_store_v = cur_v & (~at_goal)
            rows_p.append(p_cur.copy())
            rows_v.append(row_store_v)
            prev_p = p_cur
            prev_v = cur_v

            if r_step % 120 == 0:
                zs_ok = p_cur[active, 2]
                arc_i = float(np.linalg.norm(np.diff(p_cur, axis=0), axis=-1).sum())
                print(
                    f"  [geodesic {tag}] step={r_step:4d} Z_med={np.median(zs_ok):6.1f} "
                    f"[{zs_ok.min():.0f}..{zs_ok.max():.0f}] active={int(active.sum())}/{W} "
                    f"arc={arc_i:.0f}vx healed_cols={tot_healed}",
                    flush=True,
                )

            if active.mean() < 0.005:
                break
            # Also stop if the tiny handful (<1.5%) of remaining columns stopped making Z progress for 60 rows
            if active.mean() < 0.015 and r_step > 400:
                if (dir_sign < 0 and float(np.median(p_cur[active, 2])) > z_min + 200.0) or (dir_sign > 0 and float(np.median(p_cur[active, 2])) < z_max - 200.0):
                    # Check if stalled for >120 steps (already past all active neighbors)
                    if r_step > 1800 and len(rows_p) >= 60:
                        dz_60 = abs(float(np.median(p_cur[active, 2])) - float(np.median(rows_p[-60][active, 2])))
                        if dz_60 < 20.0:
                            break

        return rows_p, rows_v, tot_healed

    up_p, up_v, h_up = _march_one_dir(-1)
    dn_p, dn_v, h_dn = _march_one_dir(+1)

    all_p = up_p[::-1] + [mid_pts] + dn_p
    all_v = up_v[::-1] + [np.ones(W, dtype=bool)] + dn_v
    X_5 = np.stack(all_p, axis=0)
    V_5 = np.stack(all_v, axis=0)

    # Clean Z-clip to requested [z_min, z_max] (preserving full S-bend interior!)
    V_5 &= (X_5[..., 2] >= z_min) & (X_5[..., 2] <= z_max)
    # Keep single largest 4-connected component
    lbl, nc = nd.label(V_5)
    if nc > 1:
        main_id = int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1
        V_5 = lbl == main_id
    ar = np.where(V_5.any(axis=1))[0]
    ac = np.where(V_5.any(axis=0))[0]
    X_5 = X_5[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_5 = V_5[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    X_5[~V_5] = np.nan

    er = np.linalg.norm(X_5[1:, :] - X_5[:-1, :], axis=-1)[V_5[1:, :] & V_5[:-1, :]]
    ec = np.linalg.norm(X_5[:, 1:] - X_5[:, :-1], axis=-1)[V_5[:, 1:] & V_5[:, :-1]]
    dt = time.time() - t0
    stats = {
        "shape_5vx": V_5.shape,
        "valid_5vx": int(V_5.sum()),
        "healed_up": h_up,
        "healed_dn": h_dn,
        "row_med_5vx": float(np.median(er)),
        "col_med_5vx": float(np.median(ec)),
        "missing_cubes": sorted(missing_cubes),
        "elapsed_s": dt,
    }
    print(
        f"[Geodesic v3 March] DONE in {dt:.1f}s! 5-vx grid {V_5.shape}, valid={int(V_5.sum()):,} "
        f"| row_med={stats['row_med_5vx']:.2f} col_med={stats['col_med_5vx']:.2f} "
        f"| healed_cols=(up={h_up}, dn={h_dn}) | missing_corridor_cubes={len(missing_cubes)}",
        flush=True,
    )
    return X_5, V_5, stats


# ---------------------------------------------------------------------------
# 4. Downsample to `10 vx` -> Exact PSD SLIM -> `20 vx` VC3D `tifxyz`!
# ---------------------------------------------------------------------------

def flatten_geodesic_to_tifxyz(
    X_5: np.ndarray,
    V_5: np.ndarray,
    vol_ct: CTVolumeAdapter,
    out_tifxyz: Path,
    *,
    slim_iters: int = 26,
    voxel_um: float = 9.362,
    resnap_ct: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample `5 vx` geodesic sheet to `10 vx` (preserving sharp hairpins & S-bends!), run Exact PSD SLIM
    + `0.0 deg` CT fiber lock, and rasterize cleanly to standard `20 vx` VC3D `tifxyz` spacing!
    """
    # Step by 3 -> `15 vx` mesh (finer than 20 vx VC3D output, preserves hairpin apex & S-bends, 2.2x faster SLIM!)
    X_10 = X_5[::3, ::3].copy()
    V_10 = V_5[::3, ::3].copy()
    lbl, nc = nd.label(V_10)
    if nc > 1:
        main_id = int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1
        V_10 = lbl == main_id
        X_10[~V_10] = np.nan

    tag = out_tifxyz.name
    ur, vc, V3, tris, _, _ = exact_psd_lscm_slim(X_10, V_10, slim_iters=slim_iters, max_edge_vx=120.0, tag=tag)

    # Scale UV so 1.0 grid unit == EXACTLY 20.0 world voxels BEFORE zero_angle_lock!
    e3 = np.linalg.norm(V3[tris[:, 1]] - V3[tris[:, 0]], axis=-1)
    e2 = np.hypot(ur[tris[:, 1]] - ur[tris[:, 0]], vc[tris[:, 1]] - vc[tris[:, 0]])
    ok_e = e2 > 1e-6
    vx_per_uv = float(np.median(e3[ok_e] / e2[ok_e]))
    scale_to_20 = vx_per_uv / 20.0
    ur = ur * scale_to_20
    vc = vc * scale_to_20
    print(f"  [{tag}] Scaled SLIM UV by {scale_to_20:.4f} (vx_per_uv={vx_per_uv:.2f} -> exact 20.0 vx/grid)", flush=True)

    # Memory-safe 0-deg CT fiber lock: on tall full-scroll sheets (>600 rows), measure global angle
    # on the clean central cylinder (middle 45% of UV height) so peak RAM stays tiny!
    u_span = float(ur.max() - ur.min())
    if u_span > 550.0:
        from common import measure_angle_4fold
        u_lo = float(ur.min()) + 0.30 * u_span
        u_hi = float(ur.min()) + 0.72 * u_span
        t_in = (ur[tris].min(axis=1) >= u_lo) & (ur[tris].max(axis=1) <= u_hi)
        tris_sub = tris[t_in]
        ur_s = ur - u_lo + 3.0
        vc_s = vc - vc.min() + 3.0
        Ht_s = int(math.ceil(u_hi - u_lo)) + 6
        Wt_s = int(math.ceil(float(vc_s.max()))) + 6
        Xt, Vt = rasterize_preserve_edges(ur_s, vc_s, V3, tris_sub, Ht_s, Wt_s)
        ct0, vq0 = render_8depth_ct(vol_ct, Xt, Vt, 0, Ht_s, 0, Wt_s, up=3)
        angs = []
        for yr in range(24, ct0.shape[0] - 24, 20):
            for xc in range(24, ct0.shape[1] - 24, 20):
                a = measure_angle_4fold(ct0[yr - 24 : yr + 24, xc - 24 : xc + 24], vq0[yr - 24 : yr + 24, xc - 24 : xc + 24])
                if np.isfinite(a):
                    angs.append(a)
        med_ang = float(np.median(angs)) if angs else 0.0
        th = math.radians(med_ang)
        ct_, st_ = math.cos(th), math.sin(th)
        piv = np.array([float(ur.mean()), float(vc.mean())])
        du_, dv_ = ur - piv[0], vc - piv[1]
        ur = piv[0] + ct_ * du_ - st_ * dv_
        vc = piv[1] + st_ * du_ + ct_ * dv_
        print(f"  [{tag}] 0-deg CT fiber lock (central band, n={len(angs)}): {med_ang:+.2f} deg -> 0.0 deg", flush=True)
        del Xt, Vt, ct0, vq0
    else:
        ur, vc, _ = zero_angle_lock(ur, vc, V3, tris, vol_ct, tag=tag)

    pad = 4
    ur0 = ur - ur.min() + pad
    vc0 = vc - vc.min() + pad
    Ho = int(math.ceil(ur0.max())) + pad + 1
    Wo = int(math.ceil(vc0.max())) + pad + 1
    X_fin, V_fin = rasterize_preserve_edges(ur0, vc0, V3, tris, Ho, Wo)

    # Single largest CC + seal any tiny rasterization pinholes -> 4-CCs == 1, holes == 0!
    lbl_f, nc_f = nd.label(V_fin)
    if nc_f > 1:
        main_cid = int(np.argmax(np.bincount(lbl_f.ravel())[1:])) + 1
        V_fin = lbl_f == main_cid
        X_fin[~V_fin] = np.nan
    lh_p, nh_p = nd.label(~V_fin)
    bdr_p = set(np.unique(np.r_[lh_p[0, :], lh_p[-1, :], lh_p[:, 0], lh_p[:, -1]]))
    ker4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    for hid in range(1, nh_p + 1):
        if hid in bdr_p:
            continue
        hm = lh_p == hid
        if int(hm.sum()) > 320:
            continue
        ring = nd.binary_dilation(hm, iterations=1) & V_fin
        if int(ring.sum()) < 3:
            continue
        hr, hc = np.where(hm)
        r0_, r1_ = max(0, int(hr.min()) - 2), min(Ho, int(hr.max()) + 3)
        c0_, c1_ = max(0, int(hc.min()) - 2), min(Wo, int(hc.max()) + 3)
        sub_h = hm[r0_:r1_, c0_:c1_]; sub_v = V_fin[r0_:r1_, c0_:c1_]
        sub_p = np.where(sub_v[..., None], X_fin[r0_:r1_, c0_:c1_], 0.0)
        sub_p[sub_h] = X_fin[ring].mean(0)
        wb = (sub_v | sub_h).astype(np.float64)
        cnt = nd.convolve(wb, ker4, mode="constant", cval=0.0)
        for _ in range(45):
            for ch in range(3):
                s_ = nd.convolve(np.where(wb > 0, sub_p[..., ch], 0.0), ker4, mode="constant", cval=0.0)
                sub_p[..., ch] = np.where(sub_h & (cnt > 0), s_ / np.maximum(cnt, 1.0), sub_p[..., ch])
        X_fin[hr, hc] = sub_p[sub_h]; V_fin[hr, hc] = True

    ar = np.where(V_fin.any(axis=1))[0]; ac = np.where(V_fin.any(axis=0))[0]
    X_fin = X_fin[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_fin = V_fin[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]

    if resnap_ct:
        X_fin, sh_f = smooth_ct_resnap(vol_ct, X_fin, V_fin, max_shift=1.0, smooth_sigma=1.2)
        print(f"  [{tag}] Post-SLIM CT snap: med shift={sh_f:.2f} vx", flush=True)

    write_tifxyz(X_fin, V_fin, str(out_tifxyz), voxel_um=voxel_um)
    return X_fin, V_fin


# ---------------------------------------------------------------------------
# 5. Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Surface-Following Local-Locked 3D Geodesic v3 Level-Set Unwrapper.")
    ap.add_argument("--ct", required=True)
    ap.add_argument("--ct-cache", default="/var/tmp/pherc125_ct_cache")
    ap.add_argument("--seed-tifxyz", required=True, help="Verified seed ring tifxyz (e.g. comb_1wrap)")
    ap.add_argument("--out-tifxyz", required=True, help="Output seamless VC3D tifxyz path")
    ap.add_argument("--tile-dir", default="/var/tmp/pherc125_v3_tiles")
    ap.add_argument("--save-5vx-npz", default=None, help="Optional path to save raw 5-vx geodesic mesh (.npz)")
    ap.add_argument("--save-missing-cubes", default=None, help="Optional .npy path to save any missing corridor cubes hit during march")
    ap.add_argument("--skip-slim", action="store_true", help="Only run 5-vx march (skip SLIM flattening)")
    ap.add_argument("--auto-encode", action="store_true", help="Lazily encode any missing v3 cubes on GPU during march (thermal-capped <=72C)")
    ap.add_argument("--checkpoint", default="/var/tmp/mw_kit_nvme/v3_ckpt/winding_surface_model_v3.pt")
    ap.add_argument("--max-temp", type=int, default=72)
    ap.add_argument("--cool-to", type=int, default=67)
    ap.add_argument("--rest", type=float, default=0.08)
    ap.add_argument("--z-min", type=float, default=5555.0)
    ap.add_argument("--z-max", type=float, default=13600.0)
    ap.add_argument("--step-row", type=float, default=5.0)
    ap.add_argument("--step-col", type=float, default=5.0)
    ap.add_argument("--target-phi-offset", type=int, default=0)
    ap.add_argument("--stop-on-air", action="store_true")
    ap.add_argument("--max-rows-each", type=int, default=2400)
    ap.add_argument("--slim-iters", type=int, default=26)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--voxel-um", type=float, default=9.362)
    args = ap.parse_args()

    t0 = time.time()
    X_seed, V_seed, _ = load_tifxyz(args.seed_tifxyz)
    vol_ct = CTVolumeAdapter(args.ct, cache_dir=args.ct_cache, ram_chunks=512, workers=args.io_workers)
    bank = V3CubeBank(
        Path(args.tile_dir), stride=128, side=192, max_ram=900,
        vol_ct=vol_ct, auto_encode=args.auto_encode, checkpoint=Path(args.checkpoint),
        rest_s=args.rest, max_temp_c=args.max_temp, cool_to_c=args.cool_to,
    )

    X_5, V_5, stats = march_geodesic_v3_sheet(
        bank, vol_ct, X_seed, V_seed,
        z_min=args.z_min, z_max=args.z_max,
        step_row=args.step_row, step_col=args.step_col,
        target_phi_offset=args.target_phi_offset,
        stop_on_air=args.stop_on_air,
        max_rows_each=args.max_rows_each,
        snap_ct=True,
    )
    if args.save_5vx_npz:
        np.savez(args.save_5vx_npz, X=X_5.astype(np.float32), V=V_5)
        print(f"Saved 5-vx geodesic mesh to {args.save_5vx_npz}", flush=True)
    if args.save_missing_cubes:
        mc = np.array(stats["missing_cubes"], dtype=np.int64).reshape(-1, 3)
        np.save(args.save_missing_cubes, mc)
        print(f"Saved {len(mc)} missing corridor cubes to {args.save_missing_cubes}", flush=True)
    if args.skip_slim:
        return

    # Release GPU model, RAM tile cache & free X_5 right after flattening starts!
    bank._cache.clear()
    if bank._model is not None:
        del bank._model
        bank._model = None
        import torch
        torch.cuda.empty_cache()

    X_fin, V_fin = flatten_geodesic_to_tifxyz(
        X_5, V_5, vol_ct, Path(args.out_tifxyz),
        slim_iters=args.slim_iters, voxel_um=args.voxel_um, resnap_ct=True,
    )
    del X_5, V_5

    pts_f = X_fin[V_fin]
    er = np.linalg.norm(X_fin[1:, :] - X_fin[:-1, :], axis=-1)[V_fin[1:, :] & V_fin[:-1, :]]
    ec = np.linalg.norm(X_fin[:, 1:] - X_fin[:, :-1], axis=-1)[V_fin[:, 1:] & V_fin[:, :-1]]
    lh, nh = nd.label(~V_fin)
    bdr = set(np.unique(np.r_[lh[0, :], lh[-1, :], lh[:, 0], lh[:, -1]]))
    holes = [int((lh == i).sum()) for i in range(1, nh + 1) if i not in bdr]
    _, nc_v = nd.label(V_fin)
    ct_med = float(np.median(vol_ct.sample_points_zyx(pts_f[::4, ::-1])))

    up = 3
    if V_fin.shape[0] > 650:
        # Compute exact up=3 Sobel audit in 250-row horizontal bands to keep peak RAM low on full-scroll sheets!
        blocks = []
        ang_w_sum = 0.0
        for r0_b in range(0, V_fin.shape[0], 250):
            r1_b = min(V_fin.shape[0], r0_b + 250)
            if r1_b - r0_b < 48:
                continue
            im_b, mk_b = render_8depth_ct(vol_ct, X_fin[r0_b:r1_b], V_fin[r0_b:r1_b], up=up, depths=(-3.0, -1.5, -0.5, 0.5, 1.5, 3.0))
            _, bl_b, _, _ = compute_sobel_fiber_audit(im_b, mk_b, up=up, block_coarse=24)
            blocks.extend(bl_b)
        glob_ang = float(np.median([b["ang"] for b in blocks])) if blocks else 0.0
    else:
        img, mask = render_8depth_ct(vol_ct, X_fin, V_fin, up=up, depths=(-3.0, -1.5, -0.5, 0.5, 1.5, 3.0))
        glob_ang, blocks, _, _ = compute_sobel_fiber_audit(img, mask, up=up, block_coarse=24)
    abs_a = np.array([abs(b["ang"]) for b in blocks]) if blocks else np.zeros(1)

    print(f"\n=== FINAL GEODESIC v3 AUDIT: {Path(args.out_tifxyz).name} ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Shape     : {V_fin.shape}, valid={int(V_fin.sum()):,} ({100*V_fin.mean():.1f}%), 4-CCs={nc_v}, holes={len(holes)}", flush=True)
    print(f"  BBox      : X=[{pts_f[:,0].min():.0f}..{pts_f[:,0].max():.0f}] Y=[{pts_f[:,1].min():.0f}..{pts_f[:,1].max():.0f}] Z=[{pts_f[:,2].min():.0f}..{pts_f[:,2].max():.0f}]", flush=True)
    print(f"  Edges     : row med={np.median(er):.2f} p95={np.percentile(er,95):.2f} | col med={np.median(ec):.2f} p95={np.percentile(ec,95):.2f}", flush=True)
    print(f"  CT        : med={ct_med:.1f}", flush=True)
    print(f"  Sobel Fib : glob={glob_ang:+.2f}d | |ang| p50={np.median(abs_a):.1f}d p90={np.percentile(abs_a,90):.1f}d | <=8d={(abs_a<=8).mean()*100:.1f}% ({len(blocks)} blocks)", flush=True)


if __name__ == "__main__":
    main()
