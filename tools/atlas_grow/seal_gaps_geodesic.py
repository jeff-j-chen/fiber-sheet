"""Guided Geodesic S-Curve, Hockey-Stick & Jaw Gap Sealer + Parallel-Wrap Graft Tool.

Consolidates three surgical repair modes for hard bent/S-curve/switched regions on VC3D `tifxyz` sheets
while keeping 100% of untouched vertices bit-for-bit frozen:

  1. `--mode atlas-scurve`:
     Uses a lazy disk-cached bank of native `AtlasSurfaceModel` 192^3 encoded cubes (`2-vx` fp16
     `band_p`, `normal_zyx`, `phase`) + raw 1-vx CT inside a 3D cross-sectional corridor Dijkstra with
     **sign-invariant tangent-lock `dot(step_hat, n_atlas)^2`** and 2-pass column-coupled coherence.
     Follows sharp 90°-180° S-curves and hairpins while strictly refusing to jump across wraps!

  2. `--mode geodesic-shelf`:
     Fast 2D `(s, z)` Guided Geodesic Bright-Shelf Dijkstra tracer (`trace_coherent_shelf_2d`) combining
     1-vx CT intensity, optional 4-vx global Atlas `band_p`/`phase`, and previous-column 3D corridor
     coherence — ideal for sealing hockey-stick canyons, diagonal slits, and open buckle/jaw gaps.

  3. `--mode graft`:
     Replaces a switched island inside `--row-range / --col-range` on `--in-tifxyz` with a verified
     sibling wrap section (`--graft-npz` or `--graft-tifxyz`), aligned automatically via 3D parallel-wrap
     `(r_off, c_off)` matching and un-slanted purely on-surface to `0.0 deg` CT fibers.
"""
from __future__ import annotations

import argparse
import heapq
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from common import (
    CTVolumeAdapter,
    add_common_io_args,
    load_atlas_model,
    load_tifxyz,
    measure_region_fiber_angle,
    render_preview_png,
    rotate_surface_in_plane,
    smooth_ct_resnap,
    wrap_model_thermal_governor,
    write_tifxyz,
)


# ---------------------------------------------------------------------------
# 1. Lazy Disk-Cached Bank of Native AtlasSurfaceModel 192^3 Cubes (2-vx fp16)
# ---------------------------------------------------------------------------

class AtlasCubeBank:
    """Lazy disk-cached bank of local 192^3 `AtlasSurfaceModel.encode_cube()` fields at 2-vx (`96^3` fp16)."""

    def __init__(
        self,
        vol_ct: CTVolumeAdapter,
        cache_dir: str | Path,
        *,
        model=None,
        device: str = "cuda",
        checkpoint: str | None = None,
        vesuvius_src: str | None = None,
        dinovol_src: str | None = None,
        rest_s: float = 0.35,
        max_temp_c: int = 73,
        cool_to_c: int = 69,
    ):
        self.vol_ct = vol_ct
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.device = device
        self._ckpt = checkpoint
        self._vsrc = vesuvius_src
        self._dsrc = dinovol_src
        self._rest = rest_s
        self._max_temp = max_temp_c
        self._cool_to = cool_to_c
        self.side = 192
        self.ds = 2
        self.cubes: list[dict] = []
        self.cube_keys: set[tuple[int, int, int]] = set()
        self.ctrs = np.zeros((0, 3), dtype=np.float32)

    def ensure_cubes_for_points(self, pts_xyz: np.ndarray, stride: int = 112) -> None:
        """Ensure every 3D XYZ point is inside the interior of at least one cached 192^3 Atlas cube."""
        import torch

        if len(pts_xyz) == 0:
            return
        needed = set()
        for p in pts_xyz:
            z0 = int(round((p[2] - self.side // 2) / stride)) * stride
            y0 = int(round((p[1] - self.side // 2) / stride)) * stride
            x0 = int(round((p[0] - self.side // 2) / stride)) * stride
            needed.add((z0, y0, x0))
        extra = set()
        for p in pts_xyz:
            best_d = min(
                max(abs(p[2] - (z0 + 96)), abs(p[1] - (y0 + 96)), abs(p[0] - (x0 + 96)))
                for (z0, y0, x0) in needed
            )
            if best_d > 72:
                extra.add((
                    int(round((p[2] - 96) / 64)) * 64,
                    int(round((p[1] - 96) / 64)) * 64,
                    int(round((p[0] - 96) / 64)) * 64,
                ))
        needed |= extra

        to_load = sorted(k for k in needed if k not in self.cube_keys)
        if not to_load:
            return
        print(f"  [AtlasCubeBank] Ensuring {len(to_load)} local 192^3 cubes...", flush=True)
        gpu_encoded = 0
        for (z0, y0, x0) in to_load:
            fname = self.cache_dir / f"enc2vx_z{z0}_y{y0}_x{x0}.npz"
            if fname.is_file():
                d = np.load(fname)
                bp = d["bp"].astype(np.float32)
                n_xyz = d["n_xyz"].astype(np.float32)
                ph = d["phase"].astype(np.float32)
            else:
                if self.model is None:
                    self.model = load_atlas_model(
                        checkpoint=self._ckpt,
                        device=self.device,
                        vesuvius_src=self._vsrc,
                        dinovol_src=self._dsrc,
                    )
                    wrap_model_thermal_governor(
                        self.model, rest_s=self._rest, max_temp_c=self._max_temp, cool_to_c=self._cool_to
                    )
                ct_np = self.vol_ct[z0 : z0 + self.side, y0 : y0 + self.side, x0 : x0 + self.side]
                if ct_np.shape != (self.side, self.side, self.side) or float(ct_np.std()) < 5.0:
                    continue
                dev = torch.device(self.device)
                with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
                    enc = self.model.encode_cube(torch.from_numpy(ct_np).to(dev, dtype=torch.float32)[None])
                bp_full = enc["band_p"][0, 0].float().cpu().numpy()
                n_zyx = enc["normal_zyx"][0].float().cpu().numpy()
                ph_full = enc["phase"][0, 0].float().cpu().numpy()
                bp = bp_full[::2, ::2, ::2]
                n_xyz = np.stack(
                    [n_zyx[2, ::2, ::2, ::2], n_zyx[1, ::2, ::2, ::2], n_zyx[0, ::2, ::2, ::2]], axis=-1
                )
                nl = np.linalg.norm(n_xyz, axis=-1, keepdims=True)
                n_xyz = np.where(nl > 1e-6, n_xyz / np.maximum(nl, 1e-6), 0.0)
                ph = ph_full[::2, ::2, ::2]
                np.savez_compressed(
                    fname, bp=bp.astype(np.float16), n_xyz=n_xyz.astype(np.float16), phase=ph.astype(np.float16)
                )
                gpu_encoded += 1
            self.cubes.append({
                "c0_zyx": np.array([z0, y0, x0], dtype=np.float32),
                "ctr_xyz": np.array([x0 + 96.0, y0 + 96.0, z0 + 96.0], dtype=np.float32),
                "bp": bp,
                "n_xyz": n_xyz,
                "phase": ph,
            })
            self.cube_keys.add((z0, y0, x0))
        if gpu_encoded:
            print(f"  [AtlasCubeBank] Encoded {gpu_encoded} new cubes on GPU (cached in {self.cache_dir}).", flush=True)
        if self.cubes:
            self.ctrs = np.stack([c["ctr_xyz"] for c in self.cubes], axis=0)

    def query_xyz(self, pts_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(band_p, normal_xyz, phase, cube_id)` for `(N, 3)` XYZ points."""
        N = len(pts_xyz)
        bp = np.zeros(N, dtype=np.float32)
        n_xyz = np.zeros((N, 3), dtype=np.float32)
        ph = np.full(N, np.nan, dtype=np.float32)
        cid_out = np.full(N, -1, dtype=np.int32)
        if not self.cubes or N == 0:
            return bp, n_xyz, ph, cid_out

        d_inf = np.max(np.abs(pts_xyz[:, None, :] - self.ctrs[None, :, :]), axis=-1)
        best_c = np.argmin(d_inf, axis=1)
        best_d = d_inf[np.arange(N), best_c]
        in_any = best_d <= 93.0
        for cid in np.unique(best_c[in_any]):
            m = in_any & (best_c == cid)
            cube = self.cubes[cid]
            z0, y0, x0 = cube["c0_zyx"]
            p = pts_xyz[m]
            iz = np.clip(np.round((p[:, 2] - z0) / self.ds).astype(int), 0, 95)
            iy = np.clip(np.round((p[:, 1] - y0) / self.ds).astype(int), 0, 95)
            ix = np.clip(np.round((p[:, 0] - x0) / self.ds).astype(int), 0, 95)
            bp[m] = cube["bp"][iz, iy, ix]
            n_xyz[m] = cube["n_xyz"][iz, iy, ix]
            ph[m] = cube["phase"][iz, iy, ix]
            cid_out[m] = cid
        return bp, n_xyz, ph, cid_out


# ---------------------------------------------------------------------------
# 2. Mode A: Atlas-Tangent-Locked 3D Corridor S-Curve Dijkstra
# ---------------------------------------------------------------------------

def find_vertical_gap_runs(
    V: np.ndarray, r_min: int, r_max: int, c_min: int, c_max: int, *, min_gap: int = 1, max_gap: int = 26
) -> list[tuple[int, int, int]]:
    """Find all vertical empty runs `(c, r_top, r_bot)` bounded by valid endpoints inside the ROI."""
    H, W = V.shape
    runs = []
    for c in range(max(0, c_min), min(W, c_max)):
        in_run = False
        r_start = -1
        for r in range(max(1, r_min), min(H - 1, r_max)):
            if not V[r, c]:
                if not in_run:
                    in_run = True
                    r_start = r
            else:
                if in_run:
                    if V[r_start - 1, c]:
                        gap = r - r_start
                        if min_gap <= gap <= max_gap:
                            runs.append((c, r_start - 1, r))
                    in_run = False
    return runs


def trace_scurve_column(
    p_top: np.ndarray,
    p_bot: np.ndarray,
    e_col: np.ndarray,
    vol_ct: CTVolumeAdapter,
    bank: AtlasCubeBank,
    sheet_tree: cKDTree,
    sheet_rc: np.ndarray,
    c_idx: int,
    r_top: int,
    r_bot: int,
    *,
    guide_curve: np.ndarray | None = None,
    step_sw: float = 2.5,
    pad_s: float = 55.0,
    max_w: float = 105.0,
    u_vals: tuple[float, ...] = (-12.0, -6.0, 0.0, 6.0, 12.0),
) -> np.ndarray | None:
    """Atlas-tangent-locked 3D corridor Dijkstra from `p_top` to `p_bot` (handles 90°-180° S-curves)."""
    chord = p_bot - p_top
    d_chord = float(np.linalg.norm(chord))
    if d_chord < 4.0:
        return None

    eu = e_col / (np.linalg.norm(e_col) + 1e-9)
    es = chord - np.dot(chord, eu) * eu
    if np.linalg.norm(es) < 1e-3:
        es = chord
    es = es / (np.linalg.norm(es) + 1e-9)
    ew = np.cross(eu, es)
    ew = ew / (np.linalg.norm(ew) + 1e-9)
    eu = np.cross(es, ew)
    eu = eu / (np.linalg.norm(eu) + 1e-9)

    s_len = float(np.dot(chord, es))
    u_end = float(np.dot(chord, eu))
    if max(12.0, abs(u_end) + 12.0) > 18.0:
        u_vals = tuple(np.linspace(-min(abs(u_end) + 12.0, 30.0), min(abs(u_end) + 12.0, 30.0), 7))

    s_vals = np.arange(-pad_s, s_len + pad_s + 0.5 * step_sw, step_sw, dtype=np.float32)
    w_vals = np.arange(-max_w, max_w + 0.5 * step_sw, step_sw, dtype=np.float32)
    u_arr = np.asarray(u_vals, dtype=np.float32)
    Ns, Nw, Nu = len(s_vals), len(w_vals), len(u_arr)

    S_, W_, U_ = np.meshgrid(s_vals, w_vals, u_arr, indexing="ij")
    P3 = (
        p_top[None, None, None, :]
        + S_[..., None] * es[None, None, None, :]
        + W_[..., None] * ew[None, None, None, :]
        + U_[..., None] * eu[None, None, None, :]
    )
    P_flat = P3.reshape(-1, 3)
    N_tot = len(P_flat)

    ct_f = vol_ct.sample_points_zyx(P_flat[:, ::-1]).astype(np.float32)
    bp_f, n_f, ph_f, cid_f = bank.query_xyz(P_flat)

    ct_pen = np.maximum(0.0, (128.0 - ct_f) / 52.0) ** 2 + np.where(ct_f < 68.0, 5.5, 0.0)
    bp_pen = ((1.0 - np.clip(bp_f, 0.0, 1.0)) ** 2) * 3.8
    u_lin = np.clip(S_ / max(s_len, 1.0), 0.0, 1.0) * u_end
    u_pen = 0.0025 * ((U_ - u_lin).reshape(-1) ** 2)

    guide_pen = np.zeros(N_tot, dtype=np.float32)
    if guide_curve is not None and len(guide_curve) >= 3:
        dg, _ = cKDTree(guide_curve).query(P_flat, k=1)
        guide_pen = 0.025 * np.minimum(dg, 35.0)

    d_sh, idx_sh = sheet_tree.query(P_flat, k=1)
    near_sh = d_sh < 8.5
    coll_pen = np.zeros(N_tot, dtype=np.float32)
    if near_sh.any():
        rc_hit = sheet_rc[idx_sh[near_sh]]
        near_end = (
            (np.abs(rc_hit[:, 1] - c_idx) <= 3)
            & ((np.abs(rc_hit[:, 0] - r_top) <= 3) | (np.abs(rc_hit[:, 0] - r_bot) <= 3))
        )
        coll_pen[np.where(near_sh)[0][~near_end]] = 45.0

    node_cost = (0.20 + 1.5 * ct_pen + bp_pen + u_pen + guide_pen + coll_pen).astype(np.float32)

    is0 = int(np.argmin(np.abs(s_vals)))
    iw0 = int(np.argmin(np.abs(w_vals)))
    iu0 = int(np.argmin(np.abs(u_arr)))
    is1 = int(np.argmin(np.abs(s_vals - s_len)))
    iw1 = int(np.argmin(np.abs(w_vals)))
    iu1 = int(np.argmin(np.abs(u_arr - u_end)))
    start_id = (is0 * Nw + iw0) * Nu + iu0
    end_id = (is1 * Nw + iw1) * Nu + iu1
    node_cost[start_id] = 0.1
    node_cost[end_id] = 0.1

    n3 = n_f.reshape(Ns, Nw, Nu, 3)
    nc3 = node_cost.reshape(Ns, Nw, Nu)
    ph3 = ph_f.reshape(Ns, Nw, Nu)
    cid3 = cid_f.reshape(Ns, Nw, Nu)
    ids = np.arange(N_tot, dtype=np.int32).reshape(Ns, Nw, Nu)

    du_step = float(u_arr[1] - u_arr[0]) if Nu > 1 else 6.0
    offsets = [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
        (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
    ]
    src_l, dst_l, w_l = [], [], []
    for ds, dw, du in offsets:
        ss = slice(max(0, -ds), min(Ns, Ns - ds))
        sd = slice(max(0, ds), min(Ns, Ns + ds))
        ws = slice(max(0, -dw), min(Nw, Nw - dw))
        wd = slice(max(0, dw), min(Nw, Nw + dw))
        us = slice(max(0, -du), min(Nu, Nu - du))
        ud = slice(max(0, du), min(Nu, Nu + du))

        vec = ds * step_sw * es + dw * step_sw * ew + du * du_step * eu
        L = float(np.linalg.norm(vec))
        d_hat = (vec / L).astype(np.float32)

        ns_ = n3[ss, ws, us]
        nd_ = n3[sd, wd, ud]
        dot_s = ns_[..., 0] * d_hat[0] + ns_[..., 1] * d_hat[1] + ns_[..., 2] * d_hat[2]
        dot_d = nd_[..., 0] * d_hat[0] + nd_[..., 1] * d_hat[1] + nd_[..., 2] * d_hat[2]
        ok_n = (np.linalg.norm(ns_, axis=-1) > 0.5) & (np.linalg.norm(nd_, axis=-1) > 0.5)
        tang_pen = np.where(ok_n, 11.0 * 0.5 * (dot_s * dot_s + dot_d * dot_d), 0.0)

        same_c = (cid3[ss, ws, us] >= 0) & (cid3[ss, ws, us] == cid3[sd, wd, ud])
        dph = np.where(same_c, ((ph3[sd, wd, ud] - ph3[ss, ws, us] + 0.5) % 1.0) - 0.5, 0.0)
        dph = np.nan_to_num(dph, nan=0.0)
        ph_pen = 22.0 * (dph * dph)

        ew_ = L * (0.5 * (nc3[ss, ws, us] + nc3[sd, wd, ud]) + tang_pen + ph_pen)
        src_l.append(ids[ss, ws, us].ravel())
        dst_l.append(ids[sd, wd, ud].ravel())
        w_l.append(ew_.astype(np.float32).ravel())

    G = coo_matrix((np.concatenate(w_l), (np.concatenate(src_l), np.concatenate(dst_l))), shape=(N_tot, N_tot)).tocsr()
    _, pred = dijkstra(G, directed=True, indices=start_id, return_predecessors=True)
    if pred[end_id] < 0:
        return None
    chain = []
    cur = end_id
    while cur >= 0:
        chain.append(cur)
        if cur == start_id:
            break
        cur = int(pred[cur])
    if chain[-1] != start_id:
        return None
    pts = P_flat[chain[::-1]].astype(np.float64)
    pts[0] = p_top
    pts[-1] = p_bot
    for ch in range(3):
        sm = nd.gaussian_filter1d(pts[:, ch], sigma=1.2)
        sm[0], sm[-1] = p_top[ch], p_bot[ch]
        pts[:, ch] = sm
    return pts


# ---------------------------------------------------------------------------
# 3. Mode B: Fast 2D (s, z) Guided Geodesic Bright-Shelf Tracer (Hockey Stick / Jaw)
# ---------------------------------------------------------------------------

def trace_coherent_shelf_2d(
    p_up: np.ndarray,
    p_lo: np.ndarray,
    n_pts: int,
    vol_ct: CTVolumeAdapter,
    *,
    bank: AtlasCubeBank | None = None,
    prev_col_pts: np.ndarray | None = None,
    step_vx: float = 3.0,
) -> np.ndarray:
    """Fast 2D `(s, z)` Dijkstra bright-shelf tracer with optional Atlas lock & cross-column corridor."""
    d_xy = p_lo[:2] - p_up[:2]
    L_xy = float(np.linalg.norm(d_xy))
    h_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64) if L_xy < 8.0 else np.array([d_xy[0] / L_xy, d_xy[1] / L_xy, 0.0])
    L_xy = 0.0 if L_xy < 8.0 else L_xy

    s_min, s_max = -45.0, L_xy + 45.0
    z_min = min(p_up[2], p_lo[2]) - 48.0
    z_max = max(p_up[2], p_lo[2]) + 110.0
    ss = np.arange(s_min, s_max + 0.1, step_vx)
    zz = np.arange(z_min, z_max + 0.1, step_vx)
    Nz, Ns = len(zz), len(ss)
    Zg, Sg = np.meshgrid(zz, ss, indexing="ij")
    P3 = np.empty((Nz, Ns, 3), dtype=np.float64)
    P3[..., 0] = p_up[0] + Sg * h_hat[0]
    P3[..., 1] = p_up[1] + Sg * h_hat[1]
    P3[..., 2] = Zg

    flat_p = P3.reshape(-1, 3)
    ct_raw = vol_ct.sample_points_zyx(flat_p[:, ::-1]).astype(np.float32).reshape(Nz, Ns)
    ct_sm = nd.gaussian_filter(ct_raw, sigma=0.8)
    ct_norm = np.clip((ct_sm - 55.0) / 115.0, 0.0, 1.0)

    if bank is not None and bank.cubes:
        bp, _, ph, cid = bank.query_xyz(flat_p)
        bp = np.nan_to_num(bp, nan=0.0).reshape(Nz, Ns)
        ph = ph.reshape(Nz, Ns)
        cid = cid.reshape(Nz, Ns)
        lamina = 0.42 * ct_norm + 0.58 * np.clip(bp, 0.0, 1.0)
    else:
        ph = np.full((Nz, Ns), np.nan, dtype=np.float32)
        cid = np.full((Nz, Ns), -1, dtype=np.int32)
        lamina = ct_norm

    node_cost = 0.08 + 20.0 * ((1.0 - lamina) ** 3)
    node_cost = np.where(ct_sm < 65.0, node_cost + 45.0, node_cost)
    if prev_col_pts is not None and len(prev_col_pts) >= 2:
        d_prev = cKDTree(prev_col_pts).query(flat_p, k=1)[0].reshape(Nz, Ns)
        excess = np.maximum(d_prev - 24.0, 0.0)
        node_cost += 0.12 * (excess * excess)

    su = int(np.clip(round((0.0 - s_min) / step_vx), 0, Ns - 1))
    zu = int(np.clip(round((p_up[2] - z_min) / step_vx), 0, Nz - 1))
    sl = int(np.clip(round((L_xy - s_min) / step_vx), 0, Ns - 1))
    zl = int(np.clip(round((p_lo[2] - z_min) / step_vx), 0, Nz - 1))

    dist = np.full((Nz, Ns), 1e18, dtype=np.float64)
    prev_z = np.full((Nz, Ns), -1, dtype=np.int32)
    prev_s = np.full((Nz, Ns), -1, dtype=np.int32)
    dist[zu, su] = 0.0
    pq = [(0.0, zu, su)]
    nbrs = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]
    while pq:
        d_cur, zc, sc_ = heapq.heappop(pq)
        if d_cur > dist[zc, sc_]:
            continue
        if zc == zl and sc_ == sl:
            break
        ph_c, cid_c, c_c = ph[zc, sc_], cid[zc, sc_], node_cost[zc, sc_]
        for dz, ds, w_len in nbrs:
            zn, sn = zc + dz, sc_ + ds
            if 0 <= zn < Nz and 0 <= sn < Ns:
                if cid_c >= 0 and cid_c == cid[zn, sn] and np.isfinite(ph_c) and np.isfinite(ph[zn, sn]):
                    dph = ((ph[zn, sn] - ph_c + 0.5) % 1.0) - 0.5
                    ph_pen = 55.0 * (dph * dph)
                else:
                    ph_pen = 0.0
                nd_ = d_cur + w_len * (0.5 * (c_c + node_cost[zn, sn]) + ph_pen)
                if nd_ < dist[zn, sn]:
                    dist[zn, sn] = nd_
                    prev_z[zn, sn] = zc
                    prev_s[zn, sn] = sc_
                    heapq.heappush(pq, (nd_, zn, sn))

    path = []
    cz, cs = zl, sl
    while cz >= 0 and cs >= 0:
        path.append(P3[cz, cs])
        if cz == zu and cs == su:
            break
        cz, cs = int(prev_z[cz, cs]), int(prev_s[cz, cs])
    path_arr = np.asarray(path[::-1], dtype=np.float64)
    if len(path_arr) < 3:
        ts = np.linspace(0.0, 1.0, n_pts + 2)[1:-1]
        return p_up[None, :] * (1.0 - ts[:, None]) + p_lo[None, :] * ts[:, None]
    path_arr[0], path_arr[-1] = p_up, p_lo
    for ch in range(3):
        sm = nd.gaussian_filter1d(path_arr[:, ch], sigma=1.5)
        sm[0], sm[-1] = p_up[ch], p_lo[ch]
        path_arr[:, ch] = sm
    seg = np.linalg.norm(np.diff(path_arr, axis=0), axis=-1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    t_sample = np.linspace(0.0, arc[-1], n_pts + 2)[1:-1]
    return np.column_stack([np.interp(t_sample, arc, path_arr[:, ch]) for ch in range(3)])


def _resample_curve(pts: np.ndarray, n_internal: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    ts = np.linspace(0.0, arc[-1], n_internal + 2)[1:-1]
    return np.column_stack([np.interp(ts, arc, pts[:, ch]) for ch in range(3)])


# ---------------------------------------------------------------------------
# 4. Mode C: Parallel-Wrap 3D Graft (replace switched island with clean sibling wrap)
# ---------------------------------------------------------------------------

def run_graft_mode(args, vol_ct: CTVolumeAdapter) -> None:
    X_in, V_in, _ = load_tifxyz(args.in_tifxyz)
    H, W = V_in.shape
    r0, r1 = args.row_range if args.row_range else (0, H)
    c0, c1 = args.col_range if args.col_range else (0, W)

    sub = np.zeros_like(V_in)
    sub[r0:r1, c0:c1] = V_in[r0:r1, c0:c1]
    lbl, nc = nd.label(sub)
    if nc == 0:
        raise SystemExit("ERROR: No valid vertices found in --row-range / --col-range to replace.")
    sz = np.bincount(lbl.ravel())[1:]
    old_mask = lbl == (int(np.argmax(sz)) + 1)
    print(f"Identified island to replace: {int(old_mask.sum()):,} verts", flush=True)

    if args.graft_npz:
        d = np.load(args.graft_npz)
        Pk, Vk = d["pts_zyx"].astype(np.float64), d["valid"].astype(bool)
        if args.graft_5vx_row_max is not None:
            Pk, Vk = Pk[: args.graft_5vx_row_max], Vk[: args.graft_5vx_row_max]
        ang, n_a = measure_region_fiber_angle(vol_ct, Pk, Vk, np.ones_like(Vk), step=14)
        print(f"Graft pre-rotation CT fiber angle: {ang:+.2f} deg (n={n_a}) -> rotating purely on-surface...", flush=True)
        Pk, Vk = rotate_surface_in_plane(Pk, Vk, ang)
        X_new = np.where(Vk[::4, ::4, None], Pk[::4, ::4, ::-1], np.nan)
        V_new = Vk[::4, ::4]
        ar = np.where(V_new.any(axis=1))[0]
        ac = np.where(V_new.any(axis=0))[0]
        X_new = X_new[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
        V_new = V_new[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    elif args.graft_tifxyz:
        X_new, V_new, _ = load_tifxyz(args.graft_tifxyz)
    else:
        raise SystemExit("ERROR: `--mode graft` requires `--graft-npz` or `--graft-tifxyz`.")

    rc_old = np.argwhere(old_mask)
    rc_new = np.argwhere(V_new)
    d_m, idx_m = cKDTree(X_in[old_mask]).query(X_new[V_new], k=1)
    good = d_m < 40.0
    if not good.any():
        raise SystemExit("ERROR: Graft surface has no vertices within 40 vx of the replaced island.")
    r_off = int(round(float(np.median(rc_old[idx_m[good], 0] - rc_new[good, 0]))))
    c_off = int(round(float(np.median(rc_old[idx_m[good], 1] - rc_new[good, 1]))))
    print(f"Parallel-wrap 3D graft offset: (r_off={r_off:+d}, c_off={c_off:+d}), med_dist={np.median(d_m[good]):.1f} vx", flush=True)

    V_base = V_in & (~old_mask)
    X_base = np.where(V_base[..., None], X_in, np.nan)
    d_dup, _ = cKDTree(X_base[V_base]).query(X_new[V_new], k=1)
    dup = d_dup < 16.0
    if dup.any():
        V_new[rc_new[dup, 0], rc_new[dup, 1]] = False
        X_new[~V_new] = np.nan

    H_nu, W_nu = V_new.shape
    pt, pl = max(0, -r_off), max(0, -c_off)
    Hg = max(H + pt, r_off + pt + H_nu)
    Wg = max(W + pl, c_off + pl + W_nu)
    X_gr = np.full((Hg, Wg, 3), np.nan, dtype=np.float64)
    V_gr = np.zeros((Hg, Wg), dtype=bool)
    G_gr = np.zeros((Hg, Wg), dtype=np.uint16)

    X_gr[pt : pt + H, pl : pl + W] = X_base
    V_gr[pt : pt + H, pl : pl + W] = V_base
    G_gr[pt : pt + H, pl : pl + W] = np.where(V_base, 1, 0)

    r_nu0, c_nu0 = r_off + pt, c_off + pl
    add = V_new & (~V_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu])
    X_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu] = np.where(
        add[..., None], X_new, X_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu]
    )
    V_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu] |= add
    G_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu] = np.where(
        add, 2, G_gr[r_nu0 : r_nu0 + H_nu, c_nu0 : c_nu0 + W_nu]
    )

    ar = np.where(V_gr.any(axis=1))[0]
    ac = np.where(V_gr.any(axis=0))[0]
    write_tifxyz(
        X_gr[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
        V_gr[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
        args.out_tifxyz,
        gen=G_gr[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
        voxel_um=args.voxel_um,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Guided Geodesic S-Curve, Hockey-Stick & Jaw Gap Sealer + Parallel-Wrap Graft Tool.")
    add_common_io_args(ap)
    ap.add_argument("--mode", choices=["atlas-scurve", "geodesic-shelf", "graft"], default="atlas-scurve")
    ap.add_argument("--in-tifxyz", required=True, help="Input VC3D tifxyz sheet (read-only)")
    ap.add_argument("--out-tifxyz", required=True, help="Output VC3D tifxyz sheet")
    ap.add_argument("--row-range", type=int, nargs=2, default=None, metavar=("R0", "R1"), help="Target ROI row range [R0, R1)")
    ap.add_argument("--col-range", type=int, nargs=2, default=None, metavar=("C0", "C1"), help="Target ROI col range [C0, C1)")
    ap.add_argument("--min-gap", type=int, default=1, help="Min vertical gap length in coarse rows (default: 1)")
    ap.add_argument("--max-gap", type=int, default=26, help="Max vertical gap length in coarse rows (default: 26)")
    ap.add_argument("--enc-cache", default="/tmp/atlas_enc_cache", help="Disk cache folder for 2-vx fp16 Atlas cubes")
    ap.add_argument("--no-atlas", action="store_true", help="Disable Atlas cube lock in geodesic-shelf mode (pure CT)")
    ap.add_argument("--graft-npz", default=None, help="5-vx sibling wrap .npz for --mode graft")
    ap.add_argument("--graft-tifxyz", default=None, help="20-vx sibling wrap tifxyz for --mode graft")
    ap.add_argument("--graft-5vx-row-max", type=int, default=None, help="Optional 5-vx row cutoff on --graft-npz")
    ap.add_argument("--preview", default=None, help="Optional preview PNG output")
    args = ap.parse_args()

    vol_ct = CTVolumeAdapter(
        args.ct,
        zarr_level=args.zarr_level,
        z_min=args.z_min,
        z_max=args.z_max,
        cache_dir=args.ct_cache,
        io_sleep_s=args.io_sleep,
    )

    if args.mode == "graft":
        run_graft_mode(args, vol_ct)
        return

    X, V, _ = load_tifxyz(args.in_tifxyz)
    H, W = V.shape
    r0, r1 = args.row_range if args.row_range else (1, H - 1)
    c0, c1 = args.col_range if args.col_range else (0, W)
    runs = find_vertical_gap_runs(V, r0, r1, c0, c1, min_gap=args.min_gap, max_gap=args.max_gap)
    print(f"[{args.mode}] Found {len(runs)} vertical gap runs in r=[{r0}..{r1}), c=[{c0}..{c1})", flush=True)
    if not runs:
        write_tifxyz(X, V, args.out_tifxyz, voxel_um=args.voxel_um)
        return

    bank = None
    if args.mode == "atlas-scurve" or not args.no_atlas:
        bank = AtlasCubeBank(
            vol_ct,
            args.enc_cache,
            device=args.device,
            checkpoint=args.checkpoint,
            vesuvius_src=args.vesuvius_src,
            dinovol_src=args.dinovol_src,
            rest_s=args.rest,
            max_temp_c=args.max_temp,
            cool_to_c=args.cool_to,
        )
        end_pts = np.vstack([[X[rt, c], X[rb, c], 0.5 * (X[rt, c] + X[rb, c])] for c, rt, rb in runs])
        bank.ensure_cubes_for_points(end_pts)

    X_out = X.copy()
    V_out = V.copy()
    G_out = np.where(V, 1, 0).astype(np.uint16)
    sheet_rc = np.argwhere(V)
    sheet_tree = cKDTree(X[V])

    # Pass 1 & Pass 2 (column-coupled coherence!)
    traced: dict[tuple[int, int, int], np.ndarray] = {}
    n_passes = 2 if args.mode == "atlas-scurve" else 1
    for p_idx in range(n_passes):
        prev_pts = None
        prev_c = -999
        for run in runs:
            c, rt, rb = run
            n_int = rb - rt - 1
            p_top, p_bot = X[rt, c], X[rb, c]
            if args.mode == "atlas-scurve":
                # Estimate local column tangent e_col
                if c + 1 < W and V[rt, c + 1]:
                    e_col = X[rt, c + 1] - p_top
                elif c - 1 >= 0 and V[rt, c - 1]:
                    e_col = p_top - X[rt, c - 1]
                else:
                    e_col = np.array([1.0, 0.0, 0.0])
                guide = None
                if p_idx == 1:
                    adj = [traced[k] for k in traced if abs(k[0] - c) == 1 and abs(k[1] - rt) <= 6]
                    if adj:
                        guide = np.vstack(adj)
                elif prev_pts is not None and c - prev_c == 1:
                    guide = prev_pts
                curve = trace_scurve_column(
                    p_top, p_bot, e_col, vol_ct, bank, sheet_tree, sheet_rc, c, rt, rb, guide_curve=guide
                )
                if curve is not None:
                    traced[run] = curve
                    prev_pts = curve
                    prev_c = c
            else:
                guide = prev_pts if (prev_pts is not None and c - prev_c == 1) else None
                pts_int = trace_coherent_shelf_2d(p_top, p_bot, n_int, vol_ct, bank=bank, prev_col_pts=guide)
                traced[run] = np.vstack([p_top, pts_int, p_bot])
                prev_pts = pts_int
                prev_c = c

    added_mask = np.zeros_like(V_out)
    for (c, rt, rb), curve in traced.items():
        n_int = rb - rt - 1
        pts_int = _resample_curve(curve, n_int)
        X_out[rt + 1 : rb, c] = pts_int
        V_out[rt + 1 : rb, c] = True
        G_out[rt + 1 : rb, c] = 2
        added_mask[rt + 1 : rb, c] = True

    if added_mask.any():
        X_out, med_sh = smooth_ct_resnap(vol_ct, X_out, V_out, mask=added_mask, max_shift=1.5, smooth_sigma=1.5)
        ct_new = vol_ct.sample_points_zyx(X_out[added_mask][:, ::-1])
        print(
            f"[{args.mode}] Sealed {len(traced)}/{len(runs)} runs (+{int(added_mask.sum()):,} verts) | "
            f"CT med={np.median(ct_new):.1f} | resnap med={med_sh:.2f} vx",
            flush=True,
        )

    write_tifxyz(X_out, V_out, args.out_tifxyz, gen=G_out, voxel_um=args.voxel_um)
    if args.preview:
        render_preview_png(vol_ct, X_out, V_out, args.preview, f"{Path(args.out_tifxyz).name} ({args.mode})")


if __name__ == "__main__":
    main()
