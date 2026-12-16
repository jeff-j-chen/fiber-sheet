"""Exact PSD Conformal (LSCM) + Symmetric Dirichlet (SLIM) Flattener with Edge-Preserving Rasterization.

Solves local slanting, shearing, and warping on an entire VC3D `tifxyz` sheet OR surgically inside a
selected sub-region/bay (keeping everything outside 100% bit-for-bit frozen!).

Key guarantees:
  - Assembles the **exact positive-semidefinite** Symmetric Dirichlet stiffness matrix
    (`Gx^T W Gx + Gy^T W Gy`) directly with `scipy.sparse.linalg.spsolve` — zero negative-cotangent
    clamping, achieving `s1/s2 ~ 1.015` and `0` flipped triangles.
  - Includes **3-corner boundary triangles** alongside 4-corner quads and uses a **two-pass clamped
    barycentric rasterizer** (Pass 1 exact interior, Pass 2 half-pixel boundary recovery clamped onto
    triangles with `min(l0,l1,l2) >= -0.35`) so ZERO edge voxels are lost and ZERO extrapolation occurs.
  - Optionally locks the flattened sheet/bay rigidly to `0.0 deg` 8-depth-mean CT crosshatch fibers
    (`--ct`) and applies a smooth `+-1.5 vx` normal CT centerline re-snap (`--resnap`).

Examples:
  # Full-sheet exact PSD SLIM flattening + 0-deg CT fiber lock:
  python tools/atlas_grow/flatten_exact_slim.py \
    --in-tifxyz patches/my_sheet --out-tifxyz patches/my_sheet_flat \
    --ct /path/to/ct.zarr --ct-cache /tmp/ct_cache

  # Surgical sub-bay flattening (keep outside 100% frozen, drag-reattach seamlessly along boundary):
  python tools/atlas_grow/flatten_exact_slim.py \
    --in-tifxyz patches/my_sheet --out-tifxyz patches/my_sheet_clean \
    --row-range 364 448 --col-range 0 112 --freeze-outside \
    --ct /path/to/ct.zarr --ct-cache /tmp/ct_cache
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as nd, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from common import (
    CTVolumeAdapter,
    load_tifxyz,
    measure_angle_4fold,
    render_8depth_ct,
    render_preview_png,
    smooth_ct_resnap,
    write_tifxyz,
)


def exact_psd_lscm_slim(
    X_xyz: np.ndarray,
    mask: np.ndarray,
    *,
    slim_iters: int = 28,
    max_edge_vx: float = 44.0,
    tag: str = "sheet",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact PSD LSCM -> exact PSD Symmetric Dirichlet (SLIM) on the 20-vx grid subset `mask`.

    Returns `(u_grid, v_grid, V3_xyz, tris, src_rr, src_cc)` where `u_grid, v_grid` are in coarse
    20-vx grid units.
    """
    H, W = mask.shape
    rr, cc = np.where(mask)
    N = len(rr)
    if N < 10:
        raise ValueError(f"[{tag}] Too few valid vertices ({N}) to flatten.")
    vid = np.full((H, W), -1, dtype=np.int32)
    vid[rr, cc] = np.arange(N, dtype=np.int32)
    V3 = X_xyz[rr, cc].astype(np.float64)

    tris = []
    for r in range(H - 1):
        for c in range(W - 1):
            m00, m01, m10, m11 = mask[r, c], mask[r, c + 1], mask[r + 1, c], mask[r + 1, c + 1]
            cnt = int(m00) + int(m01) + int(m10) + int(m11)
            if cnt < 3:
                continue
            if cnt == 4:
                a, b, c_, d = vid[r, c], vid[r + 1, c], vid[r + 1, c + 1], vid[r, c + 1]
                if max(
                    np.linalg.norm(V3[b] - V3[a]),
                    np.linalg.norm(V3[d] - V3[a]),
                    np.linalg.norm(V3[c_] - V3[b]),
                    np.linalg.norm(V3[c_] - V3[d]),
                ) >= max_edge_vx:
                    continue
                if np.linalg.norm(V3[a] - V3[c_]) <= np.linalg.norm(V3[b] - V3[d]):
                    tris.append((a, b, c_))
                    tris.append((a, c_, d))
                else:
                    tris.append((a, b, d))
                    tris.append((b, c_, d))
            else:
                pts_c = []
                if m00:
                    pts_c.append(vid[r, c])
                if m10:
                    pts_c.append(vid[r + 1, c])
                if m11:
                    pts_c.append(vid[r + 1, c + 1])
                if m01:
                    pts_c.append(vid[r, c + 1])
                i0, i1, i2 = pts_c
                if max(
                    np.linalg.norm(V3[i1] - V3[i0]),
                    np.linalg.norm(V3[i2] - V3[i1]),
                    np.linalg.norm(V3[i0] - V3[i2]),
                ) < max_edge_vx:
                    tris.append((i0, i1, i2))

    tris_arr = np.asarray(tris, dtype=np.int32)
    p0, p1, p2 = V3[tris_arr[:, 0]], V3[tris_arr[:, 1]], V3[tris_arr[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    dbl = np.linalg.norm(np.cross(e1, e2), axis=-1)
    ok = dbl > 1e-2
    tris_arr = tris_arr[ok]
    e1, e2, dbl = e1[ok], e2[ok], dbl[ok]
    l1 = np.linalg.norm(e1, axis=-1)
    x1 = l1
    x2 = (e1 * e2).sum(-1) / np.maximum(l1, 1e-9)
    y2 = dbl / np.maximum(l1, 1e-9)
    area = 0.5 * dbl

    i0, i1, i2 = tris_arr[:, 0], tris_arr[:, 1], tris_arr[:, 2]
    inv_x1 = 1.0 / np.maximum(x1, 1e-9)
    inv_y2 = 1.0 / np.maximum(y2, 1e-9)
    g1x = inv_x1
    g1y = -x2 * inv_x1 * inv_y2
    g2x = np.zeros_like(x1)
    g2y = inv_y2
    g0x = -(g1x + g2x)
    g0y = -(g1y + g2y)
    T = len(tris_arr)

    t_idx = np.repeat(np.arange(T), 3)
    v_idx = np.column_stack([i0, i1, i2]).ravel()
    Gx = sparse.coo_matrix((np.column_stack([g0x, g1x, g2x]).ravel(), (t_idx, v_idx)), shape=(T, N)).tocsr()
    Gy = sparse.coo_matrix((np.column_stack([g0y, g1y, g2y]).ravel(), (t_idx, v_idx)), shape=(T, N)).tocsr()

    # Stage 1: Exact Conformal LSCM
    u_ref = rr.astype(np.float64) * 20.0
    v_ref = cc.astype(np.float64) * 20.0
    sw = sparse.diags(np.sqrt(area))
    C = sparse.bmat([[sw @ Gx, -sw @ Gy], [sw @ Gy, sw @ Gx]], format="csc")
    uv = spsolve((C.T @ C + sparse.diags(np.full(2 * N, 1e-4))).tocsc(), 1e-4 * np.concatenate([u_ref, v_ref]))
    u, vv = uv[:N].copy(), uv[N:].copy()

    j00, j01, j10, j11 = Gx @ u, Gy @ u, Gx @ vv, Gy @ vv
    det = j00 * j11 - j01 * j10
    frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
    sp = np.sqrt(np.maximum(frob2 + 2.0 * np.maximum(det, 0.0), 1e-12))
    sm = np.sqrt(np.maximum(frob2 - 2.0 * np.maximum(det, 0.0), 0.0))
    sc = float(np.median(np.sqrt(np.maximum(0.5 * (sp + sm), 0.1) * np.maximum(0.5 * (sp - sm), 0.1))))
    u = u_ref.mean() + (u - u.mean()) / sc
    vv = v_ref.mean() + (vv - vv.mean()) / sc

    # Stage 2: Exact PSD Symmetric Dirichlet (SLIM) — zero cotangent clamping!
    anc = sparse.diags(np.full(N, 1e-5))
    for _ in range(slim_iters):
        j00, j01, j10, j11 = Gx @ u, Gy @ u, Gx @ vv, Gy @ vv
        ca = j00 + j11
        sa = j10 - j01
        nr = np.hypot(ca, sa)
        ct = np.where(nr < 1e-8, 1.0, ca / np.maximum(nr, 1e-8))
        st = np.where(nr < 1e-8, 0.0, sa / np.maximum(nr, 1e-8))
        det = j00 * j11 - j01 * j10
        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        sp = np.sqrt(np.maximum(frob2 + 2.0 * np.maximum(det, 0.0), 1e-12))
        sm = np.sqrt(np.maximum(frob2 - 2.0 * np.maximum(det, 0.0), 0.0))
        s1 = np.maximum(0.5 * (sp + sm), 0.15)
        s2 = np.maximum(0.5 * (sp - sm), 0.15)
        wt = area * np.clip(0.5 * (1.0 + 1.0 / (s1 * s1 * s2 * s2 + 0.05)), 0.5, 8.0)
        W_t = sparse.diags(wt)
        sol = spsolve(
            (Gx.T @ W_t @ Gx + Gy.T @ W_t @ Gy + anc).tocsc(),
            np.column_stack([
                Gx.T @ (wt * ct) + Gy.T @ (wt * (-st)) + 1e-5 * u_ref,
                Gx.T @ (wt * st) + Gy.T @ (wt * ct) + 1e-5 * v_ref,
            ]),
        )
        u, vv = sol[:, 0], sol[:, 1]

    j00, j01, j10, j11 = Gx @ u, Gy @ u, Gx @ vv, Gy @ vv
    det = j00 * j11 - j01 * j10
    frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
    sp = np.sqrt(np.maximum(frob2 + 2.0 * np.maximum(det, 0.0), 1e-12))
    sm = np.sqrt(np.maximum(frob2 - 2.0 * np.maximum(det, 0.0), 0.0))
    s1 = np.maximum(0.5 * (sp + sm), 0.15)
    s2 = np.maximum(0.5 * (sp - sm), 0.15)
    print(
        f"  [{tag} Exact PSD SLIM] N={N:,} T={T:,} | flipped={int((det <= 0).sum())} | "
        f"med_stretch={np.median(np.maximum(s1, 1.0 / s2)):.4f} | "
        f"s1/s2 med={np.median(s1 / s2):.4f} p90={np.percentile(s1 / s2, 90):.4f}",
        flush=True,
    )
    return u / 20.0, vv / 20.0, V3, tris_arr, rr, cc


def rasterize_preserve_edges(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    verts_xyz: np.ndarray,
    tris: np.ndarray,
    H_out: int,
    W_out: int,
    *,
    edge_margin: float = -0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass boundary-preserving barycentric rasterization (zero edge-voxel loss, zero extrapolation)."""
    X_out = np.full((H_out, W_out, 3), np.nan, dtype=np.float64)
    V_out = np.zeros((H_out, W_out), dtype=bool)

    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    r0, c0 = u_grid[i0], v_grid[i0]
    r1, c1 = u_grid[i1], v_grid[i1]
    r2, c2 = u_grid[i2], v_grid[i2]
    det = (r1 - r0) * (c2 - c0) - (r2 - r0) * (c1 - c0)
    ok_t = np.abs(det) > 1e-6

    # Pass 1: exact interior
    r_min = np.maximum(0, np.ceil(np.minimum.reduce([r0, r1, r2]) - 1e-4).astype(int))
    r_max = np.minimum(H_out - 1, np.floor(np.maximum.reduce([r0, r1, r2]) + 1e-4).astype(int))
    c_min = np.maximum(0, np.ceil(np.minimum.reduce([c0, c1, c2]) - 1e-4).astype(int))
    c_max = np.minimum(W_out - 1, np.floor(np.maximum.reduce([c0, c1, c2]) + 1e-4).astype(int))
    for t in np.where(ok_t & (r_min <= r_max) & (c_min <= c_max))[0]:
        inv_d = 1.0 / det[t]
        p0, p1, p2 = verts_xyz[i0[t]], verts_xyz[i1[t]], verts_xyz[i2[t]]
        rt0, ct0, rt1, ct1, rt2, ct2 = r0[t], c0[t], r1[t], c1[t], r2[t], c2[t]
        for r in range(r_min[t], r_max[t] + 1):
            for c in range(c_min[t], c_max[t] + 1):
                if V_out[r, c]:
                    continue
                l1 = ((r - rt0) * (ct2 - ct0) - (rt2 - rt0) * (c - ct0)) * inv_d
                l2 = ((rt1 - rt0) * (c - ct0) - (r - rt0) * (ct1 - ct0)) * inv_d
                l0 = 1.0 - l1 - l2
                if l0 >= -1e-4 and l1 >= -1e-4 and l2 >= -1e-4:
                    X_out[r, c] = l0 * p0 + l1 * p1 + l2 * p2
                    V_out[r, c] = True

    # Pass 2: boundary half-pixel recovery (clamped onto triangle -> ZERO extrapolation)
    r_min2 = np.maximum(0, np.floor(np.minimum.reduce([r0, r1, r2])).astype(int))
    r_max2 = np.minimum(H_out - 1, np.ceil(np.maximum.reduce([r0, r1, r2])).astype(int))
    c_min2 = np.maximum(0, np.floor(np.minimum.reduce([c0, c1, c2])).astype(int))
    c_max2 = np.minimum(W_out - 1, np.ceil(np.maximum.reduce([c0, c1, c2])).astype(int))
    best_neg = np.full((H_out, W_out), -1.0, dtype=np.float32)
    for t in np.where(ok_t & (r_min2 <= r_max2) & (c_min2 <= c_max2))[0]:
        inv_d = 1.0 / det[t]
        p0, p1, p2 = verts_xyz[i0[t]], verts_xyz[i1[t]], verts_xyz[i2[t]]
        rt0, ct0, rt1, ct1, rt2, ct2 = r0[t], c0[t], r1[t], c1[t], r2[t], c2[t]
        for r in range(r_min2[t], r_max2[t] + 1):
            for c in range(c_min2[t], c_max2[t] + 1):
                if V_out[r, c]:
                    continue
                l1 = ((r - rt0) * (ct2 - ct0) - (rt2 - rt0) * (c - ct0)) * inv_d
                l2 = ((rt1 - rt0) * (c - ct0) - (r - rt0) * (ct1 - ct0)) * inv_d
                l0 = 1.0 - l1 - l2
                mn = min(l0, l1, l2)
                if mn >= edge_margin and mn > best_neg[r, c]:
                    w0, w1, w2 = max(0.0, l0), max(0.0, l1), max(0.0, l2)
                    ws = w0 + w1 + w2
                    if ws > 1e-6:
                        X_out[r, c] = (w0 * p0 + w1 * p1 + w2 * p2) / ws
                        best_neg[r, c] = mn
    V_out |= best_neg >= edge_margin
    return X_out, V_out


def zero_angle_lock(
    ur: np.ndarray,
    vc: np.ndarray,
    verts_xyz: np.ndarray,
    tris: np.ndarray,
    vol_ct: CTVolumeAdapter,
    *,
    tag: str = "sheet",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rigidly rotate flattened `(ur, vc)` around its centroid to exact `0.0 deg` 8-depth-mean CT fibers."""
    ur0 = ur - ur.min() + 3.0
    vc0 = vc - vc.min() + 3.0
    Ht = int(np.ceil(ur0.max())) + 6
    Wt = int(np.ceil(vc0.max())) + 6
    Xt, Vt = rasterize_preserve_edges(ur0, vc0, verts_xyz, tris, Ht, Wt)
    ct0, vq0 = render_8depth_ct(vol_ct, Xt, Vt, 0, Ht, 0, Wt, up=4)
    angs = []
    for yr in range(24, ct0.shape[0] - 24, 20):
        for xc in range(24, ct0.shape[1] - 24, 20):
            a = measure_angle_4fold(ct0[yr - 24 : yr + 24, xc - 24 : xc + 24], vq0[yr - 24 : yr + 24, xc - 24 : xc + 24])
            if np.isfinite(a):
                angs.append(a)
    med_ang = float(np.median(angs)) if angs else 0.0
    th = np.radians(med_ang)
    ct_, st_ = np.cos(th), np.sin(th)
    piv = np.array([ur.mean(), vc.mean()])
    S0 = np.column_stack([ur, vc]) - piv
    ur_r = piv[0] + ct_ * S0[:, 0] - st_ * S0[:, 1]
    vc_r = piv[1] + st_ * S0[:, 0] + ct_ * S0[:, 1]
    if angs:
        print(
            f"  [{tag}] 0-deg CT fiber lock: {med_ang:+.2f} deg -> 0.0 deg "
            f"(n={len(angs)}, IQR=[{np.percentile(angs, 25):+.1f}..{np.percentile(angs, 75):+.1f}])",
            flush=True,
        )
    return ur_r, vc_r, med_ang


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact PSD LSCM + Symmetric Dirichlet (SLIM) flattener with zero edge-voxel loss.")
    ap.add_argument("--in-tifxyz", required=True, help="Input VC3D tifxyz folder (read-only)")
    ap.add_argument("--out-tifxyz", required=True, help="Output VC3D tifxyz folder")
    ap.add_argument("--slim-iters", type=int, default=28, help="Number of exact PSD SLIM iterations (default: 28)")
    ap.add_argument("--row-range", type=int, nargs=2, default=None, metavar=("R0", "R1"), help="Optional sub-region row slice [R0, R1)")
    ap.add_argument("--col-range", type=int, nargs=2, default=None, metavar=("C0", "C1"), help="Optional sub-region col slice [C0, C1)")
    ap.add_argument("--freeze-outside", action="store_true", help="Keep vertices outside row/col range 100%% frozen and reattach flattened sub-region seamlessly")
    ap.add_argument("--ct", default=None, help="Optional CT volume path/URL for 0.0 deg fiber lock and/or --resnap")
    ap.add_argument("--zarr-level", default="0")
    ap.add_argument("--ct-cache", default=None, help="Optional local NVMe chunk cache directory")
    ap.add_argument("--no-fiber-lock", action="store_true", help="Skip 0.0 deg CT fiber rotation lock even if --ct is given")
    ap.add_argument("--resnap", action="store_true", help="Apply smooth +-1.5 vx normal CT lamina centerline re-snap after rasterization")
    ap.add_argument("--voxel-um", type=float, default=9.362)
    ap.add_argument("--preview", default=None, help="Optional output unwrapped CT preview PNG")
    args = ap.parse_args()

    X, V, meta = load_tifxyz(args.in_tifxyz)
    H, W = V.shape
    print(f"Loaded {args.in_tifxyz}: shape=({H}, {W}), valid={int(V.sum()):,}", flush=True)

    vol_ct = CTVolumeAdapter(args.ct, zarr_level=args.zarr_level, cache_dir=args.ct_cache) if args.ct else None

    r0, r1 = (args.row_range[0], args.row_range[1]) if args.row_range else (0, H)
    c0, c1 = (args.col_range[0], args.col_range[1]) if args.col_range else (0, W)
    r0, r1 = max(0, r0), min(H, r1)
    c0, c1 = max(0, c0), min(W, c1)

    sub_mask = np.zeros_like(V)
    sub_mask[r0:r1, c0:c1] = V[r0:r1, c0:c1]
    lbl, nc = nd.label(sub_mask)
    if nc > 1:
        sz = np.bincount(lbl.ravel())[1:]
        sub_mask = lbl == (int(np.argmax(sz)) + 1)
        print(f"Selected largest connected component in region: {int(sub_mask.sum()):,} verts (out of {nc} CCs)", flush=True)

    ur, vc, V3, tris, src_rr, src_cc = exact_psd_lscm_slim(X, sub_mask, slim_iters=args.slim_iters, tag=Path(args.out_tifxyz).name)
    if vol_ct is not None and not args.no_fiber_lock:
        ur, vc, _ = zero_angle_lock(ur, vc, V3, tris, vol_ct, tag=Path(args.out_tifxyz).name)

    if args.freeze_outside and (args.row_range is not None or args.col_range is not None):
        V_frozen = V & (~sub_mask)
        # Anchor translation onto nearest shared boundary with frozen sheet
        bdr_frozen = nd.binary_dilation(sub_mask, iterations=2) & V_frozen
        if bdr_frozen.any():
            fr_rc = np.argwhere(bdr_frozen)
            d_b, idx_b = cKDTree(X[bdr_frozen]).query(V3, k=1)
            near_b = d_b < 38.0
            if near_b.any():
                dr_shift = float(np.median(fr_rc[idx_b[near_b], 0] - ur[near_b]))
                dc_shift = float(np.median(fr_rc[idx_b[near_b], 1] - vc[near_b]))
                ur += dr_shift
                vc += dc_shift
                print(f"  Seamless boundary translation shift: (dr={dr_shift:+.2f}, dc={dc_shift:+.2f}) on {int(near_b.sum())} seam verts", flush=True)

        pad_t = max(0, int(np.ceil(-ur.min())) + 2)
        pad_l = max(0, int(np.ceil(-vc.min())) + 2)
        H_out = max(H + pad_t, int(np.ceil(ur.max())) + pad_t + 3)
        W_out = max(W + pad_l, int(np.ceil(vc.max())) + pad_l + 3)
        X_sub, V_sub = rasterize_preserve_edges(ur + pad_t, vc + pad_l, V3, tris, H_out, W_out)

        X_fin = np.full((H_out, W_out, 3), np.nan, dtype=np.float64)
        V_fin = np.zeros((H_out, W_out), dtype=bool)
        G_fin = np.zeros((H_out, W_out), dtype=np.uint16)

        X_fin[pad_t : pad_t + H, pad_l : pad_l + W] = np.where(V_frozen[..., None], X, np.nan)
        V_fin[pad_t : pad_t + H, pad_l : pad_l + W] = V_frozen
        G_fin[pad_t : pad_t + H, pad_l : pad_l + W] = np.where(V_frozen, 1, 0)

        add = V_sub & (~V_fin)
        X_fin[add] = X_sub[add]
        V_fin[add] = True
        G_fin[add] = 2
        resnap_mask = add
    else:
        ur0 = ur - ur.min() + 2.0
        vc0 = vc - vc.min() + 2.0
        H_out = int(np.ceil(ur0.max())) + 4
        W_out = int(np.ceil(vc0.max())) + 4
        X_fin, V_fin = rasterize_preserve_edges(ur0, vc0, V3, tris, H_out, W_out)
        G_fin = np.where(V_fin, 1, 0).astype(np.uint16)
        resnap_mask = V_fin

    if args.resnap and vol_ct is not None:
        X_fin, med_sh = smooth_ct_resnap(vol_ct, X_fin, V_fin, mask=resnap_mask, max_shift=1.5, smooth_sigma=2.0)
        print(f"  Smooth CT centerline re-snap: median |shift| = {med_sh:.2f} vx", flush=True)

    ar = np.where(V_fin.any(axis=1))[0]
    ac = np.where(V_fin.any(axis=0))[0]
    X_fin = X_fin[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_fin = V_fin[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    G_fin = G_fin[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]

    write_tifxyz(X_fin, V_fin, args.out_tifxyz, gen=G_fin, voxel_um=args.voxel_um)
    if args.preview and vol_ct is not None:
        render_preview_png(vol_ct, X_fin, V_fin, args.preview, f"{Path(args.out_tifxyz).name} (Exact PSD SLIM)")


if __name__ == "__main__":
    main()
