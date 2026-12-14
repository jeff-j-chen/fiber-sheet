"""Merge two tifxyz segments that continue each other (B follows A's high-column edge) into one tifxyz segment.

Usage: python tifxyz_merge.py <A dir> <B dir> <out dir> [--gap N] [--bridge none|arc|linear] [--row-shift S]
                              [--join right|left] [--report report.json]

Grid directions must already agree (cols run along the sheet from A into B, rows run the same way in both).
  1. Alignment: for every row of A its last valid node is paired with the first valid node of B in the same row once B's rows are
     shifted by S (fractional; searched to minimise the median 3-D distance of those pairs unless --row-shift is given).
  2. B is resampled bilinearly onto A's row grid and its columns are sheared by a straight-line fit of its first-valid-column
     so that the connecting edge is one straight column.  Only B is resampled, A is copied unchanged.
  3. --gap N invalid columns separate A and B (default: the arc length of the bend in cells, at least 1).  --bridge fills them:
     arc    cubic Hermite along the two end tangents (a U-turn when the tangents are anti-parallel, a straight chord when parallel)
     linear straight chord
     none   leave the gap empty (-1)
Rows that are valid in only one segment stay valid only there.  Writes x/y/z.tif (float32), generations.tif (uint16), meta.json
with uuid = folder name, bbox and area recomputed, and a report (gap size, alignment residuals, normal flip across the join).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

VOX_CM = 9.362e-4


def load(d):
    d = Path(d)
    X = np.stack([cv2.imread(str(d / f"{c}.tif"), cv2.IMREAD_UNCHANGED).astype(np.float64) for c in "xyz"], -1)
    g = d / "generations.tif"
    G = cv2.imread(str(g), cv2.IMREAD_UNCHANGED).astype(np.int64) if g.exists() else np.zeros(X.shape[:2], np.int64)
    return X, (X[..., 0] != -1) & (X[..., 2] > 0), G, json.loads((d / "meta.json").read_text())


def edge_nodes(X, ok, last):
    """Per row: column index and position of the last (or first) valid node; NaN where the row is empty."""
    H = ok.shape[0]
    col = np.full(H, -1)
    pos = np.full((H, 3), np.nan)
    for r in range(H):
        c = np.where(ok[r])[0]
        if len(c):
            col[r] = c[-1] if last else c[0]
            pos[r] = X[r, col[r]]
    return col, pos


def interp_rows(pos, rows):
    """Linear interpolation of per-row positions (NaN rows invalid) at fractional rows."""
    r0 = np.floor(rows).astype(int)
    f = rows - r0
    ok = (r0 >= 0) & (r0 + 1 < len(pos))
    out = np.full((len(rows), 3), np.nan)
    i = np.where(ok)[0]
    out[i] = pos[r0[i]] * (1 - f[i, None]) + pos[r0[i] + 1] * f[i, None]
    return out


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def tangent(X, ok, r, c0, step):
    """Direction of travel (+col) at node (r, c0): finite difference over up to 3 valid nodes into the sheet interior."""
    pts = [X[r, c0 + k * step] for k in range(0, 4) if 0 <= c0 + k * step < X.shape[1] and ok[r, c0 + k * step]]
    if len(pts) < 2:
        return np.full(3, np.nan)
    d = (pts[-1] - pts[0]) / (len(pts) - 1)
    return d * step * 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("out")
    ap.add_argument("--gap", type=int)
    ap.add_argument("--bridge", choices=["none", "arc", "linear"], default="none")
    ap.add_argument("--row-shift", type=float)
    ap.add_argument("--join", choices=["right", "left"], default="right")
    ap.add_argument("--report")
    args = ap.parse_args()
    A, okA, GA, mA = load(args.a)
    B, okB, GB, mB = load(args.b)
    if args.join == "left":      # B precedes A: flip both column axes, so "B follows A on the high-column side" holds
        A, okA, GA, B, okB, GB = A[:, ::-1], okA[:, ::-1], GA[:, ::-1], B[:, ::-1], okB[:, ::-1], GB[:, ::-1]
    H = A.shape[0]
    if B.shape[0] != H:
        raise SystemExit(f"row counts differ ({H} vs {B.shape[0]}); resample first")

    colA, endA = edge_nodes(A, okA, True)
    colB, startB = edge_nodes(B, okB, False)
    rowsA = np.where(~np.isnan(endA[:, 0]))[0]

    # --- row alignment: B row = A row + s
    def cost(s):
        pB = interp_rows(startB, rowsA + s)
        d = np.linalg.norm(pB - endA[rowsA], axis=1)
        d = d[~np.isnan(d)]
        return (np.median(d) if len(d) > 20 else 1e9), len(d)

    if args.row_shift is None:
        grid = np.arange(-60, 60.01, 0.1)
        costs = [cost(s)[0] for s in grid]
        s0 = grid[int(np.argmin(costs))]
        fine = np.arange(s0 - 0.5, s0 + 0.501, 0.02)
        s = float(fine[int(np.argmin([cost(v)[0] for v in fine]))])
    else:
        s = args.row_shift
    pB = interp_rows(startB, rowsA + s)
    dist = np.linalg.norm(pB - endA[rowsA], axis=1)
    good = ~np.isnan(dist)
    rows_join = rowsA[good]
    print(f"row shift: B row = A row + {s:.2f}; join rows {rows_join[0]}..{rows_join[-1]} ({len(rows_join)}); edge-pair distance p10/p50/p90 "
          f"{np.percentile(dist[good], 10):.1f}/{np.median(dist[good]):.1f}/{np.percentile(dist[good], 90):.1f} vx")

    # --- shear of B's columns: straight-line fit of B's first valid column against A's row
    rb = rows_join + s
    r_valid = np.where(colB >= 0)[0]
    fit = np.polyfit(r_valid, colB[r_valid], 1)
    rows_all = np.arange(H)
    off_row = np.polyval(fit, rows_all + s)          # B column (float) that becomes B's new column 0, per merged row

    # --- tangents and bend geometry per join row
    tA = np.array([(A[r, colA[r]] - A[r, max(colA[r] - 2, 0)]) / max(min(2, colA[r]), 1) for r in rows_join])
    r0 = np.floor(rows_join + s).astype(int)
    tB = np.array([(B[r, colB[r] + 2] - B[r, colB[r]]) / 2.0 if colB[r] >= 0 and colB[r] + 2 < B.shape[1] and okB[r, colB[r] + 2] else np.full(3, np.nan) for r in r0])
    cosAB = (unit(tA) * unit(tB)).sum(1)
    chord = dist[good]
    h = float(np.nanmedian(np.linalg.norm(tA, axis=1)))
    turn = np.nanmedian(cosAB)
    arc_len = float(np.nanmedian(chord * (np.pi / 2 if turn < -0.5 else 1.0)))
    gap = args.gap if args.gap is not None else max(1, int(round(arc_len / h)))
    print(f"end tangents cos(A,B) median {turn:+.2f} ({'U-turn' if turn < -0.5 else 'continuing'}), cell step {h:.1f} vx, estimated arc length {arc_len:.1f} vx -> gap {gap} column(s)")

    # --- resample B onto A's rows with the column shear (bilinear, valid only where all four neighbours are valid)
    wB = B.shape[1]
    nB = int(np.ceil(wB - np.min(off_row))) + 1
    RR, CC = np.meshgrid(rows_all + s, np.arange(nB), indexing="ij")
    CCs = CC + off_row[:, None]
    Bn = np.full((H, nB, 3), -1.0)
    Gn = np.zeros((H, nB), np.int64)
    okf = okB.astype(np.float64)
    inside = (RR >= 0) & (RR <= H - 1) & (CCs >= 0) & (CCs <= wB - 1)
    full = map_coordinates(okf, [RR, CCs], order=1, mode="nearest") > 0.9999
    m = inside & full
    for k in range(3):
        Bn[..., k] = np.where(m, map_coordinates(np.where(okB, B[..., k], 0.0), [RR, CCs], order=1, mode="nearest"), -1.0)
    Gn = np.where(m, map_coordinates(GB.astype(np.float64), [RR, CCs], order=0, mode="nearest").astype(np.int64), 0)
    colsB = np.where(m.any(0))[0]
    Bn, Gn, m = Bn[:, colsB[0]:colsB[-1] + 1], Gn[:, colsB[0]:colsB[-1] + 1], m[:, colsB[0]:colsB[-1] + 1]
    colsA = np.where(okA.any(0))[0]
    An, Gan, mAn = A[:, colsA[0]:colsA[-1] + 1], GA[:, colsA[0]:colsA[-1] + 1], okA[:, colsA[0]:colsA[-1] + 1]
    wA, wBn = An.shape[1], Bn.shape[1]
    W = wA + gap + wBn
    M = np.full((H, W, 3), -1.0)
    Gm = np.zeros((H, W), np.int64)
    ok = np.zeros((H, W), bool)
    M[:, :wA][mAn] = An[mAn]
    Gm[:, :wA] = Gan
    ok[:, :wA] = mAn
    M[:, wA + gap:][m] = Bn[m]
    Gm[:, wA + gap:] = Gn + int(GA.max())
    ok[:, wA + gap:] = m

    # --- bridge: per row, between the last valid node of A and the first valid node of B'
    if args.bridge != "none":
        for r in range(H):
            ca = np.where(ok[r, :wA])[0]
            cbn = np.where(ok[r, wA + gap:])[0]
            if not len(ca) or not len(cbn):
                continue
            ia, ib = ca[-1], wA + gap + cbn[0]
            pa, pb = M[r, ia], M[r, ib]
            if args.bridge == "arc":
                ta = unit(M[r, ia] - M[r, max(ia - 1, 0)])
                tb = unit(M[r, min(ib + 1, W - 1)] - M[r, ib]) if ok[r, min(ib + 1, W - 1)] else unit(pb - pa)
                chordr = np.linalg.norm(pb - pa)
                mag = chordr * (1.0 + max(0.0, -float(ta @ tb)))
            for j in range(ia + 1, ib):
                t = (j - ia) / (ib - ia)
                if args.bridge == "linear":
                    p = pa + t * (pb - pa)
                else:
                    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
                    p = h00 * pa + h10 * mag * ta + h01 * pb + h11 * mag * tb
                M[r, j] = p
                ok[r, j] = True
                Gm[r, j] = max(Gm[r, ia], Gm[r, ib])

    # --- normals on each side of the join (cross of d/drow and d/dcol inside each segment): a U-turn flips them
    def normals(Xg, okg):
        Xi = np.where(okg[..., None], Xg, np.nan)
        return unit(np.cross(np.gradient(Xi, axis=0), np.gradient(Xi, axis=1)))

    NA, NB = normals(An, mAn), normals(Bn, m)
    rep_n = {}
    dots = []
    for r in range(H):
        ca, cb2 = np.where(mAn[r])[0], np.where(m[r])[0]
        if len(ca) and len(cb2):
            d = float(NA[r, ca[-1]] @ NB[r, cb2[0]])
            if not np.isnan(d):
                dots.append(d)
    if dots:
        rep_n = {"normal_dot_A_end_vs_B_start_median": float(np.median(dots)), "normal_dot_p10_p90": [float(v) for v in np.percentile(dots, [10, 90])]}
    # --- write
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    if args.join == "left":
        M, ok, Gm = M[:, ::-1], ok[:, ::-1], Gm[:, ::-1]
    for k, c in enumerate("xyz"):
        a = np.where(ok, M[..., k], -1.0).astype(np.float32)
        tifffile.imwrite(str(out / f"{c}.tif"), a, compression=None, rowsperstrip=H)
    tifffile.imwrite(str(out / "generations.tif"), np.where(ok, Gm, 0).astype(np.uint16), compression=None, rowsperstrip=H)
    q = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    p00, p10, p01, p11 = M[:-1, :-1], M[1:, :-1], M[:-1, 1:], M[1:, 1:]
    area = 0.5 * (np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1) + np.linalg.norm(np.cross(p10 - p11, p01 - p11), axis=-1))
    area_vx2 = float(area[q].sum())
    P = M[ok]
    meta = dict(mA)
    meta.update({"uuid": out.name, "seed_surface_id": out.name, "vc3d_segment_display_id": out.name, "name": out.name,
                 "area_vx2": area_vx2, "area_cm2": area_vx2 * VOX_CM**2, "bbox": [P.min(0).tolist(), P.max(0).tolist()],
                 "max_gen": int(Gm[ok].max()), "date_last_modified": time.strftime("%Y%m%d%H%M%S") + "000",
                 "source": f"tifxyz_merge: {Path(args.a).name} + {Path(args.b).name} (row shift {s:.2f}, gap {gap} col, bridge {args.bridge})"})
    (out / "meta.json").write_text(json.dumps(meta, indent=4))
    report = {"a_grid": list(A.shape[:2]), "b_grid": list(B.shape[:2]), "merged_grid": [H, W], "row_shift": s, "gap_cols": gap, "bridge": args.bridge,
              "join_rows": [int(rows_join[0]), int(rows_join[-1])], "edge_pair_dist_p10_p50_p90": [float(v) for v in np.percentile(dist[good], [10, 50, 90])],
              "tangent_cos_median": float(turn), "cell_step_vx": h, "arc_len_vx": arc_len, "valid_nodes": int(ok.sum()), "area_vx2": area_vx2, **rep_n}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
