"""Scoot the right section of a merged tifxyz left so it abuts the left section (closes the invalid gap columns).

Usage: python tifxyz_scoot.py <in dir> <out dir> [--split COL] [--mode abut|const] [--shift N] [--report report.json]

The segment is cut at --split (the first column of the right section; default: the column after the widest run of empty columns).
  abut   every row is shifted by its own whole number of columns so that the right section's first valid node sits in the column
         next to the left section's last valid node (rows that lack one side take the median shift of their neighbours).
  const  one shift for all rows (--shift N, default: the median per-row shift); where the shifted right section would land on a node
         of the left section the left section's node is kept and the right node dropped, leftover mismatches stay as small notches.
Nothing is resampled: every node keeps its exact x, y, z.  Writes x/y/z.tif, generations.tif and meta.json (uuid = folder name,
bbox and area recomputed).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import median_filter

VOX_CM = 9.362e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--split", type=int)
    ap.add_argument("--mode", choices=["abut", "const"], default="abut")
    ap.add_argument("--shift", type=int)
    ap.add_argument("--report")
    args = ap.parse_args()
    d = Path(args.src)
    X = np.stack([tifffile.imread(d / f"{c}.tif") for c in "xyz"], -1).astype(np.float64)
    G = tifffile.imread(d / "generations.tif").astype(np.int64)
    ok = (X[..., 0] != -1) & (X[..., 2] > 0)
    H, W = ok.shape
    cols = np.where(ok.any(0))[0]
    if args.split is None:
        gaps = np.diff(cols)
        i = int(np.argmax(gaps))
        args.split = int(cols[i + 1])
        print(f"split at column {args.split} (gap of {int(gaps[i]) - 1} empty columns after column {int(cols[i])})")
    sp = args.split
    lastA = np.full(H, -1)
    firstB = np.full(H, -1)
    for r in range(H):
        a = np.where(ok[r, :sp])[0]
        b = np.where(ok[r, sp:])[0]
        if len(a):
            lastA[r] = a[-1]
        if len(b):
            firstB[r] = sp + b[0]
    both = (lastA >= 0) & (firstB >= 0)
    implied = np.where(both, firstB - lastA - 1, -1)
    med = int(np.median(implied[both]))
    print(f"rows with both sides: {both.sum()}; implied per-row shift min/median/max {implied[both].min()}/{med}/{implied[both].max()}")
    if args.mode == "abut":
        k = implied.astype(float)
        k[~both] = np.nan
        idx = np.where(both)[0]
        k = np.interp(np.arange(H), idx, implied[idx]).round().astype(int)    # empty-side rows follow their neighbours
    else:
        k = np.full(H, args.shift if args.shift is not None else med)
    kmin = int(k.min())
    newW = sp + (W - sp) - kmin
    Xn = np.full((H, newW, 3), -1.0)
    Gn = np.zeros((H, newW), np.int64)
    okn = np.zeros((H, newW), bool)
    Xn[:, :sp][ok[:, :sp]] = X[:, :sp][ok[:, :sp]]
    Gn[:, :sp] = G[:, :sp]
    okn[:, :sp] = ok[:, :sp]
    dropped = 0
    for r in range(H):
        cs = np.where(ok[r, sp:])[0] + sp
        for c in cs:
            t = c - k[r]
            if t < sp and False:
                continue
            if okn[r, t]:
                dropped += 1
                continue
            Xn[r, t] = X[r, c]
            Gn[r, t] = G[r, c]
            okn[r, t] = True
    cc = np.where(okn.any(0))[0]
    Xn, Gn, okn = Xn[:, :cc[-1] + 1], Gn[:, :cc[-1] + 1], okn[:, :cc[-1] + 1]
    # seam statistics
    sd, notch = [], 0
    for r in range(H):
        a = np.where(okn[r, :sp])[0]
        b = np.where(okn[r, sp:])[0] + sp
        if len(a) and len(b):
            sd.append(float(np.linalg.norm(Xn[r, a[-1]] - Xn[r, b[0]])))
            notch += int(b[0] - a[-1] - 1 > 0)
    sd = np.array(sd)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    Hn = H
    for kk, c in enumerate("xyz"):
        tifffile.imwrite(str(out / f"{c}.tif"), np.where(okn, Xn[..., kk], -1.0).astype(np.float32), compression=None, rowsperstrip=Hn)
    tifffile.imwrite(str(out / "generations.tif"), np.where(okn, Gn, 0).astype(np.uint16), compression=None, rowsperstrip=Hn)
    q = okn[:-1, :-1] & okn[1:, :-1] & okn[:-1, 1:] & okn[1:, 1:]
    p00, p10, p01, p11 = Xn[:-1, :-1], Xn[1:, :-1], Xn[:-1, 1:], Xn[1:, 1:]
    area = 0.5 * (np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1) + np.linalg.norm(np.cross(p10 - p11, p01 - p11), axis=-1))
    area_vx2 = float(area[q].sum())
    P = Xn[okn]
    meta = json.loads((d / "meta.json").read_text())
    meta.update({"uuid": out.name, "seed_surface_id": out.name, "vc3d_segment_display_id": out.name, "name": out.name,
                 "area_vx2": area_vx2, "area_cm2": area_vx2 * VOX_CM**2, "bbox": [P.min(0).tolist(), P.max(0).tolist()],
                 "max_gen": int(Gn[okn].max()), "date_last_modified": time.strftime("%Y%m%d%H%M%S") + "000",
                 "source": f"tifxyz_scoot of {d.name}: right section (cols >= {sp}) shifted left, mode {args.mode}"})
    (out / "meta.json").write_text(json.dumps(meta, indent=4))
    # steps of the per-row shift inside the right section (how much the right section's rows are sheared)
    dk = np.abs(np.diff(k))
    rep = {"mode": args.mode, "split": sp, "grid_before": [H, W], "grid_after": [H, int(okn.shape[1])], "shift_min_median_max": [int(k.min()), int(np.median(k)), int(k.max())],
           "row_shift_changes": int((dk > 0).sum()), "max_row_to_row_shift_change": int(dk.max()), "dropped_right_nodes": dropped, "rows_with_notch": notch,
           "seam_distance_A_last_to_B_first_p10_p50_p90_max": [float(v) for v in (np.percentile(sd, [10, 50, 90]).tolist() + [sd.max()])],
           "valid_nodes_before": int(ok.sum()), "valid_nodes_after": int(okn.sum()), "area_vx2": area_vx2}
    if args.report:
        Path(args.report).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
