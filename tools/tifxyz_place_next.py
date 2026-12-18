#!/usr/bin/env python3
"""Place two tifxyz segments directly next to each other (A on left, B on right) in one native tifxyz.

No resampling or warping: every valid (x, y, z) vertex from A and B is preserved bit-for-bit.
Handles arbitrary different heights/widths between A and B.

Automated alignment (default when --z-offset / --x-offset are omitted):
  - Z height matching (--z-offset): finds the integer row offset placing B's rows relative to A's
    rows that minimizes median physical |Z_B - Z_A| across the facing seam edges (with 3D seam
    distance as tie-breaker).
  - X distance matching (--x-offset): measures the true median 3D physical distance `d3` between
    A's right edge and B's left edge on overlapping rows, converts it to grid columns
    `round(d3 * scale_x)`, and places B's column 0 relative to A's column 0 to match that physical
    distance while guaranteeing zero vertex collisions (minimum 1 empty column at closest row).

Both computed offsets (`--z-offset` and `--x-offset`) are always printed so you can tweak them
directly on a follow-up run.

Usage:
  python tifxyz_place_next.py <A_dir> <B_dir> [out_dir] [--z-offset INT] [--x-offset INT]
                              [--units cells|vx] [--min-gap INT] [--overwrite]

Examples:
  # Fully automatic Z-height + 3D-distance placement (prints exact offsets):
  python tifxyz_place_next.py path\\to\\sheetA path\\to\\sheetB path\\to\\merged

  # Override Z (rows) and/or X (cols) relative to the printed values:
  python tifxyz_place_next.py path\\to\\sheetA path\\to\\sheetB path\\to\\merged --z-offset -4 --x-offset 158 --overwrite

  # Override in 3D voxel units instead of coarse grid cells:
  python tifxyz_place_next.py path\\to\\sheetA path\\to\\sheetB path\\to\\merged --units vx --z-offset -80 --x-offset 3160 --overwrite
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

try:
    import tifffile as _tifffile
except ImportError:
    _tifffile = None

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None


def _read_tif(path: Path) -> np.ndarray:
    if _tifffile is not None:
        return _tifffile.imread(str(path))
    if _cv2 is not None:
        arr = _cv2.imread(str(path), _cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Failed to read TIFF: {path}")
        return arr
    raise RuntimeError("Neither tifffile nor cv2 is installed in this Python environment.")


def _write_tif(path: Path, arr: np.ndarray) -> None:
    if _tifffile is not None:
        _tifffile.imwrite(str(path), arr)
        return
    if _cv2 is not None:
        ok = _cv2.imwrite(str(path), arr)
        if not ok:
            raise IOError(f"Failed to write TIFF: {path}")
        return
    raise RuntimeError("Neither tifffile nor cv2 is installed in this Python environment.")


def load_tifxyz(seg_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    seg_dir = Path(seg_dir)
    if not (seg_dir / "x.tif").is_file():
        raise FileNotFoundError(f"Not a valid tifxyz folder (missing x.tif): {seg_dir}")
    x = _read_tif(seg_dir / "x.tif").astype(np.float64)
    y = _read_tif(seg_dir / "y.tif").astype(np.float64)
    z = _read_tif(seg_dir / "z.tif").astype(np.float64)
    X = np.stack([x, y, z], axis=-1)
    V = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        & (x > 0.0) & (y > 0.0) & (z > 0.0)
    )
    g_path = seg_dir / "generations.tif"
    if g_path.is_file():
        G_raw = _read_tif(g_path).astype(np.uint16)
        if G_raw.shape == V.shape:
            G = G_raw
        else:
            G = V.astype(np.uint16)
            gh = min(G_raw.shape[0], V.shape[0])
            gw = min(G_raw.shape[1], V.shape[1])
            G[:gh, :gw] = G_raw[:gh, :gw]
            G[V & (G == 0)] = 1
    else:
        G = V.astype(np.uint16)
    meta_path = seg_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return X, V, G, meta


def compute_area_vx2(X: np.ndarray, V: np.ndarray) -> float:
    q = V[:-1, :-1] & V[1:, :-1] & V[:-1, 1:] & V[1:, 1:]
    if not q.any():
        return 0.0
    p00 = X[:-1, :-1][q]
    p10 = X[1:, :-1][q]
    p01 = X[:-1, 1:][q]
    p11 = X[1:, 1:][q]
    a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p11 - p00), axis=-1).sum()
    a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p01 - p00), axis=-1).sum()
    return float(a1 + a2)


def write_tifxyz(
    out_dir: Path,
    X: np.ndarray,
    V: np.ndarray,
    G: np.ndarray,
    meta_template: dict,
    voxel_um: float = 9.362,
) -> float:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Xf = np.where(V[..., None], X, -1.0).astype(np.float32)
    Gf = np.where(V, G, 0).astype(np.uint16)
    _write_tif(out_dir / "x.tif", Xf[..., 0])
    _write_tif(out_dir / "y.tif", Xf[..., 1])
    _write_tif(out_dir / "z.tif", Xf[..., 2])
    _write_tif(out_dir / "generations.tif", Gf)

    area_vx2 = compute_area_vx2(X, V)
    vx_cm = voxel_um * 1e-4
    area_cm2 = area_vx2 * (vx_cm ** 2)
    pts = X[V]
    bbox = [
        [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min())],
        [float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max())],
    ] if len(pts) else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    name = out_dir.name
    meta = dict(meta_template)
    meta["format"] = "tifxyz"
    meta["type"] = "seg"
    meta["uuid"] = name
    meta["name"] = name
    if "seed_surface_id" in meta:
        meta["seed_surface_id"] = name
    if "scale" not in meta:
        meta["scale"] = [0.05, 0.05]
    meta["bbox"] = bbox
    meta["area_vx2"] = area_vx2
    meta["area_cm2"] = area_cm2
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return area_cm2


def row_edge_profiles(X: np.ndarray, V: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row (edge_col, edge_xyz) for the 'right' (last valid col) or 'left' (first valid col) edge."""
    H = V.shape[0]
    cols = np.full(H, -1, dtype=np.int64)
    pts = np.full((H, 3), np.nan, dtype=np.float64)
    for r in range(H):
        cs = np.where(V[r])[0]
        if len(cs):
            c = int(cs[-1]) if side == "right" else int(cs[0])
            cols[r] = c
            pts[r] = X[r, c]
    return cols, pts


def estimate_step_vx(X: np.ndarray, V: np.ndarray, meta: dict) -> tuple[float, float]:
    """Return (row_step_vx, col_step_vx) from meta.scale with measured fallback."""
    sc = meta.get("scale")
    if isinstance(sc, (list, tuple)) and len(sc) == 2 and sc[0] > 0 and sc[1] > 0:
        # VC3D meta.json stores [scale_x, scale_y] = [1/col_step, 1/row_step]
        return float(1.0 / sc[1]), float(1.0 / sc[0])
    vr = V[1:, :] & V[:-1, :]
    vc = V[:, 1:] & V[:, :-1]
    sr = float(np.median(np.linalg.norm((X[1:, :] - X[:-1, :])[vr], axis=-1))) if vr.any() else 20.0
    sc_ = float(np.median(np.linalg.norm((X[:, 1:] - X[:, :-1])[vc], axis=-1))) if vc.any() else 20.0
    return sr, sc_


def auto_z_offset(
    XA: np.ndarray,
    VA: np.ndarray,
    XB: np.ndarray,
    VB: np.ndarray,
    edgeA_pts: np.ndarray,
    edgeB_pts: np.ndarray,
    row_step_vx: float,
) -> tuple[int, float, int]:
    """
    Find integer row shift `z_off` (placing row `rB` of B at row `rB + z_off` in A's frame)
    that aligns physical Z heights between A's right edge and B's left edge.

    Returns `(z_off, residual_dz_med_vx, n_overlap_rows)`.
    """
    HA, HB = VA.shape[0], VB.shape[0]
    okA = np.isfinite(edgeA_pts[:, 2])
    okB = np.isfinite(edgeB_pts[:, 2])

    # Search all shifts with meaningful row overlap first
    best_key = None
    best_res = (0, float("nan"), 0)
    min_ov = max(3, min(12, int(0.15 * min(int(okA.sum()), int(okB.sum())))))

    for dz in range(-HB + 1, HA):
        rB_lo = max(0, -dz)
        rB_hi = min(HB, HA - dz)
        if rB_hi - rB_lo < min_ov:
            continue
        rB = np.arange(rB_lo, rB_hi)
        rA = rB + dz
        both = okA[rA] & okB[rB]
        n_both = int(both.sum())
        if n_both < min_ov:
            continue
        pA = edgeA_pts[rA[both]]
        pB = edgeB_pts[rB[both]]
        dz_err = float(np.median(np.abs(pB[:, 2] - pA[:, 2])))
        d3_err = float(np.median(np.linalg.norm(pB - pA, axis=-1)))
        # Primary objective: physical Z match; tie-break with 3D seam distance and larger overlap!
        key = (round(dz_err, 2), d3_err, -n_both)
        if best_key is None or key < best_key:
            best_key = key
            best_res = (dz, dz_err, n_both)

    if best_key is not None:
        return best_res

    # Fallback when Z ranges of A and B do not overlap at all: extrapolate from median Z & dZ/drow!
    vrA = VA[1:, :] & VA[:-1, :]
    dz_per_row = float(np.median((XA[1:, :, 2] - XA[:-1, :, 2])[vrA])) if vrA.any() else row_step_vx
    if abs(dz_per_row) < 1e-3:
        dz_per_row = row_step_vx
    rA_med = float(np.median(np.where(okA)[0]))
    rB_med = float(np.median(np.where(okB)[0]))
    zA_med = float(np.median(edgeA_pts[okA, 2]))
    zB_med = float(np.median(edgeB_pts[okB, 2]))
    # Z_A(rA_med + (rB_med + z_off - rA_med)) == zB_med
    z_off = int(round((zB_med - zA_med) / dz_per_row + rA_med - rB_med))
    return z_off, 0.0, 0


def auto_x_offset(
    VA: np.ndarray,
    VB: np.ndarray,
    colA_r: np.ndarray,
    edgeA_pts: np.ndarray,
    colB_l: np.ndarray,
    edgeB_pts: np.ndarray,
    z_off: int,
    col_step_vx: float,
    min_gap: int = 1,
) -> tuple[int, int, float, float]:
    """
    Find integer column shift `x_off` (placing col `cB` of B at col `cB + x_off` in A's frame)
    whose median seam column spacing matches true physical 3D distance `d3 / col_step_vx`,
    while strictly enforcing at least `min_gap` empty columns between A and B on every shared row.

    Returns `(x_off, min_nocoll_x_off, seam_d3_med_vx, ideal_gap_cells)`.
    """
    HA, WA = VA.shape
    HB, _ = VB.shape

    rB_lo = max(0, -z_off)
    rB_hi = min(HB, HA - z_off)
    if rB_hi > rB_lo:
        rB = np.arange(rB_lo, rB_hi)
        rA = rB + z_off
        both = (colA_r[rA] >= 0) & (colB_l[rB] >= 0)
    else:
        rB = np.zeros(0, dtype=np.int64)
        rA = np.zeros(0, dtype=np.int64)
        both = np.zeros(0, dtype=bool)

    if both.any():
        cA = colA_r[rA[both]]
        cB = colB_l[rB[both]]
        pA = edgeA_pts[rA[both]]
        pB = edgeB_pts[rB[both]]
        d3 = np.linalg.norm(pB - pA, axis=-1)
        d3_med = float(np.median(d3))
        # Physical step across the seam in grid columns: 1 step = adjacent cols (0 empty cols),
        # so `(x_off + cB) - cA` should match `d3 / col_step_vx`!
        ideal_step_cells = float(d3_med / col_step_vx)
        # Per-row x_off that makes `(x_off + cB) - cA == d3 / col_step_vx`
        x_off_phys = int(round(float(np.median(cA - cB + d3 / col_step_vx))))
        # Strict non-collision floor: `(x_off + cB) - cA >= min_gap + 1` on EVERY shared row!
        x_off_nocoll = int(np.max(cA - cB)) + min_gap + 1
        x_off = max(x_off_phys, x_off_nocoll)
        return x_off, x_off_nocoll, d3_med, ideal_step_cells

    # No overlapping rows: place B cleanly to the right of A's bounding box
    max_cA = int(colA_r[colA_r >= 0].max()) if (colA_r >= 0).any() else WA - 1
    min_cB = int(colB_l[colB_l >= 0].min()) if (colB_l >= 0).any() else 0
    x_off_nocoll = max_cA - min_cB + min_gap + 1
    return x_off_nocoll, x_off_nocoll, float("nan"), float(min_gap + 1)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Place two tifxyz segments side-by-side (A on left, B on right) with automated Z-height & 3D-distance matching.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("a", help="Path to left tifxyz folder (A)")
    ap.add_argument("b", help="Path to right tifxyz folder (B)")
    ap.add_argument("out", nargs="?", default=None, help="Output tifxyz folder (default: <A_parent>/<A>_plus_<B>)")
    ap.add_argument("-o", "--output", dest="out_opt", default=None, help="Output tifxyz folder (alternative to positional out)")
    ap.add_argument("--z-offset", type=float, default=None, help="Override vertical (Z / row) offset of B relative to A (cells by default, or voxels with --units vx)")
    ap.add_argument("--x-offset", type=float, default=None, help="Override horizontal (X / col) offset of B relative to A (cells by default, or voxels with --units vx)")
    ap.add_argument("--units", choices=["cells", "vx"], default="cells", help="Units for --z-offset and --x-offset overrides (default: cells)")
    ap.add_argument("--min-gap", type=int, default=1, help="Minimum empty columns between A and B during auto X-matching (default: 1)")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Voxel size in micrometers for area_cm2 metadata (default: 9.362)")
    ap.add_argument("--flip-b-rows", action="store_true", help="Flip B vertically (rows) before matching")
    ap.add_argument("--flip-b-cols", action="store_true", help="Flip B horizontally (cols) before matching")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output folder if it already exists")
    args = ap.parse_args()

    dirA = Path(args.a).resolve()
    dirB = Path(args.b).resolve()
    out_str = args.out_opt or args.out
    if out_str is None:
        out_dir = dirA.parent / f"{dirA.name}_plus_{dirB.name}"
    else:
        out_dir = Path(out_str).resolve()

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            print(f"ERROR: Output folder already exists and is non-empty: {out_dir}\nPass --overwrite to replace it.", file=sys.stderr)
            return 2
        shutil.rmtree(out_dir)

    XA, VA, GA, metaA = load_tifxyz(dirA)
    XB, VB, GB, metaB = load_tifxyz(dirB)
    if args.flip_b_rows:
        XB, VB, GB = XB[::-1, :], VB[::-1, :], GB[::-1, :]
    if args.flip_b_cols:
        XB, VB, GB = XB[:, ::-1], VB[:, ::-1], GB[:, ::-1]

    row_step_vx, col_step_vx = estimate_step_vx(XA, VA, metaA)
    # Warn if A and B have opposite Z-row orientation!
    vrA = VA[1:, :] & VA[:-1, :]
    vrB = VB[1:, :] & VB[:-1, :]
    dzA = float(np.median((XA[1:, :, 2] - XA[:-1, :, 2])[vrA])) if vrA.any() else 0.0
    dzB = float(np.median((XB[1:, :, 2] - XB[:-1, :, 2])[vrB])) if vrB.any() else 0.0
    if dzA * dzB < -1.0:
        print(
            f"WARNING: A and B have opposite Z-row directions (A dZ/dr={dzA:+.1f} vx, B dZ/dr={dzB:+.1f} vx)! "
            f"Consider re-running with --flip-b-rows.",
            file=sys.stderr,
        )

    colA_r, edgeA_pts = row_edge_profiles(XA, VA, "right")
    colB_l, edgeB_pts = row_edge_profiles(XB, VB, "left")

    # 1. Automated Z-height matching
    z_off_auto, dz_res_auto, n_ov_auto = auto_z_offset(XA, VA, XB, VB, edgeA_pts, edgeB_pts, row_step_vx)
    if args.z_offset is not None:
        z_off = int(round(args.z_offset / row_step_vx)) if args.units == "vx" else int(round(args.z_offset))
        z_src = f"OVERRIDE ({args.z_offset:g} {args.units} -> {z_off:+d} rows; auto was {z_off_auto:+d})"
    else:
        z_off = z_off_auto
        z_src = f"AUTO (matched {n_ov_auto} rows, median |dZ|={dz_res_auto:.1f} vx)"

    # 2. Automated X-distance matching (computed at the active z_off!)
    x_off_auto, x_off_nocoll, seam_d3_med, ideal_step = auto_x_offset(
        VA, VB, colA_r, edgeA_pts, colB_l, edgeB_pts, z_off, col_step_vx, min_gap=args.min_gap
    )
    if args.x_offset is not None:
        x_off = int(round(args.x_offset / col_step_vx)) if args.units == "vx" else int(round(args.x_offset))
        x_src = f"OVERRIDE ({args.x_offset:g} {args.units} -> {x_off:+d} cols; auto was {x_off_auto:+d})"
    else:
        x_off = x_off_auto
        x_src = f"AUTO (seam 3D med={seam_d3_med:.1f} vx = {ideal_step:.2f} ideal cols, non-colliding floor={x_off_nocoll:+d})"

    # 3. Assemble unified native canvas (zero resampling; crop tight after placement)
    HA, WA = VA.shape
    HB, WB = VB.shape
    r_min = min(0, z_off)
    r_max = max(HA, z_off + HB)
    c_min = min(0, x_off)
    c_max = max(WA, x_off + WB)
    Ho, Wo = r_max - r_min, c_max - c_min

    X_out = np.full((Ho, Wo, 3), -1.0, dtype=np.float64)
    V_out = np.zeros((Ho, Wo), dtype=bool)
    G_out = np.zeros((Ho, Wo), dtype=np.uint16)

    rA0, cA0 = -r_min, -c_min
    rB0, cB0 = z_off - r_min, x_off - c_min

    # Place A (bit-for-bit exact)
    X_out[rA0 : rA0 + HA, cA0 : cA0 + WA][VA] = XA[VA]
    V_out[rA0 : rA0 + HA, cA0 : cA0 + WA][VA] = True
    G_out[rA0 : rA0 + HA, cA0 : cA0 + WA][VA] = GA[VA]

    # Place B (bit-for-bit exact; if manual override causes overlap, keep A and report collision count)
    sub_V = V_out[rB0 : rB0 + HB, cB0 : cB0 + WB]
    coll = sub_V & VB
    n_coll = int(coll.sum())
    put_B = VB & (~sub_V)
    X_out[rB0 : rB0 + HB, cB0 : cB0 + WB][put_B] = XB[put_B]
    V_out[rB0 : rB0 + HB, cB0 : cB0 + WB][put_B] = True
    G_out[rB0 : rB0 + HB, cB0 : cB0 + WB][put_B] = GB[put_B]

    # Tight crop to valid bounding box
    vr, vc = np.where(V_out)
    r0, r1, c0, c1 = int(vr.min()), int(vr.max()) + 1, int(vc.min()), int(vc.max()) + 1
    X_out, V_out, G_out = X_out[r0:r1, c0:c1], V_out[r0:r1, c0:c1], G_out[r0:r1, c0:c1]

    # Seam diagnostics at the final applied (z_off, x_off)
    rB_lo = max(0, -z_off)
    rB_hi = min(HB, HA - z_off)
    seam_dz_str = "n/a"
    seam_gap_str = "n/a"
    if rB_hi > rB_lo:
        rB_i = np.arange(rB_lo, rB_hi)
        rA_i = rB_i + z_off
        both = (colA_r[rA_i] >= 0) & (colB_l[rB_i] >= 0)
        if both.any():
            dz_v = np.abs(edgeB_pts[rB_i[both], 2] - edgeA_pts[rA_i[both], 2])
            d3_v = np.linalg.norm(edgeB_pts[rB_i[both]] - edgeA_pts[rA_i[both]], axis=-1)
            gaps = (x_off + colB_l[rB_i[both]]) - colA_r[rA_i[both]] - 1
            seam_dz_str = f"med={np.median(dz_v):.1f} vx (p90={np.percentile(dz_v, 90):.1f} vx, {int(both.sum())} rows)"
            seam_gap_str = (
                f"empty cols min={int(gaps.min())} med={int(np.median(gaps))} max={int(gaps.max())} "
                f"| 3D dist med={np.median(d3_v):.1f} vx (min={d3_v.min():.1f} vx)"
            )

    area_cm2 = write_tifxyz(out_dir, X_out, V_out, G_out, metaA, voxel_um=args.voxel_um)

    print(f"=== tifxyz_place_next ===")
    print(f"  Left  (A) : {dirA.name}  shape={VA.shape}  valid={int(VA.sum()):,}")
    print(f"  Right (B) : {dirB.name}  shape={VB.shape}  valid={int(VB.sum()):,}")
    print(f"  Grid step : row={row_step_vx:.2f} vx, col={col_step_vx:.2f} vx")
    print(f"  Z offset  : {z_off:+d} rows  ({z_off * row_step_vx:+.1f} vx)  [{z_src}]")
    print(f"  X offset  : {x_off:+d} cols  ({x_off * col_step_vx:+.1f} vx)  [{x_src}]")
    print(f"  Seam |dZ| : {seam_dz_str}")
    print(f"  Seam gap  : {seam_gap_str}")
    if n_coll > 0:
        print(f"  WARNING   : {n_coll} overlapping vertices in B were skipped (A kept); increase --x-offset to avoid collisions.")
    print(f"  Output    : {out_dir}")
    print(f"              shape={V_out.shape}, valid={int(V_out.sum()):,}, area={area_cm2:.2f} cm^2")
    print(f"  Tweak cmd : python \"{Path(__file__).resolve()}\" \"{dirA}\" \"{dirB}\" \"{out_dir}\" --z-offset {z_off} --x-offset {x_off} --overwrite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
