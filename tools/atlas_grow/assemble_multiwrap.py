"""Step 4: Assemble Propagated 5-vx Concentric Wraps into Individual & Unified VC3D `tifxyz` Sheets.

Combines one or more propagated wall directories (e.g. `--wall-dirs back_mw front_mw`, each produced
by `propagate_wraps.py` containing `wrap_k{±}_5vx.npz`) and an optional `--top-dir` across `--offsets`
into:
  1. Individual single-wrap 360-deg VC3D sheets (`<out-dir>/<name>_wrap1..N`)
  2. One unified multi-wrap VC3D sheet (`<out-dir>/<name>`)
  3. Pairwise inter-wrap separation audit & optional multi-height oval verification PNG!
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from common import load_tifxyz, write_tifxyz


def compute_physical_panel_offset(
    Xa: np.ndarray, Va: np.ndarray, Xb: np.ndarray, Vb: np.ndarray, min_gap_cols: int = 2
) -> int:
    """Compute integer column offset placing panel B right of panel A at their true 1:1 3D physical distance (`d3/20`)."""
    H = min(Va.shape[0], Vb.shape[0])
    req_offs = []
    min_non_coll = 0
    for r in range(H):
        ca = np.where(Va[r])[0]
        cb = np.where(Vb[r])[0]
        if len(ca) and len(cb):
            c_ar, c_bl = int(ca[-1]), int(cb[0])
            min_non_coll = max(min_non_coll, c_ar - c_bl + min_gap_cols + 1)
            if len(ca) >= 20 and len(cb) >= 20:
                d3 = float(np.linalg.norm(Xb[r, c_bl] - Xa[r, c_ar]))
                if d3 < 280.0:
                    req_offs.append(c_ar - c_bl + d3 / 20.0)
    phys_off = int(round(float(np.median(req_offs)))) if req_offs else min_non_coll
    off = max(phys_off, min_non_coll)
    print(f"  [physical-gap] phys_med={phys_off}, min_nocoll={min_non_coll} -> offset={off} cols", flush=True)
    return off


def load_5vx_clean(path: Path, z_min: float | None = None, z_max: float | None = None, min_comp: int = 64) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    P = d["pts_zyx"].astype(np.float64)
    V = d["valid"].astype(bool)
    if z_min is not None:
        V &= P[..., 0] >= z_min
    if z_max is not None:
        V &= P[..., 0] <= z_max
    if min_comp > 0:
        lbl, nc = nd.label(V)
        if nc > 1:
            sz = np.bincount(lbl.ravel())[1:]
            V = np.isin(lbl, [i + 1 for i, s in enumerate(sz) if s >= min_comp])
    return P, V


def to_coarse_xyz(P5: np.ndarray, V5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Pc = P5[::4, ::4]; Vc = V5[::4, ::4]
    return np.where(Vc[..., None], Pc[..., ::-1], np.nan), Vc


def align_row_offset(X_ref: np.ndarray, V_ref: np.ndarray, X_other: np.ndarray, V_other: np.ndarray) -> int:
    """Compute integer coarse row offset so `X_other` matches `X_ref`'s median Z band."""
    z_shared = float(np.median(X_ref[V_ref, 2]))
    def z_row(X, V):
        rs = np.where(V & (np.abs(X[..., 2] - z_shared) < 250))[0]
        return float(np.median(rs)) if len(rs) else float(V.shape[0] // 2)
    return int(round(z_row(X_ref, V_ref) - z_row(X_other, V_other)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble multi-wrap 5-vx outputs (or tifxyz panels) into VC3D tifxyz sheets.")
    ap.add_argument("--wall-dirs", nargs="+", default=None, help="One or more directories from propagate_wraps.py in left-to-right spiral order (e.g. back_mw front_mw)")
    ap.add_argument("--tifxyz-panels", nargs="+", default=None, help="Alternative: assemble existing 20-vx tifxyz wrap folders directly in left-to-right spiral order")
    ap.add_argument("--top-dir", default=None, help="Optional upper-cap directory from propagate_wraps.py")
    ap.add_argument("--offsets", type=int, nargs="+", default=[-2, -1, 0, 1], help="Wrap offsets to assemble in order (default: -2 -1 0 1)")
    ap.add_argument("--out-dir", required=True, help="Parent VC3D patches directory for outputs")
    ap.add_argument("--name", default="mw_master", help="Base name for unified multi-wrap sheet (and <name>_wrap1..N)")
    ap.add_argument("--wall-gap", type=int, default=2, help="Empty column gap between walls within a wrap (default: 2)")
    ap.add_argument("--wrap-gap", type=int, default=3, help="Empty column gap between consecutive wraps (default: 3; ignored when --physical-gap is set)")
    ap.add_argument("--physical-gap", action="store_true", help="Space consecutive wraps at their exact 1:1 3D physical gap distance (d3 / 20 cols, zero collisions)")
    ap.add_argument("--z-min", type=float, default=None, help="Optional lower Z filter (voxels)")
    ap.add_argument("--z-max", type=float, default=None, help="Optional upper Z filter (voxels)")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Voxel size in um for area_cm2 metadata")
    ap.add_argument("--oval-png", default=None, help="Optional output path for multi-height 4-wrap oval audit PNG")
    ap.add_argument("--no-individual", action="store_true", help="Skip writing individual <name>_wrap1..N sheets")
    args = ap.parse_args()

    out_root = Path(args.out_dir).expanduser().resolve()

    if args.tifxyz_panels:
        panels = [load_tifxyz(p)[:2] for p in args.tifxyz_panels]
        H_max = max(v.shape[0] for _, v in panels)
        offs = [0]
        for i in range(1, len(panels)):
            Xa, Va = panels[i - 1]
            Xb, Vb = panels[i]
            if args.physical_gap:
                offs.append(offs[-1] + compute_physical_panel_offset(Xa, Va, Xb, Vb, min_gap_cols=max(1, args.wrap_gap - 1)))
            else:
                offs.append(offs[-1] + Va.shape[1] + args.wrap_gap)
        W_tot = max(o + v.shape[1] for o, (_, v) in zip(offs, panels))
        X_all = np.full((H_max, W_tot, 3), np.nan, dtype=np.float64)
        V_all = np.zeros((H_max, W_tot), dtype=bool)
        G_all = np.zeros((H_max, W_tot), dtype=np.uint16)
        for pi, (off, (Xp, Vp)) in enumerate(zip(offs, panels)):
            hp, wp = Vp.shape
            sub_x = X_all[:hp, off : off + wp]
            sub_v = V_all[:hp, off : off + wp]
            sub_g = G_all[:hp, off : off + wp]
            sub_x[Vp] = Xp[Vp]
            sub_v[Vp] = True
            sub_g[Vp] = pi + 1
        ar = np.where(V_all.any(axis=1))[0]
        ac = np.where(V_all.any(axis=0))[0]
        write_tifxyz(
            X_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
            V_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
            out_root / args.name,
            gen=G_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
            voxel_um=args.voxel_um,
        )
        return

    if not args.wall_dirs:
        raise SystemExit("ERROR: Provide either `--wall-dirs` or `--tifxyz-panels`.")

    ks = list(args.offsets)
    wall_dirs = [Path(p).expanduser().resolve() for p in args.wall_dirs]
    top_dir = Path(args.top_dir).expanduser().resolve() if args.top_dir else None

    # Load all walls (and optional top cap)
    walls = []
    for wd in wall_dirs:
        wdict = {}
        for k in ks:
            f = wd / f"wrap_k{k:+d}_5vx.npz"
            if not f.is_file():
                raise FileNotFoundError(f"Missing expected wrap archive: {f}")
            wdict[k] = load_5vx_clean(f, z_min=args.z_min, z_max=args.z_max)
        walls.append((wd.name, wdict))

    top_dict = None
    if top_dir is not None:
        top_dict = {k: load_5vx_clean(top_dir / f"wrap_k{k:+d}_5vx.npz", z_min=args.z_min, z_max=args.z_max) for k in ks}

    # 1. Print non-crossing separation audit
    print("=== MULTI-WRAP SEPARATION & COVERAGE AUDIT ===", flush=True)
    audit_groups = list(walls) + ([("top", top_dict)] if top_dict is not None else [])
    for gname, gdict in audit_groups:
        print(f"\n[{gname}]")
        for k in ks:
            P, V = gdict[k]
            zs = P[V, 0] if V.any() else np.array([0.0])
            print(f"  wrap k={k:+d}: 5-vx={int(V.sum()):7,}, coarse≈{int(V[::4, ::4].sum()):6,}, Z=[{zs.min():.0f}..{zs.max():.0f}]")
        for ka, kb in zip(ks[:-1], ks[1:]):
            Pa, Va = gdict[ka]; Pb, Vb = gdict[kb]
            m = Va & Vb
            if m.any():
                dd = np.linalg.norm(Pb[m] - Pa[m], axis=-1)
                print(f"  sep ({ka:+d},{kb:+d}): shared={int(m.sum()):7,} | p5/med/p95={np.percentile(dd,5):.1f}/{np.median(dd):.1f}/{np.percentile(dd,95):.1f} vx | <5vx: {(dd<5).mean()*100:.2f}%")

    # 2. Compute union coarse bounding boxes and Z-row alignment relative to wall 0 on k=0 (or ks[0])
    ref_k = 0 if 0 in ks else ks[0]

    def union_bbox(gdict):
        u = np.zeros_like(gdict[ref_k][1][::4, ::4])
        for k in ks:
            u |= gdict[k][1][::4, ::4]
        rs, cs = np.where(u)
        return int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1

    wall_boxes = [union_bbox(wd) for _, wd in walls]
    ref_X0, ref_V0 = to_coarse_xyz(*walls[0][1][ref_k])
    r0, r1, c0, c1 = wall_boxes[0]
    ref_X0, ref_V0 = ref_X0[r0:r1, c0:c1], ref_V0[r0:r1, c0:c1]

    row_offs = [0]
    for wi in range(1, len(walls)):
        Xw, Vw = to_coarse_xyz(*walls[wi][1][ref_k])
        br0, br1, bc0, bc1 = wall_boxes[wi]
        row_offs.append(align_row_offset(ref_X0, ref_V0, Xw[br0:br1, bc0:bc1], Vw[br0:br1, bc0:bc1]))

    top_box = union_bbox(top_dict) if top_dict is not None else None
    Ht = (top_box[1] - top_box[0]) if top_box is not None else 0
    Wt = (top_box[3] - top_box[2]) if top_box is not None else 0
    top_pad = (Ht + 4) if top_box is not None else 0

    body_r0 = top_pad + max(0, -min(row_offs))
    wall_Hs = [b[1] - b[0] for b in wall_boxes]
    wall_Ws = [b[3] - b[2] for b in wall_boxes]
    H_tot = max(body_r0 + ro + h for ro, h in zip(row_offs, wall_Hs))
    W_wrap = sum(wall_Ws) + args.wall_gap * max(0, len(walls) - 1)
    c_top = max(0, (W_wrap - Wt) // 2)

    # 3. Assemble individual wraps + unified multi-wrap sheet
    W_all = len(ks) * W_wrap + max(0, len(ks) - 1) * args.wrap_gap
    X_all = np.full((H_tot, W_all, 3), np.nan, dtype=np.float64)
    V_all = np.zeros((H_tot, W_all), dtype=bool)
    G_all = np.zeros((H_tot, W_all), dtype=np.uint16)

    for wi, k in enumerate(ks):
        Xw = np.full((H_tot, W_wrap, 3), np.nan, dtype=np.float64)
        Vw = np.zeros((H_tot, W_wrap), dtype=bool)
        c_cur = 0
        for (_, wdict), (br0, br1, bc0, bc1), ro, h_, w_ in zip(walls, wall_boxes, row_offs, wall_Hs, wall_Ws):
            Xc, Vc = to_coarse_xyz(*wdict[k])
            Xw[body_r0 + ro : body_r0 + ro + h_, c_cur : c_cur + w_] = Xc[br0:br1, bc0:bc1]
            Vw[body_r0 + ro : body_r0 + ro + h_, c_cur : c_cur + w_] = Vc[br0:br1, bc0:bc1]
            c_cur += w_ + args.wall_gap
        if top_dict is not None and top_box is not None:
            tr0, tr1, tc0, tc1 = top_box
            Xt, Vt = to_coarse_xyz(*top_dict[k])
            Xw[0:Ht, c_top : c_top + Wt] = Xt[tr0:tr1, tc0:tc1]
            Vw[0:Ht, c_top : c_top + Wt] = Vt[tr0:tr1, tc0:tc1]

        if not args.no_individual and Vw.any():
            ar = np.where(Vw.any(axis=1))[0]; ac = np.where(Vw.any(axis=0))[0]
            write_tifxyz(
                Xw[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
                Vw[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1],
                out_root / f"{args.name}_wrap{wi + 1}",
                voxel_um=args.voxel_um,
            )

        c_off = wi * (W_wrap + args.wrap_gap)
        X_all[:, c_off : c_off + W_wrap] = Xw
        V_all[:, c_off : c_off + W_wrap] = Vw
        G_all[:, c_off : c_off + W_wrap] = np.where(Vw, wi + 1, 0).astype(np.uint16)

    ar = np.where(V_all.any(axis=1))[0]; ac = np.where(V_all.any(axis=0))[0]
    X_all = X_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    V_all = V_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    G_all = G_all[ar[0] : ar[-1] + 1, ac[0] : ac[-1] + 1]
    write_tifxyz(X_all, V_all, out_root / args.name, gen=G_all, voxel_um=args.voxel_um)

    # Geometry stats
    q = V_all[:-1, :-1] & V_all[1:, :-1] & V_all[:-1, 1:] & V_all[1:, 1:]
    er = X_all[1:, :-1] - X_all[:-1, :-1]; ec = X_all[:-1, 1:] - X_all[:-1, :-1]
    lr = np.linalg.norm(er, axis=-1); lc = np.linalg.norm(ec, axis=-1)
    qok = q & (lr < 45) & (lc < 45) & (lr > 1) & (lc > 1)
    if qok.any():
        sh = np.degrees(np.arcsin(np.clip(np.abs((er[qok] * ec[qok]).sum(-1)) / (lr[qok] * lc[qok]), 0, 1)))
        rat = lr[qok] / lc[qok]
        print(f"Unified {args.name}: shear med={np.median(sh):.2f} deg (p90={np.percentile(sh,90):.2f}) | aspect={np.percentile(rat,5):.2f}/{np.median(rat):.2f}/{np.percentile(rat,95):.2f}")

    # Optional multi-height oval PNG
    if args.oval_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        zs = X_all[V_all, 2]
        z_levels = np.linspace(float(np.percentile(zs, 8)), float(np.percentile(zs, 92)), 4).astype(int)
        palette = ["deepskyblue", "lime", "gold", "magenta", "orange", "cyan"]
        fig, axes = plt.subplots(1, 4, figsize=(24, 7), dpi=105)
        for ax, z_sl in zip(axes, z_levels):
            for wi, k in enumerate(ks):
                pts_k = np.concatenate([gdict[k][0][gdict[k][1]] for _, gdict in audit_groups], axis=0)
                m = np.abs(pts_k[:, 0] - z_sl) < 6.0
                if m.any():
                    ax.scatter(pts_k[m, 2], pts_k[m, 1], s=4, c=palette[wi % len(palette)], alpha=0.85, label=f"k={k:+d} ({int(m.sum())})")
            ax.invert_yaxis(); ax.set_aspect("equal"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
            ax.set_title(f"XY Oval Z={z_sl}")
        fig.suptitle(f"{args.name} — Multi-Wrap Cross-Sections", fontsize=13)
        fig.savefig(args.oval_png, dpi=105, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved oval audit PNG: {args.oval_png}", flush=True)


if __name__ == "__main__":
    main()
