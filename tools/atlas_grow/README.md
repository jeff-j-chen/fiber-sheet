# `atlas_grow`: Multi-Wrap Sheet Growth with `AtlasSurfaceModel`

Portable 4-stage pipeline for growing clean, switch-free, multi-wrap VC3D (`tifxyz`) surfaces directly from raw CT volumes using the Vesuvius Challenge **`AtlasSurfaceModel`** winding-surface model (`atlas_surface/patch_grow.py` + multi-sheet `decode_windings()`).

```
 Seed point (or existing tifxyz)
       │
       ▼  1. grow_single_wrap.py      (native grow_surface_from_seed @ 5.0 vx + CT fiber seed align)
 5-vx master wrap (.npz)
       │
       ▼  2. polish_wrap.py           (optional: Z-clip, native decode_windings hole patch, on-surface un-slant)
 Clean 5-vx master wrap (.npz)
       │
       ▼  3. propagate_wraps.py       (batched multi-sheet decode_windings with _CrossSheetAttnBlock)
 Concentric sibling wraps (k = -2, -1, 0, +1)
       │
       ▼  4. assemble_multiwrap.py    (individual 360° wrap tifxyz + unified multi-wrap VC3D tifxyz + audit)
 VC3D tifxyz sheets
```

---

## 1. Setup

### Python packages

Install the repository dependencies (with a CUDA PyTorch wheel matching your GPU):

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -r requirements.txt
```

### External winding-surface model repositories

`AtlasSurfaceModel` relies on two upstream Vesuvius Challenge repositories:
1. **`ScrollPrize/villa`** (`vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/`)
2. **`Qualzz/atlas-mini-h`** (`villa/dinovol` backbone)

Run the included setup helper to clone both into `tools/atlas_grow/vendor/` (git-ignored) and verify your Python/CUDA environment:

```bash
python tools/atlas_grow/setup_atlas_deps.py
```

If you already have local checkouts of these repositories, you can skip cloning and point to them via environment variables (or `--vesuvius-src` / `--dinovol-src` CLI flags):

```bash
export ATLAS_VESUVIUS_SRC="/path/to/villa/vesuvius/src"
export ATLAS_DINOVOL_SRC="/path/to/atlas-mini-h/villa/dinovol"
```

### Model weights

This repository does not redistribute model weights. Obtain an `AtlasSurfaceModel` joint checkpoint (such as `atlas_joint_192_v4_step9000.pt`) and either pass `--checkpoint /path/to/ckpt.pt` or set:

```bash
export ATLAS_CHECKPOINT="/path/to/atlas_joint_192_v4_step9000.pt"
```

Verify everything is wired up:

```bash
python tools/atlas_grow/setup_atlas_deps.py --skip-clone
```

---

## 2. End-to-End Usage

All scripts accept standard **Zarr** volumes (local or remote HTTP/S3 URLs, auto-selecting level `0` on OME-Zarr groups) as well as raw uncompressed `128³` uint8 chunk directories.

> **Laptop / external USB drive tip:** Pass `--ct-cache /tmp/ct_cache --io-sleep 0.06 --rest 0.65 --max-temp 74` to cache chunks on local NVMe and cap GPU temperatures. On a cooled desktop/server with local NVMe Zarr, omit those flags for full speed.

### Step 1 — Grow a clean single master wrap (`grow_single_wrap.py`)

Seed directly from a clean interior point on an existing VC3D `tifxyz` sheet (read-only — never modifies the input sheet):

```bash
python tools/atlas_grow/grow_single_wrap.py \
  --ct /path/to/ct_l0.zarr \
  --from-tifxyz /path/to/patches/existing_sheet \
  --seed-rc 105 260 \
  --out-tifxyz /path/to/patches/master_front \
  --save-npz work/master_front_5vx.npz \
  --preview work/master_front_preview.png \
  --stride 18 --rr 50 --rc 24 --max-tiles 3500
```

You can also seed by nearest world coordinate (`--near-xyz X Y Z` with `--from-tifxyz`) or explicit vectors (`--seed-xyz X Y Z --seed-tu-zyx ... --seed-tv-zyx ...`).

If a flattened scroll has sharp physical cracks or ~150° oval corner creases where a single seed stops cleanly (e.g. front wall vs back wall), run `grow_single_wrap.py` once per wall (matching the outward normal convention `tu × tv` so `+normal` points the same radial way on every wall).

### Step 2 — Polish master wrap pieces (`polish_wrap.py`, optional)

Clip out-of-volume edge streaks, patch any enclosed interior holes with native `decode_windings()`, or straighten a tilted lobe purely on-surface (zero normal drift):

```bash
# Example: patch interior holes + un-slant a bottom lobe below 5-vx row 835
python tools/atlas_grow/polish_wrap.py \
  --ct /path/to/ct_l0.zarr \
  --in-npz work/master_back_5vx.npz \
  --out-npz work/clean_back_5vx.npz \
  --out-tifxyz /path/to/patches/clean_back \
  --patch-holes \
  --unslant --split-row 835 --unslant-side below
```

### Step 3 — Propagate concentric sibling wraps (`propagate_wraps.py`)

Decode multiple concentric wraps (e.g. `-2, -1, 0, +1` along `+normal`) simultaneously per tile using `AtlasSurfaceModel.decode_windings()` (`_CrossSheetAttnBlock`) with pairwise non-crossing guards across all wraps:

```bash
python tools/atlas_grow/propagate_wraps.py \
  --ct /path/to/ct_l0.zarr \
  --master-npz work/clean_front_5vx.npz \
  --offsets -2 -1 0 1 \
  --stride 18 \
  --save-dir work/mw_front

python tools/atlas_grow/propagate_wraps.py \
  --ct /path/to/ct_l0.zarr \
  --master-npz work/clean_back_5vx.npz \
  --offsets -2 -1 0 1 \
  --stride 18 \
  --save-dir work/mw_back
```

### Step 4 — Assemble into VC3D `tifxyz` sheets (`assemble_multiwrap.py`)

Combine one or more propagated walls (plus an optional `--top-dir`) in left-to-right spiral order into both individual single-wrap sheets (`mw_master_wrap1..4`) and one unified multi-wrap sheet (`mw_master`), printing a pairwise inter-wrap separation audit:

```bash
python tools/atlas_grow/assemble_multiwrap.py \
  --wall-dirs work/mw_back work/mw_front \
  --offsets -2 -1 0 1 \
  --out-dir /path/to/patches \
  --name my_scroll_mw_master \
  --voxel-um 9.362 \
  --oval-png work/mw_master_ovals.png
```

---

## 3. Additional Surgical Repair & Extension Tools

### Exact PSD LSCM + Symmetric Dirichlet Flattening (`flatten_exact_slim.py`)

Fixes local slanting, shear, or warped bays without losing edge voxels (`s1/s2 ~ 1.015`, `0` flipped triangles, two-pass boundary-preserving barycentric rasterization):

```bash
# Surgical sub-bay flattening (outside 100% frozen, automatic 0.0 deg CT fiber lock + seamless reattach):
python tools/atlas_grow/flatten_exact_slim.py \
  --in-tifxyz patches/my_sheet --out-tifxyz patches/my_sheet_clean \
  --row-range 364 448 --col-range 0 112 --freeze-outside \
  --ct https://.../volume.zarr/0 --ct-cache /tmp/ct_cache --resnap
```

### Guided Geodesic S-Curve, Hockey-Stick & Jaw Gap Sealer + Graft (`seal_gaps_geodesic.py`)

Three surgical repair modes (untouched vertices remain 100% bit-for-bit frozen):
- `--mode atlas-scurve`: Lazy NVMe-cached bank of local `192³` native `AtlasSurfaceModel` cubes (`2-vx` fp16) + 3D corridor Dijkstra with sign-invariant tangent-lock `dot(step_hat, n_atlas)²` and 2-pass cross-column coherence (follows `90°–180°` S-curves & hairpins without wrap-jumping).
- `--mode geodesic-shelf`: Fast 2D `(s, z)` bright-shelf Dijkstra with CT + Atlas lock and cross-column coherence (ideal for hockey-stick canyons, slits, and jaw/buckle gaps).
- `--mode graft`: Replaces a switched island with a verified parallel sibling wrap aligned via 3D `(r_off, c_off)` matching + purely on-surface CT fiber un-slanting.

```bash
python tools/atlas_grow/seal_gaps_geodesic.py \
  --mode atlas-scurve --ct https://.../volume.zarr/0 --ct-cache /tmp/ct_cache \
  --in-tifxyz patches/my_sheet --out-tifxyz patches/my_sheet_sealed \
  --row-range 140 246 --col-range 108 206
```

### High-Confidence Native Atlas Edge Extender (`extend_edges.py`)

Extends internal & external edges (and bridges continuous inter-wrap gaps) on any single-wrap or multi-wrap VC3D `tifxyz` sheet with strict same-wrap winding/embedding locks, global `_SelfOverlapIndex` across all wraps, vertical fiber-direction frame locking, and a surgical coarse-edge crease guard:

```bash
python tools/atlas_grow/extend_edges.py \
  --ct https://.../volume.zarr/0 --ct-cache /tmp/ct_cache \
  --in-tifxyz patches/mega_3wraps --out-tifxyz patches/mega_3wraps_ext \
  --max-tiles 420 --stride 12 --rest 0.35 --max-temp 73
```

---

## 4. Files in This Folder

| File | Role |
|---|---|
| `setup_atlas_deps.py` | Clones `ScrollPrize/villa` + `Qualzz/atlas-mini-h` into `vendor/` and validates PyTorch/CUDA/checkpoint |
| `common.py` | Portable parallel Zarr / direct HTTP-S3 raw-chunk CT volume reader (12-thread NVMe-cached + background cube prefetch), `channels_last_3d` + optional `--compile` model loader, 3-tier `EncodedCubeCache` (GPU-int8 VRAM + host-RAM + raw binary NVMe) with GPU-side point sampling, CT fiber alignment & frame locking, 5-vx upsampler, flat pinhole sealer, vectorized CT centerline re-snap, standalone VC3D `tifxyz` I/O |
| `grow_single_wrap.py` | Step 1: Clean-slate 5-vx master wrap growth via native `grow_surface_from_seed()` with 4-worker CT cube prefetching |
| `polish_wrap.py` | Step 2: Optional Z-clipping, `EncodedCubeCache`-backed native `decode_windings()` hole patching, and purely on-surface CT fiber un-slanting |
| `propagate_wraps.py` | Step 3: Cube-grouped batched multi-sheet `decode_windings()` concentric wrap propagation (`±84 vx` ray supporting up to ±7 wraps in one `encode_cube`, `--master-npz` or `--from-tifxyz`, umbilicus radial normal lock, `--warm-start-fill` greedy set-cover, periodic checkpoint/resume) |
| `assemble_multiwrap.py` | Step 4: Combines walls/wraps or `--tifxyz-panels` into individual + unified VC3D `tifxyz` sheets with `--physical-gap` true 1:1 3D spacing & separation audits |
| `flatten_exact_slim.py` | Vectorized Exact PSD LSCM + Symmetric Dirichlet (SLIM) flattener with 3-corner boundary triangles & edge-preserving rasterization (`< 2s` on 15k verts, zero edge-voxel loss) |
| `seal_gaps_geodesic.py` | Guided Geodesic S-Curve (`atlas-scurve`), Hockey-Stick/Jaw (`geodesic-shelf`), and Parallel-Wrap Graft (`graft`) surgical repair tool |
| `extend_edges.py` | Fast `EncodedCubeCache` + cube-affinity native Atlas internal/external edge extender with ROI/seam isolation, directional growth (`--direction`), global 10-vx `_SelfOverlapIndex`, and fiber-direction frame locking |
| `wrap_and_seal_strip.py` | Full-wrap bidirectional strip extender (orientation-aware single-wrap guard stopping cleanly at 1 wrap offset) + seamless Atlas-guided true-3D-arclength hairpin seam bridge + 4-panel Sobel/XY verification board |
| `expand_vertical_fullwrap.py` | Full-height top-to-bottom 1-wrap vertical grower (v1 `AtlasSurfaceModel`) with hinge-aware + live CT 4-fold crosshatch fiber locks, two-wave adaptive stride, checkpoint/resume, and laptop thermal/I/O throttling |
| `v3_levelset_cylinder.py` | 4-stage **`winding_surface_model_v3`** (Atlas v14 direct integer-phase) global level-set cylinder unwrapper: (1) low-VRAM `187 ms/cube` GPU phase inference (`2.65 MB/cube` bit-exact `96³` cache), (2) corridor-weighted 6-connected exact integer phase synchronization, (3) column-locked exact marching-squares `Φ(x,y,z) = k` continuation (supports single `--target-phi` or multi-wrap `--target-phis -4..+4` + `--zip-out`, zero switches/seams/holes), and (4) Exact PSD SLIM + `0.0°` CT fiber lock + CT centerline polish |
| `v3_geodesic_unwrap.py` | Local-locked 3D geodesic `v3` marcher & on-the-fly lazy GPU `--auto-encode` cube builder (`V3CubeBank`) |
| `v3_sheet_graph_unwrap.py` | **True 3D Manifold Isosurface Unwrapper (recommended flagship):** upstream `ScrollPrize/villa` 3-side per-lamina convex sheet-graph sync (MST → Huber-IRLS → Exact s-t Min-Cut) + overlap-consensus `trust³` inlier-only reconstruction + Core-Filled Solid Half-Space 3D Marching Cubes + exact sub-voxel Newton polish + Direct 3D Triangle-Mesh Exact PSD LSCM + SLIM + `0.0°` CT fiber lock (zero self-folding, zero double-encoding, handles `90°` horizontal shelves / V-bends / sharp hairpins symmetrically in 3D) |
