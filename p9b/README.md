# PHerc0009B Multi-Sheet Unwrapping Suite (`p9b`)

This bundle contains the complete, self-contained WSM v3 multi-sheet unwrapping pipeline, helper modules, Base Studio 2x2 evaluation tools, and the 7 finalized, zero-hole, Exact-PSD-SLIM-flattened `tifxyz` sheets (`k = -03 .. +03`) for **PHerc0009B**.

---

## 1. Bundle Contents

- `README_P9B.md` — this guide for future agents.
- `tools/`
  - `run_p9b_full_fragment_v3_infer.py` — precomputes `192^3` WSM v3 (`AtlasV9Model`) cubes (`96^3` half-res `.bin` tiles) across the entire PHerc0009B papyrus fragment (`20,737` cubes) with RAM-only S3 streaming (zero CT disk bloat).
  - `run_p9b_scale_inv_bp_pipeline.py` — **flagship permanent multi-sheet extractor**:
    1. **Single-pass Scale-Invariant Same-Sheet-Shift Slab** (`build_scale_invariant_slab`): computes cosine-taper-blended `band(r, c, s)`, C1-integrated `Phi_int`, and the exact scale-invariant same-sheet edge shift:
       $$\Delta s_{\text{same-sheet}}(u \to v;\; s) = \frac{\sum_C w_C\,\text{sgn}_C\big(\phi_C(u, s) - \phi_C(v, s)\big)}{\sum_C w_C\,\text{sgn}_C\,\frac{\partial\phi_C}{\partial s}}$$
       This cancels **both** arbitrary per-cube phase offsets/half-integer slips (no global cube sync required) **and** `0.3–0.5x` half-frequency `phi` aliasing in tightly compressed (`8–12 vx` pitch) `-Y` regions.
    2. **Coarse-to-Fine 2D Min-Sum Belief Propagation** (`solve_coarse_to_fine_2d_bp`): 60 iterations at 2x coarsening for global loop closure across the full sheet, followed by 40 full-resolution iterations with exact space- and depth-varying tangent shifts + aliasing-immune `band` + valley separation + anti-skip prior.
    3. **2-Stage Bidirectional Multi-Hop Exact Global `s-t` Min-Cut** (`unswitch_recessed_strips_exact_mincut`): barrier-free `1, 2, 3, 5, 7`-hop (`~20..140 vx`, all inside single `192^3` cubes) exact max-flow solver with strict `3-hop` non-regression gating and harmonic seam smoothing:
       - Stage 1 (`right_interior` pin): lifts interior pinch-out recesses (where an intermediate sheet physically pinches out and recursive stepping pushes `S_k` down onto `S_{k+1}`).
       - Stage 2 (`interior_core` pin, both `+1` and `-1`): frees all 4 outer edges (left, right, top, bottom) to eliminate WSM v3 edge recesses/bumps.
    4. **Zero-Hole Exterior-Only Air Trim + Exact PSD SLIM Flattening** (`apply_exact_psd_slim`): trims only exterior physical air via border flood-fill (`interior_holes == 0`), flattens via `exact_psd_lscm_slim` + rigid 2D Procrustes alignment + `rasterize_preserve_edges` (`~99.5%` area preserved, `~0.4 deg` median shear, `0` flipped quads), and runs a **phase-safe post-SLIM normal ridge re-projection** (`|phi - round(phi)| < 0.22`, `|ds| <= 1.0 vx`) to remove curved-triangle chord sag.
    5. **Mandatory Dual Switch Audit Gate** (`audit_1hop_and_3hop`): verifies both `1-hop HB >= 0.45` and `3-hop HB >= 0.55` before saving every sheet.
  - `run_p9b_extract_all_sheets.py` — defines `CompactFastV3Bank` (memory-lean `2.65 MB/tile` `float16 + uint8` LRU bank with 64x-faster subsampled circular ridge phase locking), `assign_best_cubes_vectorized`, and `fast_single_cube_edge_audit`.
  - `run_p9b_stage3_snap.py` — defines `compute_smooth_grid_normals` and `verify_raw_single_cube_edges`.
  - `run_p9b_fix_right_and_slim.py` — defines `_triangle_area_cm2` and SLIM verification utilities.
  - `run_p9b_pm3_studio_delivery.py` & `run_studio_2x2_tasks12.py` — Zarr assembly (with symlinked `/dev/shm` local CT cache), `force_forward=True` Base Studio inference, standard 4-panel 2x2 figure rendering (`raw | p1->p99.5 | a70 over CT | raw CT 8-depth max`), standalone `p1_p995`, and comparison contact strip.
  - `run_p9b_v5_perfect_and_propagate.py` — bidirectional propagation & surgical local-BP driver (fixes local POIs on `k=+00` and `k=-03`, propagates `+00 -> +01..+03` and `-03 -> -02`, builds guarded `-01`, and audits 7-sheet inter-sheet clearance).
  - `run_p9b_stage5_single_seed_perfect.py` & `run_p9b_v3_manualfix_and_right_push.py` — provenance tools used to perfect the base sheet `S_0`.
- `sheets_pm3_perfect/`
  - `p9b_k-03/` through `p9b_k+03/` — all 7 finalized VC3D `tifxyz` meshes (`x.tif`, `y.tif`, `z.tif`, `meta.json`).
  - `manifest_pm3_v2.json` — full quantitative audit metrics for all 7 sheets.

---

## 2. Environment & Important Quirks

1. **Python environments**:
   - **WSM v3 / BP / SLIM / Studio GPU inference**: Always invoke with:
     ```bash
     OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
     /HercUeNet/HercUeNet/.venv-studio/bin/python -u <script.py>
     ```
     Setting `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` prevents OpenBLAS from spawning 128 threads and blowing up RAM/latency during tile loading. Setting `PYTHONPATH` avoids an intermittent RunPod NFS `stat` miss on `site-packages`.
   - **Zarr assembly (`assemble_test_segments.py` / `run_p9b_pm3_studio_delivery.py`)**: Run with system `python3` (which has `cv2` + `zarr v2`); Studio inference automatically shells out to `.venv-studio/bin/python`.
2. **Required `fiber-sheet` base modules**:
   - Tools expect `/HercUeNet/fiber-sheet/tools/atlas_grow` on `sys.path` (providing `common.py`, `flatten_exact_slim.py`, `v3_levelset_cylinder.py`, and vendor `villa`/`atlas-mini-h` installed via `setup_atlas_deps.py`).
3. **PHerc0009B volume & coordinate conventions**:
   - S3 OME-Zarr: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr` (`shape = (9598, 7837, 7837)` ZYX, raw uncompressed `128^3` `uint8`, `8.64 um`).
   - Grid orientation: rows `r` run along `+Z`, cols `c` run along `-X`, sheets stack along `Y`. Clean non-flipped quads have `cross(dP/dr, dP/dc)[:, 1] < 0`; `compute_smooth_grid_normals` orients normals toward `+Y`.
   - Full papyrus fragment bbox (excluding top/bottom scanner endcaps at `Z < 1376` and `Z > 8352`): `Z = [1376..8352]`, `Y = [3104..5104]`, `X = [1024..7424]` (`~100+` sheets total, `k in [-77 .. +22]`).
4. **WSM v3 tile format (`v3_{z0}_{y0}_{x0}.bin`)**:
   - `2.65 MB/tile`: `96^3` `float16` (`base_96 + phasor_delta_96`) + `96^3` `uint8` (`avg_pool3d(sigmoid(band), 2) * 255`), `side = 192`, `stride = 128`, world coord of half-res index `i` is `c0 + 2*i + 0.5`.
5. **Base Studio depth order**:
   - All PHerc0009B sheets are parallel and share `S_0`'s verified recto `FORWARD` depth order (`z[5:21]`, `peak_z = 13`). Always pass `force_forward=True` when running `run_one()` on PHerc0009B sheets so symmetric inter-sheet air gaps never trigger a false `REVERSED` flip.

---

## 3. Step-by-Step Usage for Future Agents

### Step A — Precompute WSM v3 Cubes (already cached at `/HercUeNet/p9b_work/v3_tiles/`)
```bash
PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
/HercUeNet/HercUeNet/.venv-studio/bin/python -u tools/run_p9b_full_fragment_v3_infer.py
```

### Step B — Extract & SLIM-Flatten Sheets (`k = k_min .. k_max`)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
/HercUeNet/HercUeNet/.venv-studio/bin/python -u tools/run_p9b_scale_inv_bp_pipeline.py \
  --k-min -3 --k-max 3
```
- **Extending deeper (e.g., `--k-min -20 --k-max 15`)**: Just widen `--k-min` / `--k-max`. Because every sheet is Exact-PSD-SLIM-flattened and audited with `1-hop` and `3-hop` switch gates before stepping to the next sheet, watch `hb3_sw_pct` (`target <= 2.0%`), `interior_holes == 0`, `flipped_quads == 0`, and `crossings == 0`.
- **Important lesson for edge sheets (`|k| > 10`)**: Outer edge sheets physically snap off into smaller fragments. `extract_next_sheet_scale_inv_bp` trims exterior air automatically via border flood-fill, and `_run_single_mincut_pass` automatically pins only the verified switch-free central core so all 4 edges remain free to un-recess. For very small outer sheets (`< 2,000` verts), adjust `min_cc_verts` or stop when valid verts drop below `250`.

### Step C — Assemble Zarrs & Generate Base Studio 2x2 Figures
```bash
python3 -u tools/run_p9b_pm3_studio_delivery.py --ks -3 -2 -1 0 1 2 3
```
- Automatically symlinks cached raw CT chunks from `/HercUeNet/p9b_work/ct_cache/*.bin` into `/dev/shm/p9b_pm3_raw_cache/*.raw` (cleaned up on exit) for ~40s/sheet assembly.
- Writes all standard 2x2 PNGs directly into `/HercUeNet/HercUeNet/output/p9b_pm3_2x2/` plus standalone `p1_p995/` renders, `p9b_pm3_contact_strip.png`, and `pm3_studio_summary.json`.

---

## 4. Verified Metrics of the 7 Bundled `tifxyz` Sheets (`k = -03 .. +03`)

| Sheet | Shape | Valid Verts | Area (cm^2) | Holes / Flips / Cross | SLIM Shear `p50` | `1-hop HB >= 0.45` | `3-hop HB >= 0.55` | Edge `band_p50` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `p9b_k-03` | `338 x 305` | `85,839` | `25.34` | `0 / 0 / 0` | `0.36 deg` | `0.166%` (`235`) | `0.97%` (`1,298`) | `0.656` |
| `p9b_k-02` | `337 x 305` | `85,751` | `25.28` | `0 / 0 / 0` | `0.37 deg` | `0.114%` (`147`) | `0.71%` (`831`) | `0.540` |
| `p9b_k-01` | `342 x 311` | `87,656` | `25.84` | `0 / 0 / 0` | `0.40 deg` | `0.187%` (`253`) | `0.82%` (`1,020`) | `0.592` |
| `p9b_k+00` | `342 x 311` | `87,923` | `26.02` | `0 / 0 / 0` | `0.41 deg` | `0.331%` (`498`) | `1.53%` (`2,226`) | `0.648` |
| `p9b_k+01` | `342 x 312` | `87,823` | `25.89` | `0 / 0 / 0` | `0.42 deg` | `0.127%` (`188`) | `0.60%` (`836`) | `0.647` |
| `p9b_k+02` | `339 x 311` | `87,409` | `25.78` | `0 / 0 / 0` | `0.41 deg` | `0.104%` (`139`) | `0.74%` (`915`) | `0.609` |
| `p9b_k+03` | `336 x 311` | `87,183` | `25.71` | `0 / 0 / 0` | `0.41 deg` | `0.131%` (`191`) | `1.08%` (`1,474`) | `0.643` |
