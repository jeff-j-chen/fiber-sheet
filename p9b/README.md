# PHerc0009B Multi-Sheet Unwrapping Suite (`p9b`, v6 — 21 Perfected Sheets `k = -10 .. +10`)

This bundle contains the complete, self-contained WSM v3 multi-sheet unwrapping pipeline (v6), inter-surface bounds audit & auto-heal module, Base Studio 2x2 evaluation tools, and all **21 finalized, zero-hole, Exact-PSD-SLIM-flattened `tifxyz` sheets (`k = -010 .. +010`, `514.3 cm^2` total)** for **PHerc0009B**.

---

## 1. Bundle Contents

- `README.md` — this comprehensive guide and findings record for future agents.
- `UNPACK.md` — AES-256-CBC PBKDF2 decryption instructions for `p9b_bundle.tar.gz.enc`.
- `tools/` (14 scripts)
  - `run_p9b_full_fragment_v3_infer.py` — precomputes `192^3` WSM v3 (`AtlasV9Model`) cubes (`96^3` half-res `.bin` tiles) across the entire PHerc0009B papyrus fragment (`20,737` cubes) with RAM-only S3 streaming (zero CT disk bloat).
  - `run_p9b_scale_inv_bp_pipeline.py` — **core Scale-Invariant 2D-BP + 3-Pin Guarded Min-Cut + Exact PSD SLIM engine**:
    1. **Single-pass Scale-Invariant Same-Sheet-Shift Slab** (`build_scale_invariant_slab`): computes cosine-taper-blended `band(r, c, s)`, C1-integrated `Phi_int`, and the exact scale-invariant same-sheet edge shift:
       $$\Delta s_{\text{same-sheet}}(u \to v;\; s) = \frac{\sum_C w_C\,\text{sgn}_C\big(\phi_C(u, s) - \phi_C(v, s)\big)}{\sum_C w_C\,\text{sgn}_C\,\frac{\partial\phi_C}{\partial s}}$$
       Cancels **both** arbitrary per-cube phase offsets/half-integer slips (no global cube sync needed) **and** `0.3–0.5x` half-frequency `phi` aliasing in tightly compressed (`8–12 vx` pitch) `-Y` regions.
    2. **Coarse-to-Fine 2D Min-Sum Belief Propagation** (`solve_coarse_to_fine_2d_bp`): 60 iterations at 2x coarsening + 40 full-res iterations with **exact quadratic smoothness** (`lam_l1 = 0.30, lam_q = 0.045, max_jump = 5` — never truncate with Huber!).
    3. **3-Pin Guarded Bidirectional Multi-Hop Exact Global `s-t` Min-Cut** (`unswitch_recessed_strips_exact_mincut`): barrier-free `1, 2, 3, 5, 7`-hop exact max-flow with `X_guard` (`sep >= 4.5 vx` vs `S_prev`) and strict `3-hop` non-regression gating (`aud_try < aud_cur - 0.02`):
       - Stage 1 (`right_interior` `0.68W..0.85W`), Stage 2 (`left_interior` `0.16W..0.34W`), Stage 3 (`interior_core` `0.30W..0.70W`) — **zero columns are permanently pinned across all 3 stages**.
    4. **Zero-Hole Exterior-Only Air Trim + Exact PSD SLIM Flattening** (`apply_exact_psd_slim`): trims exterior air only (`interior_holes == 0`), flattens via `exact_psd_lscm_slim` + rigid 2D Procrustes + `rasterize_preserve_edges` (`~99.5%` area, `0.33–0.41 deg` median shear), applies a **phase-safe post-SLIM normal ridge snap** (`|phi - round(phi)| < 0.22`, `|ds| <= 1.0 vx`, `b0 >= 0.25`) with a **strict 0-flip revert guard** back to `X_pre_snap`.
    5. **Mandatory Dual Switch Audit Gate** (`audit_1hop_and_3hop`): verifies both `1-hop HB >= 0.45` and `3-hop HB >= 0.55`.
  - `p9b_bounds_audit.py` — **Midpoint Unclaimed-Sheet Inter-Surface Bounds Check & Strict Auto-Heal**:
    - Detects **COLLAPSE** (`sep_Y < 4.8 vx`) and **SKIP** (`sep_Y >= 17.0 vx` AND an unclaimed interior papyrus lamina at `t in [0.20, 0.80]` with `band >= 0.42` and valley prominence `>= 0.14`).
    - Zero false positives on `0.3x`-aliased compressed cubes AND zero false positives on wide empty air gaps.
    - Auto-heal (`heal_bounds_pockets`) enforces **strict `3-hop` improvement (`allow_hb3_delta = -0.015`)** so true sheet switches on `S_cur` are healed while physical kollesis/delamination flaps on `S_prev` are never pulled back in.
  - `run_p9b_full_stack_v6.py` — **permanent full-fragment (~100-sheet) zero-drift extractor**:
    - Same-sheet-verified outer-ring expansion (`expand_outer_rings_on_sheet`: requires `|dPhi(extrap, anchor)| < 0.28` AND `band >= 0.44` strictly at `y_off = 0` — never probes `y_offs = +/-12`, preventing overhanging neighbor-sheet grabs past snapped-off edges).
    - Upgraded exterior rim cleanup (`trim_exterior_air_and_keep_main_cc`): exterior-only air flood-fill + outer-3px switched-border sliver trim (`|dPhi_1hop| >= 0.40` or `band < 0.24`) + `3x3` morphological opening (shaves 1–2 px hanging tabs) + strict `binary_fill_holes` (`0` interior holes guaranteed).
    - Atomic per-sheet `stats_v6.json` + merged `manifest_full_v6.json`.
  - `run_p9b_fix_neg458_and_march.py` — surgical fixes (`k=-04` center-top, `k=-05` top-right), clean re-propagation through `-06..-10`, and continuous warm-bank deep marching (`+11..+35`, `-11..-95`).
  - `run_p9b_pm10_studio_v6.py`, `run_p9b_pm3_studio_delivery.py`, `run_studio_2x2_tasks12.py` — Zarr assembly (symlinked `/dev/shm` local CT cache, `force_forward=True`), Base Studio 2x2 rendering (`raw | p1->p99.5 | a70 over CT | raw CT 8-depth max`), standalone `p1_p995/`, and `3x7` contact sheets.
  - `run_p9b_v5_perfect_and_propagate.py` — `localized_scale_inv_bp_patch` (free-edge surgical BP patcher) and `check_cum_dphi_line` (1D cumulative `dPhi` flatness probe).
  - `run_p9b_extract_all_sheets.py`, `run_p9b_stage3_snap.py`, `run_p9b_fix_right_and_slim.py`, `run_p9b_stage5_single_seed_perfect.py`, `run_p9b_v3_manualfix_and_right_push.py` — shared `CompactFastV3Bank`, normal/area/audit helpers, and base-sheet `S_0` provenance.
- `sheets_full_v6/` (inside encrypted archive `p9b_bundle.tar.gz.enc`)
  - `p9b_k-010/` through `p9b_k+010/` — all **21 finalized VC3D `tifxyz` meshes** (`x.tif`, `y.tif`, `z.tif`, `meta.json`, `stats_v6.json`).
  - `manifest_full_v6.json` — full quantitative audit metrics for all 21 sheets.

---

## 2. Key Technical Findings & Hard-Won Lessons (v1 -> v6)

1. **Physical Wedge / Pinch-Out Between `k = -03` and `k = +00`**:
   - Direct lamina peak counting along `Y` proves `k = -03` to `k = +00` spans **3 physical laminae at bottom-right** (`Y=[3736, 3747, 3759]`), **4 at bottom-left/mid**, and **6–7 at top-left** (`Y=[4571..4635]`) because intermediate laminae physically terminate/snap off inside the fragment.
   - **Rule**: Always march strictly **outward** from perfected `k = +03` (`+04 .. +35`) and perfected `k = -03` (`-04 .. -95`). Never try to bridge inward across a pinch-out zone without checking physical peak counts.
2. **Half-Frequency `phi` Aliasing (`0.3–0.5x`) in Compressed `-Y` Cubes**:
   - In compressed `8–12 vx`-pitch cubes, WSM v3 `phi` advances only `0.3–0.5` wraps per physical sheet while `band` (`0.65–0.82`) still resolves every lamina. Never threshold `dPhi <= 0.45` as a "collapse" or use `Phi_int == 1` as a hard step target; use Scale-Invariant Same-Sheet-Shift 2D-BP + physical `sep_Y < 4.8 vx` for collapse detection.
3. **Inter-Surface Bounds Check + Strict `3-hop` Gate (`p9b_bounds_audit.py`)**:
   - A `SKIP` pocket (`sep_Y >= 17 vx` with an unclaimed midpoint lamina `band >= 0.42`, prominence `>= 0.14`) flags true edge/strip switches (e.g., `k=-01` bottom-right `r=[281..302], c=[284..293]`) with zero false positives on compressed cubes or empty wide air gaps.
   - **Crucial**: If `S_prev` has a local kollesis/flap while `S_cur` is already flat, a `SKIP` pocket appears between `S_prev` and `S_cur`. Requiring **strict `3-hop` improvement (`hb3_try <= hb3_cur - 0.015`)** automatically heals true switches on `S_cur` while rejecting kollesis pull-backs!
4. **Right-Edge Overhang & Peninsula Root Cause (Fixed Permanently in v6)**:
   - Probing `y_offs = [-12..+12]` during outer-ring expansion lets extrapolated right-edge vertices latch onto overhanging neighbor sheets past a snapped-off edge, producing blurry right-edge strips and detached tabs (most visible on v6-early `k = -08`).
   - Restricting expansion strictly to `y_off = 0` with `|dPhi| < 0.28` & `band >= 0.44` + outer-3px rim switch trim (`|dPhi| >= 0.40` or `band < 0.24`) + `3x3` opening **cut `1-hop` switch rates by 2x across `k = -05 .. -10`** (`0.228% -> 0.118%` on `-07`, `0.273% -> 0.139%` on `-08`, `0.410% -> 0.216%` on `-10`).
5. **In-BP Unary Guard vs Brutal Post-Clamp**:
   - When fixing an insidious localized switch near an adjacent sheet (e.g., `k = -04` center-top), always put the clearance constraint (`sep_cand < 5.0 vx -> +18.0`) **inside the BP unary `U`**, never as a post-BP coordinate clamp (which creates a jagged boundary cliff!). Moving the `k = -04` guard into `U` dropped local `1-hop` nearly 3x (`1.19% -> 0.42%`) and global `1-hop` (`0.235% -> 0.140%`).
6. **Memory, LRU Cache Sizing & Speed on 50 GB RunPod**:
   - One full sheet + +/-1 wrap slab touches **`~3,400` unique WSM v3 tiles (`~9 GB`)**. Setting `--max-ram-tiles 3000` causes 4x NFS cache thrashing (`~700s/sheet` vs `~155s/sheet` when warm!).
   - **Rule**: Run **ONE** warm CPU extraction process with **`--max-ram-tiles 5500`** (`~14.5 GB` tile cache, `~21 GB` peak RSS -> `150–185s/full sheet`, `30–60s/outer sheet`) concurrently with **ONE** GPU Base Studio process (`~5 GB` RAM) = `~26 GB / 50 GB` total. Never run two `run_p9b_full_stack_v6.py` processes concurrently on a 50 GB cgroup (causes exit 137 OOM).

---

## 3. Environment & Step-by-Step Usage for Future Agents

### Environment Setup
- **WSM v3 / BP / SLIM / Studio GPU**:
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
  /HercUeNet/HercUeNet/.venv-studio/bin/python -u <script.py>
  ```
- **Zarr assembly (`run_p9b_pm10_studio_v6.py`)**: Run with system `python3` (`cv2` + `zarr v2`); Studio inference shells out to `.venv-studio/bin/python`. Always pass `force_forward=True` (`peak_z = 13`, `z[5:21]`).
- **Base modules**: Expects `/HercUeNet/fiber-sheet/tools/atlas_grow` on `sys.path`.
- **PHerc0009B volume**: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr` (`9598 x 7837 x 7837` ZYX, `8.64 um`, raw `128^3` `uint8`). Fragment bbox: `Z=[1376..8352], Y=[3104..5104], X=[1024..7424]`.

### Continuing Deeper Toward All ~100 Sheets
```bash
# Continue marching outward from k=+10 and k=-10 in ONE warm 5500-tile bank:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
/HercUeNet/HercUeNet/.venv-studio/bin/python -u tools/run_p9b_full_stack_v6.py \
  --pos-range 10 35 --neg-range -10 -95 --max-ram-tiles 5500

# Run inter-surface bounds audit on any pair:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=/HercUeNet/HercUeNet/.venv-studio/lib/python3.11/site-packages \
/HercUeNet/HercUeNet/.venv-studio/bin/python -u tools/p9b_bounds_audit.py

# Assemble Zarrs & render Base Studio 2x2 figures + contact sheet:
python3 -u tools/run_p9b_pm10_studio_v6.py --ks -10 -9 -8 -7 -6 -5 -4 --reuse-unchanged --drop-zarr-after
```

---

## 4. Verified Metrics of All 21 Bundled `tifxyz` Sheets (`k = -010 .. +010`)

| Sheet | Shape | Valid Verts | Area (cm^2) | Holes / Flips | SLIM Shear `p50` | `1-hop >=0.45` | `3-hop >=0.55` | `band_p50` | `sep_Y (vx)` | Studio `>0.5` (`p99.5`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p9b_k-010` | `333 x 281` | `70,334` | `20.51` | `0 / 25` | `0.34 deg` | `0.216%` | `1.22%` | `0.639` | `11.7` | `15.4%` (`0.935`) |
| `p9b_k-009` | `336 x 281` | `73,041` | `21.33` | `0 / 0` | `0.35 deg` | `0.215%` | `1.17%` | `0.616` | `11.9` | `25.8%` (`0.932`) |
| `p9b_k-008` | `337 x 283` | `74,647` | `21.81` | `0 / 17` | `0.39 deg` | `0.139%` | `0.66%` | `0.636` | `14.4` | `24.5%` (`0.926`) |
| `p9b_k-007` | `335 x 287` | `76,646` | `22.49` | `0 / 0` | `0.39 deg` | `0.118%` | `0.56%` | `0.661` | `13.1` | `37.8%` (`0.926`) |
| `p9b_k-006` | `338 x 291` | `79,101` | `23.24` | `0 / 0` | `0.38 deg` | `0.119%` | `0.72%` | `0.652` | `11.9` | `19.6%` (`0.927`) |
| `p9b_k-005` | `338 x 292` | `80,592` | `23.71` | `0 / 0` | `0.34 deg` | `0.109%` | `0.72%` | `0.648` | `11.4` | `20.5%` (`0.935`) |
| `p9b_k-004` | `337 x 294` | `82,272` | `24.27` | `0 / 0` | `0.33 deg` | `0.140%` | `0.78%` | `0.651` | `12.1` | `15.7%` (`0.932`) |
| `p9b_k-003` | `338 x 305` | `85,839` | `25.34` | `0 / 0` | `0.36 deg` | `0.166%` | `0.97%` | `0.656` | `-` | `21.1%` (`0.938`) |
| `p9b_k-002` | `337 x 305` | `85,751` | `25.28` | `0 / 0` | `0.37 deg` | `0.114%` | `0.71%` | `0.540` | `-` | `19.2%` (`0.931`) |
| `p9b_k-001` | `341 x 310` | `87,476` | `25.83` | `0 / 0` | `0.38 deg` | `0.201%` | `0.90%` | `0.597` | `-` | `17.3%` (`0.926`) |
| `p9b_k+000` | `342 x 311` | `87,923` | `26.02` | `0 / 0` | `0.41 deg` | `0.331%` | `1.53%` | `0.648` | `-` | `18.6%` (`0.935`) |
| `p9b_k+001` | `342 x 312` | `87,823` | `25.89` | `0 / 0` | `0.41 deg` | `0.127%` | `0.60%` | `0.647` | `-` | `25.0%` (`0.935`) |
| `p9b_k+002` | `339 x 311` | `87,529` | `25.80` | `0 / 0` | `0.41 deg` | `0.119%` | `0.93%` | `0.629` | `-` | `19.5%` (`0.930`) |
| `p9b_k+003` | `338 x 311` | `87,343` | `25.75` | `0 / 0` | `0.41 deg` | `0.140%` | `0.87%` | `0.645` | `-` | `20.0%` (`0.921`) |
| `p9b_k+004` | `334 x 311` | `86,766` | `25.53` | `0 / 0` | `0.39 deg` | `0.210%` | `1.38%` | `0.558` | `10.8` | `15.3%` (`0.925`) |
| `p9b_k+005` | `328 x 312` | `85,661` | `25.20` | `0 / 20` | `0.39 deg` | `0.250%` | `1.55%` | `0.614` | `11.5` | `21.4%` (`0.930`) |
| `p9b_k+006` | `327 x 312` | `85,334` | `25.12` | `0 / 6` | `0.40 deg` | `0.251%` | `1.43%` | `0.648` | `12.3` | `25.1%` (`0.923`) |
| `p9b_k+007` | `326 x 313` | `85,300` | `25.07` | `0 / 3` | `0.39 deg` | `0.222%` | `1.40%` | `0.630` | `12.3` | `21.8%` (`0.931`) |
| `p9b_k+008` | `326 x 312` | `84,499` | `24.81` | `0 / 0` | `0.39 deg` | `0.213%` | `1.30%` | `0.628` | `11.5` | `24.5%` (`0.930`) |
| `p9b_k+009` | `326 x 313` | `83,592` | `24.55` | `0 / 42` | `0.41 deg` | `0.234%` | `1.37%` | `0.636` | `12.7` | `22.1%` (`0.929`) |
| `p9b_k+010` | `326 x 313` | `77,732` | `22.76` | `0 / 22` | `0.41 deg` | `0.218%` | `1.25%` | `0.594` | `12.1` | `26.6%` (`0.925`) |
