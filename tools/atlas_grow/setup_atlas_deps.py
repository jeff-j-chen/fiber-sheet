"""One-command dependency setup for the `atlas_grow` winding-surface toolkit.

Clones the two external upstream repositories required by `AtlasSurfaceModel` into
`tools/atlas_grow/vendor/` (git-ignored):
  1. ScrollPrize/villa (`vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/`)
  2. Qualzz/atlas-mini-h (`villa/dinovol` backbone)

Also checks Python packages, PyTorch CUDA availability, and optional checkpoint presence.

Usage:
  python tools/atlas_grow/setup_atlas_deps.py
  python tools/atlas_grow/setup_atlas_deps.py --checkpoint /path/to/atlas_joint_192_v4_step9000.pt
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"

REPOS = [
    (
        "villa",
        "https://github.com/ScrollPrize/villa.git",
        None,  # default branch (or pass --villa-ref to pin a specific commit/branch)
        "vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/patch_grow.py",
    ),
    (
        "atlas-mini-h",
        "https://github.com/Qualzz/atlas-mini-h.git",
        "df3666d",
        "villa/dinovol",
    ),
]


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def clone_or_update(name: str, url: str, ref: str | None, check_rel: str, update: bool) -> Path:
    dst = VENDOR / name
    if dst.is_dir() and (dst / ".git").exists():
        print(f"[ok] {name} already cloned at {dst}")
        if update:
            _run(["git", "fetch", "--all", "--tags"], cwd=dst)
            if ref:
                _run(["git", "checkout", ref], cwd=dst)
            else:
                _run(["git", "pull", "--ff-only"], cwd=dst)
    else:
        VENDOR.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--depth", "1", url, str(dst)] if not ref else ["git", "clone", url, str(dst)]
        _run(cmd)
        if ref:
            _run(["git", "checkout", ref], cwd=dst)

    chk = dst / check_rel
    if not chk.exists():
        print(
            f"[warn] Expected path not found inside {name}: {chk}\n"
            f"       If upstream moved `atlas_surface`, pass --villa-ref <commit_or_branch> "
            f"(e.g., the commit containing `atlas_surface/patch_grow.py`) or set ATLAS_VESUVIUS_SRC.",
            file=sys.stderr,
        )
    else:
        print(f"[ok] Verified {chk}")
    return dst


def check_runtime(checkpoint: str | None) -> None:
    print("\n--- Runtime & Package Check ---")
    missing = []
    for pkg in ("numpy", "scipy", "tifffile", "zarr", "matplotlib", "torch"):
        try:
            __import__(pkg)
            print(f"[ok] import {pkg}")
        except ImportError:
            missing.append(pkg)
            print(f"[MISSING] {pkg}")
    if missing:
        print(f"\nInstall missing packages with:\n  pip install {' '.join(missing)}")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"[ok] CUDA GPU: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
        else:
            print(f"[warn] PyTorch {torch.__version__} installed, but CUDA is NOT available (GPU required for inference).")
    except ImportError:
        pass

    ckpt = checkpoint or os.environ.get("ATLAS_CHECKPOINT")
    if ckpt:
        p = Path(ckpt).expanduser()
        if p.is_file():
            print(f"[ok] Checkpoint found: {p} ({p.stat().st_size / 1e9:.2f} GB)")
        else:
            print(f"[warn] Checkpoint not found at: {p}")
    else:
        print(
            "[info] No checkpoint specified yet. Obtain an AtlasSurfaceModel checkpoint "
            "(e.g. `atlas_joint_192_v4_step9000.pt`) and pass `--checkpoint /path/to/ckpt.pt` "
            "or set the `ATLAS_CHECKPOINT` environment variable."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Clone external winding-surface model dependencies into vendor/.")
    ap.add_argument("--villa-url", default="https://github.com/ScrollPrize/villa.git")
    ap.add_argument("--villa-ref", default=None, help="Optional git branch/tag/commit for ScrollPrize/villa")
    ap.add_argument("--dinovol-url", default="https://github.com/Qualzz/atlas-mini-h.git")
    ap.add_argument("--dinovol-ref", default="df3666d", help="Git ref for Qualzz/atlas-mini-h (default: df3666d)")
    ap.add_argument("--update", action="store_true", help="Fetch/update existing vendor clones")
    ap.add_argument("--checkpoint", default=None, help="Optional path to AtlasSurfaceModel .pt checkpoint to verify")
    ap.add_argument("--skip-clone", action="store_true", help="Only run the Python/CUDA/checkpoint check")
    args = ap.parse_args()

    if not args.skip_clone:
        if shutil.which("git") is None:
            raise SystemExit("ERROR: `git` is required on PATH to clone upstream model repositories.")
        clone_or_update(
            "villa",
            args.villa_url,
            args.villa_ref,
            "vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/patch_grow.py",
            args.update,
        )
        clone_or_update(
            "atlas-mini-h",
            args.dinovol_url,
            args.dinovol_ref,
            "villa/dinovol",
            args.update,
        )

    check_runtime(args.checkpoint)
    print("\nSetup complete! See tools/atlas_grow/README.md for usage examples.")


if __name__ == "__main__":
    main()
